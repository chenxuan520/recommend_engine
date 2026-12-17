package nodes

import (
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"

	"recommend_engine/internal/catalog"
	"recommend_engine/internal/model"
	"recommend_engine/internal/profile"
	"recommend_engine/internal/workflow"
)

// VectorRecallNode performs parallel multi-interest retrieval over a native Int8/FP16 vector space,
// pushing history/dislike exclusions down into the scan loop and applying seeded Gumbel-Top-K freshness.
type VectorRecallNode struct {
	name            string
	index           *catalog.VectorIndex
	cat             *catalog.Catalog
	space           string // "audio" or "cf"
	count           int
	minPlaylists    int
	maxPlaylists    int
	minSimilarity   float64
	popularityAlpha float64
	maxPerArtist    int
	scoreScale      float64
	langBoost       float64
	jitterSigma     float64
	filterFanfic    bool
	isDiscovery     bool
}

// NewVectorRecallNode creates a VectorRecallNode sharing cached Catalog and VectorIndex instances.
func NewVectorRecallNode(cfg workflow.NodeConfig) (workflow.Node, error) {
	indexPath, _ := cfg.Config["index_path"].(string)
	catPath, _ := cfg.Config["catalog_path"].(string)
	if indexPath == "" || catPath == "" {
		return nil, fmt.Errorf("recall_vector node '%s' requires 'index_path' and 'catalog_path'", cfg.Name)
	}

	cat, err := catalog.LoadCatalogCached(catPath)
	if err != nil {
		return nil, err
	}
	idx, err := catalog.LoadVectorIndexCached(indexPath, cat.Len())
	if err != nil {
		return nil, err
	}

	space := strings.ToLower(strCfg(cfg.Config, "space", "audio"))
	if space != "cf" {
		space = "audio"
	}

	return &VectorRecallNode{
		name:            cfg.Name,
		index:           idx,
		cat:             cat,
		space:           space,
		count:           intCfg(cfg.Config, "count", 160),
		minPlaylists:    intCfgAllowZero(cfg.Config, "min_playlists", 3),
		maxPlaylists:    intCfgAllowZero(cfg.Config, "max_playlists", 0),
		minSimilarity:   floatCfg(cfg.Config, "min_similarity", 0.0),
		popularityAlpha: floatCfg(cfg.Config, "popularity_alpha", -0.04),
		maxPerArtist:    intCfgAllowZero(cfg.Config, "max_per_artist", 4),
		scoreScale:      floatCfg(cfg.Config, "score_scale", 40.0),
		langBoost:       floatCfg(cfg.Config, "lang_boost", 0.05),
		jitterSigma:     floatCfg(cfg.Config, "jitter_sigma", 0.02),
		filterFanfic:    boolCfg(cfg.Config, "filter_fanfic", true),
		isDiscovery:     boolCfg(cfg.Config, "is_discovery", false),
	}, nil
}

func (n *VectorRecallNode) Name() string { return n.name }
func (n *VectorRecallNode) Type() string { return "recall" }

var scanChunkPool = sync.Pool{}

type vecCand struct {
	row   int
	score float32
	sim   float32
}

func (n *VectorRecallNode) coldStart(prof *profile.UserProfile) []*model.Item {
	// Balanced multi-language pool so empty-favorite cold start covers Mandopop alongside global hits
	langQuotas := []struct {
		lang string
		frac float64
	}{
		{"zh", 0.65},
		{"en", 0.20},
		{"ja", 0.08},
		{"instrumental", 0.07},
	}

	if len(prof.LangFilter) > 0 {
		langQuotas = langQuotas[:0]
		each := 1.0 / float64(len(prof.LangFilter))
		for l := range prof.LangFilter {
			langQuotas = append(langQuotas, struct {
				lang string
				frac float64
			}{l, each})
		}
		sort.Slice(langQuotas, func(i, j int) bool { return langQuotas[i].lang < langQuotas[j].lang })
	}

	rng := rand.New(rand.NewSource(prof.RNGSeed ^ hashTagName(n.name+"_cold")))
	picked := make([]vecCand, 0, n.count)
	seenTitles := make(map[string]struct{}, n.count*2)
	artistCnt := make(map[string]int, n.count)

	for _, lq := range langQuotas {
		quota := int(math.Ceil(float64(n.count) * lq.frac))
		pool := prof.Catalog.TopRowsByLang(lq.lang)
		if len(pool) == 0 {
			continue
		}
		// Copy top window and shuffle slightly in non-deterministic mode for daily variety
		win := minInt(len(pool), maxInt(quota*6, 150))
		candidates := make([]int, win)
		for k := 0; k < win; k++ {
			candidates[k] = int(pool[k])
		}
		if prof.Mode != profile.ModeDeterministic && win > 1 {
			// Shuffle within overlapping blocks so top tracks vary while staying high-quality
			topBand := minInt(win, quota*3)
			rng.Shuffle(topBand, func(i, j int) {
				candidates[i], candidates[j] = candidates[j], candidates[i]
			})
		}

		added := 0
		for _, r := range candidates {
			if added >= quota || len(picked) >= n.count {
				break
			}
			if prof.IsExcluded(r, n.minPlaylists, n.maxPlaylists, n.filterFanfic) {
				continue
			}
			pa := prof.Catalog.PrimaryArtist(r)
			if n.maxPerArtist > 0 && pa != "" && artistCnt[pa] >= maxInt(1, minInt(2, n.maxPerArtist)) {
				continue
			}
			bt := prof.Catalog.BaseTitle(r)
			if bt != "" {
				if _, dup := seenTitles[bt]; dup {
					continue
				}
				seenTitles[bt] = struct{}{}
			}
			if pa != "" {
				artistCnt[pa]++
			}
			picked = append(picked, vecCand{row: r, score: prof.Catalog.LogPop(r), sim: 0})
			added++
		}
	}
	return n.buildItems(prof, picked)
}

func (n *VectorRecallNode) buildItems(prof *profile.UserProfile, cands []vecCand) []*model.Item {
	total := len(cands)
	items := make([]*model.Item, 0, total)
	simKey := "audio_sim"
	if n.space == "cf" {
		simKey = "cf_sim"
	}

	for rank, c := range cands {
		s := prof.Catalog.SongView(c.row)
		rankScore := n.scoreScale * float64(total-rank) / float64(maxInt(1, total))
		bestSeed := ""
		if c.sim > 0 {
			bestSeed = bestSeedTitleForRow(prof, c.row, n.space)
		}
		meta := map[string]interface{}{
			"row_idx":      c.row,
			"song_id":      s.ID,
			"artist":       s.Artist,
			"language":     s.Language,
			"n_playlists":  s.NPlaylists,
			"top_tags":     s.TopTags,
			"is_discovery": n.isDiscovery,
			simKey:         float64(c.sim),
		}
		if bestSeed != "" {
			meta["best_seed"] = bestSeed
		}
		items = append(items, &model.Item{
			ID:       s.Name,
			Name:     s.Name,
			Score:    rankScore,
			Source:   n.name,
			MetaData: meta,
		})
	}
	return items
}

func (n *VectorRecallNode) Execute(ctx *workflow.Context) error {
	t0 := time.Now()
	prof, err := profileFromContext(ctx)
	if err != nil {
		return err
	}

	var centers [][]float32
	var cWeights []float32
	if n.space == "cf" {
		centers = prof.CFClusters
		cWeights = prof.CFClusterWeights
	} else {
		centers = prof.AudioClusters
		cWeights = prof.AudioClusterWeights
	}

	if len(centers) == 0 {
		items := n.coldStart(prof)
		ctx.SetRecallResult(n.name, items)
		ctx.AddLog(fmt.Sprintf("VectorRecall (%s/%s) cold-start returned %d items in %v", n.name, n.space, len(items), time.Since(t0).Round(time.Millisecond)))
		return nil
	}

	numClusters := len(centers)
	langWeightsByID := make([]float32, n.cat.NumLangs())
	if n.langBoost > 0 {
		for lang, frac := range prof.LangDist {
			if lid, ok := n.cat.LangIDFor(lang); ok && int(lid) < len(langWeightsByID) {
				langWeightsByID[lid] = float32(n.langBoost) * frac
			}
		}
	}

	jitter := n.jitterSigma
	if prof.Mode == profile.ModeDeterministic || jitter <= 0 {
		jitter = 0
	}
	alpha := float32(n.popularityAlpha)
	minSim := float32(n.minSimilarity)
	nSongs := n.index.NumSongs
	workers := runtime.NumCPU()
	if workers < 1 {
		workers = 1
	}
	if workers > 8 {
		workers = 8
	}
	if workers > nSongs {
		workers = 1
	}

	oversamplePerCluster := maxInt(32, (n.count/maxInt(1, numClusters))*4+24)
	if oversamplePerCluster > nSongs {
		oversamplePerCluster = nSongs
	}

	perWorkerCluster := make([][][]vecCand, workers)
	var wg sync.WaitGroup
	chunk := (nSongs + workers - 1) / workers
	nameHash := hashTagName(n.name)
	streamingInt8 := n.index.IsStreamingInt8()
	dim := n.index.Dim

	for w := 0; w < workers; w++ {
		start := w * chunk
		end := start + chunk
		if end > nSongs {
			end = nSongs
		}
		if start >= end {
			continue
		}
		wg.Add(1)
		go func(wid, lo, hi int) {
			defer wg.Done()
			buckets := make([][]vecCand, numClusters)
			est := ((hi - lo) / numClusters / 8) + 64
			for c := 0; c < numClusters; c++ {
				buckets[c] = make([]vecCand, 0, est)
			}

			scoreRow := func(i int, top1, top2 float32, bestC int) {
				if top1 <= minSim || top1 <= 0 {
					return
				}
				top2Mean := top1
				if numClusters >= 2 && top2 > -math.MaxFloat32/2 {
					top2Mean = 0.5 * (top1 + top2)
				}
				var langW float32
				if lid := int(n.cat.LangID(i)); lid < len(langWeightsByID) {
					langW = langWeightsByID[lid]
				}
				sc := top1 + 0.25*top2Mean + langW - alpha*n.cat.LogPop(i)
				if jitter > 0 {
					u := splitMix64Float01(uint64(prof.RNGSeed) ^ uint64(nameHash) ^ uint64(i+1)*0x9e3779b97f4a7c15)
					if u < 1e-6 {
						u = 1e-6
					}
					// Zero-mean scaled Gumbel-Top-K perturbation (independent of worker/core count)
					g := (-math.Log(-math.Log(u)) - 0.57721566) * jitter * 0.55
					sc += float32(g)
				}
				buckets[bestC] = append(buckets[bestC], vecCand{row: i, score: sc, sim: top1})
			}

			if streamingInt8 {
				const chunkRows = 512
				need := chunkRows * dim
				var buf []byte
				if pooled := scanChunkPool.Get(); pooled != nil {
					buf = pooled.([]byte)
				}
				if cap(buf) < need {
					buf = make([]byte, need)
				}
				defer func() { scanChunkPool.Put(buf) }()

				scales := n.index.Scales
				for cLo := lo; cLo < hi; cLo += chunkRows {
					cHi := minInt(hi, cLo+chunkRows)
					chunkData, err := n.index.ReadInt8Chunk(cLo, cHi, buf)
					if err != nil {
						break
					}
					for i := cLo; i < cHi; i++ {
						if !n.index.HasRow(i) || prof.IsExcluded(i, n.minPlaylists, n.maxPlaylists, n.filterFanfic) {
							continue
						}
						qOff := (i - cLo) * dim
						qRow := chunkData[qOff : qOff+dim]
						scRow := scales[i]
						bestC := 0
						top1 := float32(-math.MaxFloat32)
						top2 := float32(-math.MaxFloat32)
						for c, ctr := range centers {
							if cWeights[c] <= 0 {
								continue
							}
							d := catalog.DotInt8Bytes(qRow, scRow, ctr)
							if d > top1 {
								top2 = top1
								top1 = d
								bestC = c
							} else if d > top2 {
								top2 = d
							}
						}
						scoreRow(i, top1, top2, bestC)
					}
				}
			} else {
				for i := lo; i < hi; i++ {
					if !n.index.HasRow(i) || prof.IsExcluded(i, n.minPlaylists, n.maxPlaylists, n.filterFanfic) {
						continue
					}
					bestC := 0
					top1 := float32(-math.MaxFloat32)
					top2 := float32(-math.MaxFloat32)
					for c, ctr := range centers {
						if cWeights[c] <= 0 {
							continue
						}
						d := n.index.DotRow(i, ctr)
						if d > top1 {
							top2 = top1
							top1 = d
							bestC = c
						} else if d > top2 {
							top2 = d
						}
					}
					scoreRow(i, top1, top2, bestC)
				}
			}

			for c := 0; c < numClusters; c++ {
				b := buckets[c]
				if len(b) > 1 {
					sort.Slice(b, func(a, j int) bool {
						if b[a].score != b[j].score {
							return b[a].score > b[j].score
						}
						return b[a].row < b[j].row
					})
				}
				if len(b) > oversamplePerCluster {
					b = b[:oversamplePerCluster]
				}
				buckets[c] = b
			}
			perWorkerCluster[wid] = buckets
		}(w, start, end)
	}
	wg.Wait()

	clusterCands := make([][]vecCand, numClusters)
	for c := 0; c < numClusters; c++ {
		totalLen := 0
		for w := 0; w < workers; w++ {
			if len(perWorkerCluster[w]) > c {
				totalLen += len(perWorkerCluster[w][c])
			}
		}
		merged := make([]vecCand, 0, totalLen)
		for w := 0; w < workers; w++ {
			if len(perWorkerCluster[w]) > c {
				merged = append(merged, perWorkerCluster[w][c]...)
			}
		}
		if len(merged) > 1 {
			sort.Slice(merged, func(a, b int) bool {
				if merged[a].score != merged[b].score {
					return merged[a].score > merged[b].score
				}
				return merged[a].row < merged[b].row
			})
		}
		clusterCands[c] = merged
	}

	// Weighted proportional round-robin across clusters with per-channel artist & base-title dedup
	res := make([]vecCand, 0, n.count)
	pos := make([]int, numClusters)
	picked := make([]float64, numClusters)
	seenTitles := make(map[string]struct{}, n.count*2)
	artistCnt := make(map[string]int, n.count)

	advanceNextValid := func(c int) bool {
		b := clusterCands[c]
		for pos[c] < len(b) {
			row := b[pos[c]].row
			bt := n.cat.BaseTitle(row)
			if bt != "" {
				if _, dup := seenTitles[bt]; dup {
					pos[c]++
					continue
				}
				if _, dup := seenTitles[strings.ReplaceAll(bt, "·", "")]; dup {
					pos[c]++
					continue
				}
			}
			pa := n.cat.PrimaryArtist(row)
			if n.maxPerArtist > 0 && pa != "" && artistCnt[pa] >= n.maxPerArtist {
				pos[c]++
				continue
			}
			return true
		}
		return false
	}

	for len(res) < n.count {
		chosenC := -1
		bestRatio := math.MaxFloat64
		bestCandScore := float32(-math.MaxFloat32)

		for c := 0; c < numClusters; c++ {
			if cWeights[c] <= 0 || !advanceNextValid(c) {
				continue
			}
			ratio := picked[c] / float64(cWeights[c])
			candScore := clusterCands[c][pos[c]].score
			if ratio < bestRatio-1e-9 || (math.Abs(ratio-bestRatio) <= 1e-9 && candScore > bestCandScore) {
				bestRatio = ratio
				bestCandScore = candScore
				chosenC = c
			}
		}
		if chosenC == -1 {
			break
		}

		cand := clusterCands[chosenC][pos[chosenC]]
		pos[chosenC]++
		picked[chosenC] += 1.0

		if bt := n.cat.BaseTitle(cand.row); bt != "" {
			seenTitles[bt] = struct{}{}
			seenTitles[strings.ReplaceAll(bt, "·", "")] = struct{}{}
		}
		if pa := n.cat.PrimaryArtist(cand.row); pa != "" {
			artistCnt[pa]++
		}
		res = append(res, cand)
	}

	items := n.buildItems(prof, res)
	ctx.SetRecallResult(n.name, items)
	ctx.AddLog(fmt.Sprintf(
		"VectorRecall (%s/%s) returned %d items in %v (min_pl=%d, alpha=%.3f, jitter=%.3f)",
		n.name, n.space, len(items), time.Since(t0).Round(time.Millisecond), n.minPlaylists, n.popularityAlpha, jitter,
	))
	return nil
}
