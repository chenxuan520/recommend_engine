package nodes

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
	"strings"
	"time"

	"recommend_engine/internal/catalog"
	"recommend_engine/internal/model"
	"recommend_engine/internal/profile"
	"recommend_engine/internal/workflow"
)

// GraphRecallNode recalls acclaimed works from the user's liked artists and top inferred tags.
type GraphRecallNode struct {
	name         string
	cat          *catalog.Catalog
	count        int
	artistQuota  int
	tagQuota     int
	minPlaylists int
	maxPerArtist int
	filterFanfic bool
	scoreScale   float64
}

// NewGraphRecallNode creates a GraphRecallNode backed by the shared Catalog inverted indexes.
func NewGraphRecallNode(cfg workflow.NodeConfig) (workflow.Node, error) {
	catPath, _ := cfg.Config["catalog_path"].(string)
	if catPath == "" {
		return nil, fmt.Errorf("recall_graph node '%s' requires 'catalog_path'", cfg.Name)
	}
	cat, err := catalog.LoadCatalogCached(catPath)
	if err != nil {
		return nil, err
	}
	return &GraphRecallNode{
		name:         cfg.Name,
		cat:          cat,
		count:        intCfg(cfg.Config, "count", 100),
		artistQuota:  intCfgAllowZero(cfg.Config, "artist_quota", 50),
		tagQuota:     intCfgAllowZero(cfg.Config, "tag_quota", 50),
		minPlaylists: intCfgAllowZero(cfg.Config, "min_playlists", 4),
		maxPerArtist: intCfgAllowZero(cfg.Config, "max_per_artist", 3),
		filterFanfic: boolCfg(cfg.Config, "filter_fanfic", true),
		scoreScale:   floatCfg(cfg.Config, "score_scale", 30.0),
	}, nil
}

func (n *GraphRecallNode) Name() string { return n.name }
func (n *GraphRecallNode) Type() string { return "recall" }

type graphPick struct {
	row       int
	score     float64
	graphNote string
}

func (n *GraphRecallNode) Execute(ctx *workflow.Context) error {
	t0 := time.Now()
	prof, err := profileFromContext(ctx)
	if err != nil {
		return err
	}
	if len(prof.SeedRows) == 0 {
		return nil
	}

	rng := rand.New(rand.NewSource(prof.RNGSeed ^ hashTagName(n.name)))
	seenRow := make(map[int]struct{}, n.count)
	seenTitles := make(map[string]struct{}, n.count)
	artistCnt := make(map[string]int, n.count)
	picks := make([]graphPick, 0, n.count)

	// 1. Artist discography expansion (ordered deterministically by affinity weight)
	type kv struct {
		key string
		w   float32
	}
	artists := make([]kv, 0, len(prof.LikedArtists))
	for a, w := range prof.LikedArtists {
		artists = append(artists, kv{key: a, w: w})
	}
	sort.Slice(artists, func(i, j int) bool {
		if artists[i].w != artists[j].w {
			return artists[i].w > artists[j].w
		}
		return artists[i].key < artists[j].key
	})
	if len(artists) > 25 {
		artists = artists[:25]
	}
	if prof.Mode != profile.ModeDeterministic && len(artists) > 3 {
		// Shuffle within artist tiers so different liked artists surface on refresh/next-day
		topHalf := minInt(len(artists), 12)
		rng.Shuffle(topHalf, func(i, j int) { artists[i], artists[j] = artists[j], artists[i] })
	}

	artistRowsCache := make([][]int, len(artists))
	for idx, ak := range artists {
		rows := prof.Catalog.RowsByArtist(ak.key)
		if len(rows) > 100 {
			rows = rows[:100]
		}
		artistRowsCache[idx] = rows
	}

	artistPicks := 0
	cursors := make([]int, len(artists))
	for artistPicks < n.artistQuota && len(picks) < n.count {
		madeProgress := false
		for idx, ak := range artists {
			if artistPicks >= n.artistQuota || len(picks) >= n.count {
				break
			}
			rows := artistRowsCache[idx]
			for cursors[idx] < len(rows) {
				r := rows[cursors[idx]]
				cursors[idx]++
				if _, dup := seenRow[r]; dup {
					continue
				}
				if prof.IsExcluded(r, n.minPlaylists, 0, n.filterFanfic) {
					continue
				}
				bt := prof.Catalog.BaseTitle(r)
				if bt != "" {
					if _, dup := seenTitles[bt]; dup {
						continue
					}
					if _, dup := seenTitles[strings.ReplaceAll(bt, "·", "")]; dup {
						continue
					}
				}
				pa := prof.Catalog.PrimaryArtist(r)
				if n.maxPerArtist > 0 && pa != "" && artistCnt[pa] >= n.maxPerArtist {
					continue
				}
				seenRow[r] = struct{}{}
				if bt != "" {
					seenTitles[bt] = struct{}{}
					seenTitles[strings.ReplaceAll(bt, "·", "")] = struct{}{}
				}
				if pa != "" {
					artistCnt[pa]++
				}
				sc := float64(ak.w)*0.5 + float64(prof.Catalog.LogPop(r))*0.2
				if prof.Mode != profile.ModeDeterministic {
					sc += rng.Float64() * 0.15
				}
				picks = append(picks, graphPick{
					row:       r,
					score:     sc,
					graphNote: "artist:" + ak.key,
				})
				artistPicks++
				madeProgress = true
				break // round-robin 1 pick per artist pass
			}
		}
		if !madeProgress {
			break
		}
	}

	// 2. Tag affinity expansion in dominant languages
	tags := make([]kv, 0, len(prof.TagAffinity))
	for tg, w := range prof.TagAffinity {
		tags = append(tags, kv{key: tg, w: w})
	}
	sort.Slice(tags, func(i, j int) bool {
		if tags[i].w != tags[j].w {
			return tags[i].w > tags[j].w
		}
		return tags[i].key < tags[j].key
	})
	if len(tags) > 6 {
		tags = tags[:6]
	}

	dominantLang := ""
	var maxLangW float32
	for l, w := range prof.LangDist {
		if w > maxLangW {
			maxLangW = w
			dominantLang = l
		}
	}

	tagPicks := 0
	for _, tk := range tags {
		if tagPicks >= n.tagQuota || len(picks) >= n.count {
			break
		}
		rows := prof.Catalog.RowsByTag(tk.key)
		if len(rows) == 0 {
			continue
		}
		win := minInt(len(rows), 240)
		idxs := make([]int, win)
		for k := 0; k < win; k++ {
			idxs[k] = int(rows[k])
		}
		if prof.Mode != profile.ModeDeterministic && win > 1 {
			rng.Shuffle(win, func(i, j int) { idxs[i], idxs[j] = idxs[j], idxs[i] })
		}
		addedForTag := 0
		perTagCap := maxInt(6, n.tagQuota/maxInt(1, len(tags)))
		for _, r := range idxs {
			if addedForTag >= perTagCap || tagPicks >= n.tagQuota || len(picks) >= n.count {
				break
			}
			if _, dup := seenRow[r]; dup {
				continue
			}
			if prof.IsExcluded(r, maxInt(n.minPlaylists, 6), 0, n.filterFanfic) {
				continue
			}
			lang := prof.Catalog.Language(r)
			if len(prof.LangFilter) == 0 && dominantLang != "" && prof.LangDist[lang] < 0.10 {
				continue
			}
			bt := prof.Catalog.BaseTitle(r)
			if bt != "" {
				if _, dup := seenTitles[bt]; dup {
					continue
				}
				if _, dup := seenTitles[strings.ReplaceAll(bt, "·", "")]; dup {
					continue
				}
			}
			pa := prof.Catalog.PrimaryArtist(r)
			if n.maxPerArtist > 0 && pa != "" && artistCnt[pa] >= n.maxPerArtist {
				continue
			}
			seenRow[r] = struct{}{}
			if bt != "" {
				seenTitles[bt] = struct{}{}
				seenTitles[strings.ReplaceAll(bt, "·", "")] = struct{}{}
			}
			if pa != "" {
				artistCnt[pa]++
			}
			sc := float64(tk.w)*0.4 + float64(prof.Catalog.LogPop(r))*0.25 + float64(prof.LangDist[lang])*0.3
			picks = append(picks, graphPick{
				row:       r,
				score:     sc,
				graphNote: "tag:" + tk.key,
			})
			addedForTag++
			tagPicks++
		}
	}

	sort.Slice(picks, func(i, j int) bool {
		if math.Abs(picks[i].score-picks[j].score) > 1e-9 {
			return picks[i].score > picks[j].score
		}
		return picks[i].row < picks[j].row
	})

	total := len(picks)
	items := make([]*model.Item, 0, total)
	for rank, p := range picks {
		s := prof.Catalog.SongView(p.row)
		rankScore := n.scoreScale * float64(total-rank) / float64(maxInt(1, total))
		meta := map[string]interface{}{
			"row_idx":      p.row,
			"song_id":      s.ID,
			"artist":       s.Artist,
			"language":     s.Language,
			"n_playlists":  s.NPlaylists,
			"top_tags":     s.TopTags,
			"graph_signal": p.graphNote,
			"is_discovery": false,
		}
		if strings.HasPrefix(p.graphNote, "artist:") {
			meta["best_seed_artist"] = strings.TrimPrefix(p.graphNote, "artist:")
		}
		items = append(items, &model.Item{
			ID:       s.Name,
			Name:     s.Name,
			Score:    rankScore,
			Source:   n.name,
			MetaData: meta,
		})
	}

	ctx.SetRecallResult(n.name, items)
	ctx.AddLog(fmt.Sprintf("GraphRecall (%s) returned %d items (artist=%d, tag=%d) in %v", n.name, len(items), artistPicks, tagPicks, time.Since(t0).Round(time.Millisecond)))
	return nil
}
