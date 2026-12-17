package nodes

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"time"

	"recommend_engine/internal/catalog"
	"recommend_engine/internal/model"
	"recommend_engine/internal/profile"
	"recommend_engine/internal/workflow"
)

// MultiFeatureRankNode completes cross-channel similarities (Audio + CF + Tag + Lang + Popularity + Consensus - Dislike)
// and computes explainable scores and Chinese recommendation reasons for every candidate.
type MultiFeatureRankNode struct {
	name          string
	wAudio        float64
	wCF           float64
	wConsensus    float64
	wPopularity   float64
	wLang         float64
	wTag          float64
	wDislike      float64
	wJitter       float64
	popSaturation float64
	limit         int
}

// NewMultiFeatureRankNode constructs a multi-feature ranking stage from pipeline JSON weights.
func NewMultiFeatureRankNode(cfg workflow.NodeConfig) (workflow.Node, error) {
	return &MultiFeatureRankNode{
		name:          cfg.Name,
		wAudio:        floatCfg(cfg.Config, "w_audio", 0.36),
		wCF:           floatCfg(cfg.Config, "w_cf", 0.28),
		wConsensus:    floatCfg(cfg.Config, "w_consensus", 0.14),
		wPopularity:   floatCfg(cfg.Config, "w_popularity", 0.12),
		wLang:         floatCfg(cfg.Config, "w_lang", 0.06),
		wTag:          floatCfg(cfg.Config, "w_tag", 0.06),
		wDislike:      floatCfg(cfg.Config, "w_dislike", 0.35),
		wJitter:       floatCfg(cfg.Config, "w_jitter", 0.04),
		popSaturation: floatCfg(cfg.Config, "pop_saturation", 120.0),
		limit:         intCfgAllowZero(cfg.Config, "limit", 0),
	}, nil
}

func (n *MultiFeatureRankNode) Name() string { return n.name }
func (n *MultiFeatureRankNode) Type() string { return "rank" }

func maxClusterSimVec(vec []float32, clusters [][]float32) float64 {
	if len(vec) == 0 || len(clusters) == 0 {
		return 0
	}
	var best float32
	for _, ctr := range clusters {
		if d := catalog.DotFloat32(vec, ctr); d > best {
			best = d
		}
	}
	return clampFloat64(float64(best), 0, 1)
}

func metaInt64(m map[string]interface{}, key string) int64 {
	if m == nil {
		return 0
	}
	switch v := m[key].(type) {
	case int64:
		return v
	case int:
		return int64(v)
	case float64:
		return int64(v)
	}
	return 0
}

func extractItemChannels(ctx *workflow.Context, item *model.Item) map[string]float64 {
	out := make(map[string]float64)
	if ctx != nil {
		for k, v := range ctx.ChannelScores(item) {
			if k == "" {
				continue
			}
			if prev, exists := out[k]; !exists || v > prev {
				out[k] = v
			}
		}
	}
	if item.MetaData != nil {
		if rawCh, ok := item.MetaData["channels"].(map[string]float64); ok {
			for k, v := range rawCh {
				if k == "" {
					continue
				}
				if prev, exists := out[k]; !exists || v > prev {
					out[k] = v
				}
			}
		}
	}
	if len(out) == 0 && item.Source != "" {
		out[item.Source] = item.Score
	}
	return out
}

func mergeCandidateMetaForRank(dst, src map[string]interface{}) {
	if dst == nil || src == nil {
		return
	}
	if metaInt(dst, "row_idx") < 0 {
		if r := metaInt(src, "row_idx"); r >= 0 {
			dst["row_idx"] = r
		}
	}
	if metaInt64(dst, "song_id") <= 0 {
		if sid := metaInt64(src, "song_id"); sid > 0 {
			dst["song_id"] = sid
		}
	}
	if metaString(dst, "artist") == "" {
		if a := metaString(src, "artist"); a != "" {
			dst["artist"] = a
		}
	}
	if metaString(dst, "language") == "" {
		if l := metaString(src, "language"); l != "" {
			dst["language"] = l
		}
	}
	if metaInt(dst, "n_playlists") <= 0 {
		if np := metaInt(src, "n_playlists"); np > 0 {
			dst["n_playlists"] = np
		}
	}
	if len(metaTags(dst, "top_tags")) == 0 {
		if tgs := metaTags(src, "top_tags"); len(tgs) > 0 {
			dst["top_tags"] = tgs
		}
	}
	for _, k := range []string{"best_seed", "graph_signal", "best_seed_artist"} {
		if metaString(dst, k) == "" {
			if v := metaString(src, k); v != "" {
				dst[k] = v
			}
		}
	}
	for _, k := range []string{"audio_sim", "cf_sim"} {
		if v := metaFloat(src, k); v > metaFloat(dst, k) {
			dst[k] = v
		}
	}
	if discIn, ok := src["is_discovery"].(bool); ok {
		if discCur, hasCur := dst["is_discovery"].(bool); hasCur {
			dst["is_discovery"] = discCur && discIn
		} else {
			dst["is_discovery"] = discIn
		}
	}
}

func isTitleExcluded(prof *profile.UserProfile, title string) bool {
	if prof == nil || len(prof.ExcludeTitles) == 0 || title == "" {
		return false
	}
	nt := catalog.NormalizeTitle(title)
	if nt == "" {
		return false
	}
	if _, dup := prof.ExcludeTitles[nt]; dup {
		return true
	}
	if _, dup := prof.ExcludeTitles[strings.ReplaceAll(nt, "·", "")]; dup {
		return true
	}
	bt := catalog.StripBaseTitle(nt)
	if bt != "" {
		if _, dup := prof.ExcludeTitles[bt]; dup {
			return true
		}
		if _, dup := prof.ExcludeTitles[strings.ReplaceAll(bt, "·", "")]; dup {
			return true
		}
	}
	return false
}

func (n *MultiFeatureRankNode) buildReason(
	prof *profile.UserProfile,
	row int,
	item *model.Item,
	fAudio, fCF float64,
	chCount int,
	tagList []string,
) string {
	bestSeed := metaString(item.MetaData, "best_seed")
	graphSig := metaString(item.MetaData, "graph_signal")
	isDisc, _ := item.MetaData["is_discovery"].(bool)

	if strings.HasPrefix(graphSig, "artist:") && row >= 0 && prof.Catalog != nil && row < prof.Catalog.Len() {
		art := prof.Catalog.PrimaryArtist(row)
		if art != "" && art != "未知艺人" {
			return fmt.Sprintf("来自你常听歌手「%s」的高口碑作品", prof.Catalog.Artist(row))
		}
	}
	if len(prof.SeedRows) == 0 {
		if row >= 0 && len(tagList) > 0 {
			return fmt.Sprintf("高口碑「%s」热门精选", strings.Join(tagList[:minInt(2, len(tagList))], " · "))
		}
		return "多语种高口碑精选推荐"
	}
	if isDisc && fAudio >= 0.72 {
		if bestSeed != "" {
			return fmt.Sprintf("声学纹理贴近《%s》的精选宝藏歌", bestSeed)
		}
		return "为你发掘的高契合度宝藏单曲"
	}
	if chCount >= 2 {
		if bestSeed != "" {
			return fmt.Sprintf("与你收藏的《%s》高度契合 · 多路共识推荐", bestSeed)
		}
		return "音频与歌单共现多路共识命中"
	}
	if bestSeed != "" {
		if fCF > fAudio {
			return fmt.Sprintf("喜欢《%s》的听众常同时收藏", bestSeed)
		}
		return fmt.Sprintf("旋律与情绪贴近你收藏的《%s》", bestSeed)
	}
	if len(tagList) > 0 {
		return fmt.Sprintf("契合你的「%s」偏好", strings.Join(tagList[:minInt(2, len(tagList))], " · "))
	}
	return "多模态综合匹配推荐"
}

func (n *MultiFeatureRankNode) Execute(ctx *workflow.Context) error {
	t0 := time.Now()
	candidates := ctx.GetCandidates()
	if len(candidates) == 0 {
		return nil
	}

	prof, err := profileFromContext(ctx)
	if err != nil {
		return err
	}

	// Modulate popularity preference per request (-1.0 indie .. +1.0 mainstream hits)
	popBias := 0.0
	if ctx.Options.PopularityBias != nil {
		popBias = clampFloat64(*ctx.Options.PopularityBias, -1.0, 1.0)
	}
	effPopW := n.wPopularity * (1.0 + 1.25*popBias)
	popDenom := math.Log1p(math.Max(10.0, n.popSaturation))
	rankNodeHash := hashTagName(n.name)

	// Pre-pass: resolve any uncataloged items (e.g. LLM recall without profile context) and merge duplicates on catalog row_idx
	deduped := make([]*model.Item, 0, len(candidates))
	byRow := make(map[int]*model.Item, len(candidates))
	byRowChannels := make(map[*model.Item]map[string]float64, len(candidates))

	for _, item := range candidates {
		if item == nil {
			continue
		}
		if item.MetaData == nil {
			item.MetaData = make(map[string]interface{})
		}
		chScores := extractItemChannels(ctx, item)
		row := metaInt(item.MetaData, "row_idx")
		if row < 0 && prof.Catalog != nil {
			hintArtist := metaString(item.MetaData, "artist")
			query := item.Name
			if hintArtist != "" {
				query = item.Name + " - " + hintArtist
			}
			if matchedRow, ok := prof.Catalog.ResolveSong(query, false); ok && matchedRow >= 0 && matchedRow < prof.Catalog.Len() {
				row = matchedRow
				s := prof.Catalog.SongView(row)
				item.MetaData["row_idx"] = row
				item.MetaData["song_id"] = s.ID
				if hintArtist == "" {
					item.MetaData["artist"] = s.Artist
				}
				if metaString(item.MetaData, "language") == "" {
					item.MetaData["language"] = s.Language
				}
				if metaInt(item.MetaData, "n_playlists") <= 0 {
					item.MetaData["n_playlists"] = s.NPlaylists
				}
				if len(metaTags(item.MetaData, "top_tags")) == 0 {
					item.MetaData["top_tags"] = s.TopTags
				}
			}
		}

		if row >= 0 {
			if prev, exists := byRow[row]; exists {
				prev.Score += item.Score
				prevCh := byRowChannels[prev]
				if prevCh == nil {
					prevCh = make(map[string]float64)
					byRowChannels[prev] = prevCh
				}
				for ch, sc := range chScores {
					if old, ok := prevCh[ch]; !ok || sc > old {
						prevCh[ch] = sc
					}
				}
				mergeCandidateMetaForRank(prev.MetaData, item.MetaData)
				continue
			}
			byRow[row] = item
		}
		byRowChannels[item] = chScores
		deduped = append(deduped, item)
	}

	// Compute base max recall score to gracefully handle external items lacking catalog row_idx
	maxRawScore := 1.0
	for _, c := range deduped {
		if c.Score > maxRawScore {
			maxRawScore = c.Score
		}
	}

	var audioBuf, cfBuf []float32
	filtered := make([]*model.Item, 0, len(deduped))
	for _, item := range deduped {
		row := metaInt(item.MetaData, "row_idx")
		hasCatalogRow := row >= 0 && prof.Catalog != nil && row < prof.Catalog.Len()

		// Final guard against disliked artists / excluded songs (for both cataloged & uncataloged items)
		if hasCatalogRow {
			if prof.IsExcluded(row, 0, 0, false) {
				continue
			}
		} else {
			if isTitleExcluded(prof, item.Name) {
				continue
			}
			blockedArt := false
			for _, a := range catalog.SplitArtists(metaString(item.MetaData, "artist")) {
				if _, blocked := prof.BlockedArtists[a]; blocked {
					blockedArt = true
					break
				}
			}
			if blockedArt {
				continue
			}
		}

		chMap := byRowChannels[item]
		chCount := len(chMap)
		if chCount <= 0 {
			chCount = 1
		}
		item.MetaData["channels"] = chMap
		item.MetaData["channel_count"] = chCount

		var fAudio, fCF, fCons, fPop, fLang, fTag, fDislike float64
		var tagsList []string

		if hasCatalogRow {
			var audioLoaded, audioOK bool
			getAudioVec := func() ([]float32, bool) {
				if !audioLoaded {
					audioLoaded = true
					if prof.AudioIdx.HasRow(row) {
						audioBuf, audioOK = prof.AudioIdx.CopyVector(row, audioBuf)
					}
				}
				return audioBuf, audioOK
			}
			var cfLoaded, cfOK bool
			getCFVec := func() ([]float32, bool) {
				if !cfLoaded {
					cfLoaded = true
					if prof.CFIdx.HasRow(row) {
						cfBuf, cfOK = prof.CFIdx.CopyVector(row, cfBuf)
					}
				}
				return cfBuf, cfOK
			}

			tagsList = prof.Catalog.TopTags(row)

			fAudio = clampFloat64(metaFloat(item.MetaData, "audio_sim"), 0, 1)
			if fAudio == 0 && len(prof.AudioClusters) > 0 {
				if v, ok := getAudioVec(); ok {
					fAudio = maxClusterSimVec(v, prof.AudioClusters)
					item.MetaData["audio_sim"] = round3(fAudio)
				}
			}
			fCF = clampFloat64(metaFloat(item.MetaData, "cf_sim"), 0, 1)
			if fCF == 0 && len(prof.CFClusters) > 0 {
				if v, ok := getCFVec(); ok {
					fCF = maxClusterSimVec(v, prof.CFClusters)
					item.MetaData["cf_sim"] = round3(fCF)
				}
			}
			if metaString(item.MetaData, "best_seed") == "" && len(prof.SeedRows) > 0 {
				if fCF > fAudio {
					if v, ok := getCFVec(); ok {
						if seedTitle := bestSeedTitleForVec(prof, v, "cf"); seedTitle != "" {
							item.MetaData["best_seed"] = seedTitle
						}
					}
				} else {
					if v, ok := getAudioVec(); ok {
						if seedTitle := bestSeedTitleForVec(prof, v, "audio"); seedTitle != "" {
							item.MetaData["best_seed"] = seedTitle
						}
					}
				}
			}

			fPop = clampFloat64(math.Log1p(float64(maxInt(0, prof.Catalog.NPlaylists(row))))/popDenom, 0, 1)
			if len(prof.LangDist) > 0 {
				fLang = clampFloat64(float64(prof.LangDist[prof.Catalog.Language(row)]), 0, 1)
			}
			if len(prof.TagAffinity) > 0 && len(tagsList) > 0 {
				var sumT float64
				for ti, tg := range tagsList {
					if aff, ok := prof.TagAffinity[tg]; ok {
						sumT += float64(aff) / float64(ti+1)
					}
				}
				fTag = clampFloat64(sumT/1.5, 0, 1)
			}
			if len(prof.DislikeVecs) > 0 {
				if v, ok := getAudioVec(); ok {
					if simBad := float64(prof.MaxDislikeSimilarityVec(v)); simBad > 0.65 {
						fDislike = clampFloat64((simBad-0.65)/0.35, 0, 1)
					}
				}
			}
		} else {
			// External LLM fallback candidate not present in local catalog
			fAudio = clampFloat64(item.Score/maxRawScore, 0, 1) * 0.75
			tagsList = metaTags(item.MetaData, "top_tags")
		}

		if len(prof.SeedRows) > 0 {
			fCons = clampFloat64(float64(chCount-1)/2.0, 0, 1)
		}

		var fJit float64
		if prof.Mode != profile.ModeDeterministic {
			var itemKeyHash uint64
			if sid := metaInt64(item.MetaData, "song_id"); sid > 0 {
				itemKeyHash = uint64(sid)
			} else if row >= 0 {
				itemKeyHash = uint64(row + 1)
			} else {
				itemKeyHash = uint64(hashTagName(catalog.NormalizeTitle(item.Name)))
			}
			fJit = splitMix64Float01(uint64(prof.RNGSeed) ^ uint64(rankNodeHash) ^ itemKeyHash*0x9e3779b97f4a7c15)
		}

		var audioTerm, cfTerm, consTerm, popTerm, langTerm, tagTerm, dislikeTerm, jitTerm, finalScore float64
		dislikeTerm = -n.wDislike * fDislike

		if len(prof.SeedRows) == 0 {
			// Cold start relies on popularity quality minus dislikes + freshness
			popTerm = clampFloat64(0.65*(1.0+0.4*popBias), 0.25, 0.90) * fPop
			if prof.Mode != profile.ModeDeterministic {
				jitTerm = 0.15 * fJit
			}
			finalScore = popTerm + dislikeTerm + jitTerm
		} else {
			audioTerm = n.wAudio * fAudio
			cfTerm = n.wCF * fCF
			consTerm = n.wConsensus * fCons
			popTerm = effPopW * fPop
			langTerm = n.wLang * fLang
			tagTerm = n.wTag * fTag
			jitTerm = n.wJitter * fJit
			finalScore = audioTerm + cfTerm + consTerm + popTerm + langTerm + tagTerm + dislikeTerm + jitTerm
		}

		item.Score = math.Round(finalScore*10000.0) / 100.0 // 0..100+ readable ranking score
		item.MetaData["score_breakdown"] = map[string]float64{
			"audio":           round3(audioTerm * 100),
			"cf":              round3(cfTerm * 100),
			"consensus":       round3(consTerm * 100),
			"popularity":      round3(popTerm * 100),
			"lang":            round3(langTerm * 100),
			"tag":             round3(tagTerm * 100),
			"dislike_penalty": round3(dislikeTerm * 100),
			"freshness":       round3(jitTerm * 100),
		}
		if hasCatalogRow {
			item.MetaData["reason"] = n.buildReason(prof, row, item, fAudio, fCF, chCount, tagsList)
		} else {
			item.MetaData["reason"] = n.buildReason(prof, -1, item, fAudio, fCF, chCount, tagsList)
		}
		filtered = append(filtered, item)
	}

	sort.SliceStable(filtered, func(i, j int) bool {
		if math.Abs(filtered[i].Score-filtered[j].Score) > 1e-9 {
			return filtered[i].Score > filtered[j].Score
		}
		npi, npj := metaInt(filtered[i].MetaData, "n_playlists"), metaInt(filtered[j].MetaData, "n_playlists")
		if npi != npj {
			return npi > npj
		}
		ri, rj := metaInt(filtered[i].MetaData, "row_idx"), metaInt(filtered[j].MetaData, "row_idx")
		if ri != rj {
			return ri < rj
		}
		return filtered[i].Name < filtered[j].Name
	})

	if n.limit > 0 && len(filtered) > n.limit {
		filtered = filtered[:n.limit]
	}

	ctx.UpdateCandidates(filtered)
	ctx.AddLog(fmt.Sprintf("MultiFeatureRank (%s) scored %d candidates in %v", n.name, len(filtered), time.Since(t0).Round(time.Millisecond)))
	return nil
}
