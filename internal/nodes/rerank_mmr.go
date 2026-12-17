package nodes

import (
	"fmt"
	"math"
	"strings"
	"time"

	"recommend_engine/internal/catalog"
	"recommend_engine/internal/model"
	"recommend_engine/internal/workflow"
)

// MMRRerankNode applies Maximal Marginal Relevance (MMR) diversity reranking, artist-spacing windows,
// global per-artist caps, base-title deduplication, and controlled exploration slot injection.
type MMRRerankNode struct {
	name           string
	limit          int
	lambda         float64
	mmrWindow      int
	maxPerArtist   int
	artistWindow   int
	exploreRatio   float64
	exploreMinSim  float64
	exploreMaxPl   int
	dedupBaseTitle bool
}

// NewMMRRerankNode creates an MMRRerankNode from pipeline configuration.
func NewMMRRerankNode(cfg workflow.NodeConfig) (workflow.Node, error) {
	return &MMRRerankNode{
		name:           cfg.Name,
		limit:          intCfg(cfg.Config, "limit", 30),
		lambda:         floatCfg(cfg.Config, "lambda", 0.78),
		mmrWindow:      intCfg(cfg.Config, "mmr_window", 8),
		maxPerArtist:   intCfgAllowZero(cfg.Config, "max_per_artist", 2),
		artistWindow:   intCfgAllowZero(cfg.Config, "artist_window", 5),
		exploreRatio:   floatCfg(cfg.Config, "explore_ratio", 0.15),
		exploreMinSim:  floatCfg(cfg.Config, "explore_min_sim", 0.75),
		exploreMaxPl:   intCfgAllowZero(cfg.Config, "explore_max_pl", 35),
		dedupBaseTitle: boolCfg(cfg.Config, "dedup_base_title", true),
	}, nil
}

func (n *MMRRerankNode) Name() string { return n.name }
func (n *MMRRerankNode) Type() string { return "rerank" }

func computeExploreSlots(limit int, ratio float64, hasSeeds bool) map[int]bool {
	slots := make(map[int]bool)
	if !hasSeeds || ratio <= 0 || limit < 5 {
		return slots
	}
	avail := limit - 3
	if avail <= 0 {
		return slots
	}
	target := int(math.Round(float64(limit) * ratio))
	if target < 1 {
		target = 1
	}
	if target > avail {
		target = avail
	}
	// Never place exploration in top 3 slots; distribute evenly across [3, limit-1] so explore_ratio up to 0.5 fits cleanly.
	for i := 0; i < target; i++ {
		pos := 3 + int(math.Floor((float64(i)+0.5)*float64(avail)/float64(target)))
		if pos < 3 {
			pos = 3
		}
		if pos >= limit {
			pos = limit - 1
		}
		if slots[pos] {
			placed := false
			for d := 1; d < limit; d++ {
				if pos+d < limit && !slots[pos+d] {
					pos += d
					placed = true
					break
				}
				if pos-d >= 3 && !slots[pos-d] {
					pos -= d
					placed = true
					break
				}
			}
			if !placed {
				continue
			}
		}
		slots[pos] = true
	}
	return slots
}

func (n *MMRRerankNode) Execute(ctx *workflow.Context) error {
	t0 := time.Now()
	candidates := ctx.GetCandidates()
	if len(candidates) == 0 {
		return nil
	}

	prof, err := profileFromContext(ctx)
	if err != nil {
		return err
	}

	limit := n.limit
	if ctx.Options.Count > 0 {
		limit = minInt(ctx.Options.Count, 100)
	}
	if limit > len(candidates) {
		limit = len(candidates)
	}

	exploreRatio := n.exploreRatio
	if ctx.Options.ExploreRatio != nil {
		exploreRatio = clampFloat64(*ctx.Options.ExploreRatio, 0.0, 0.5)
	}
	exploreSlots := computeExploreSlots(limit, exploreRatio, len(prof.SeedRows) > 0)

	// Normalize relevance scores to [0, 1] so MMR lambda balances relevance and cosine similarity cleanly
	minSc, maxSc := candidates[0].Score, candidates[0].Score
	for _, c := range candidates {
		if c.Score < minSc {
			minSc = c.Score
		}
		if c.Score > maxSc {
			maxSc = c.Score
		}
	}
	span := maxSc - minSc
	if span < 1e-6 {
		span = 1.0
	}

	isExploreCand := func(c *model.Item) bool {
		isDisc, _ := c.MetaData["is_discovery"].(bool)
		if isDisc {
			return true
		}
		pl := metaInt(c.MetaData, "n_playlists")
		au := metaFloat(c.MetaData, "audio_sim")
		return pl > 0 && pl <= n.exploreMaxPl && au >= n.exploreMinSim
	}

	used := make([]bool, len(candidates))
	pickedIdx := make([]int, 0, limit)
	selected := make([]*model.Item, 0, limit)
	artistCnt := make(map[string]int, limit)
	lastArtistSlot := make(map[string]int, limit)
	seenTitles := make(map[string]struct{}, limit)

	// Lazily load audio vectors once per surviving candidate so MMR similarity has zero syscalls inside the inner loop.
	candVecs := make([][]float32, len(candidates))
	candVecAttempted := make([]bool, len(candidates))
	getCandVec := func(idx int) []float32 {
		if candVecAttempted[idx] {
			return candVecs[idx]
		}
		candVecAttempted[idx] = true
		if prof.AudioIdx == nil {
			return nil
		}
		if row := metaInt(candidates[idx].MetaData, "row_idx"); row >= 0 && prof.AudioIdx.HasRow(row) {
			if v, ok := prof.AudioIdx.CopyVector(row, nil); ok {
				candVecs[idx] = v
			}
		}
		return candVecs[idx]
	}

	candArtist := func(c *model.Item) string {
		if row := metaInt(c.MetaData, "row_idx"); row >= 0 && prof.Catalog != nil && row < prof.Catalog.Len() {
			return prof.Catalog.PrimaryArtist(row)
		}
		return catalog.ExtractPrimaryArtist(metaString(c.MetaData, "artist"))
	}
	candBaseTitle := func(c *model.Item) string {
		if row := metaInt(c.MetaData, "row_idx"); row >= 0 && prof.Catalog != nil && row < prof.Catalog.Len() {
			return prof.Catalog.BaseTitle(row)
		}
		return catalog.StripBaseTitle(catalog.NormalizeTitle(c.Name))
	}

	selectBest := func(slotIdx int, wantExplore, enforceArtistCap, enforceWindow, enforceDedup bool) int {
		bestI := -1
		bestVal := -math.MaxFloat64
		winStart := maxInt(0, len(pickedIdx)-n.mmrWindow)

		for i, c := range candidates {
			if used[i] {
				continue
			}
			if wantExplore && !isExploreCand(c) {
				continue
			}
			art := candArtist(c)
			if enforceArtistCap && n.maxPerArtist > 0 && art != "" && artistCnt[art] >= n.maxPerArtist {
				continue
			}
			if enforceWindow && n.artistWindow > 0 && art != "" {
				if prevPos, ok := lastArtistSlot[art]; ok && (slotIdx-prevPos) < n.artistWindow {
					continue
				}
			}
			bt := candBaseTitle(c)
			if enforceDedup && n.dedupBaseTitle && bt != "" {
				if _, dup := seenTitles[bt]; dup {
					continue
				}
				if _, dup := seenTitles[strings.ReplaceAll(bt, "·", "")]; dup {
					continue
				}
			}

			normRel := (c.Score - minSc) / span
			var maxPairSim float64
			if v := getCandVec(i); len(v) > 0 {
				for _, prevIdx := range pickedIdx[winStart:] {
					if pv := getCandVec(prevIdx); len(pv) > 0 {
						if sim := float64(catalog.DotFloat32(v, pv)); sim > maxPairSim {
							maxPairSim = sim
						}
					}
				}
			}
			val := n.lambda*normRel - (1.0-n.lambda)*maxPairSim
			if val > bestVal {
				bestVal = val
				bestI = i
			}
		}
		return bestI
	}

	explorePlaced := 0
	for slot := 0; slot < limit; slot++ {
		wantExp := exploreSlots[slot]
		pickIdx := -1
		placedAsExplore := false

		if wantExp {
			pickIdx = selectBest(slot, true, true, true, true)
			if pickIdx < 0 {
				pickIdx = selectBest(slot, true, true, false, true)
			}
			if pickIdx >= 0 {
				placedAsExplore = true
			}
		}
		if pickIdx < 0 {
			pickIdx = selectBest(slot, false, true, true, true)
		}
		if pickIdx < 0 {
			pickIdx = selectBest(slot, false, true, false, true)
		}
		if pickIdx < 0 {
			pickIdx = selectBest(slot, false, false, false, true)
		}
		if pickIdx < 0 {
			pickIdx = selectBest(slot, false, false, false, false)
		}
		if pickIdx < 0 {
			break
		}

		used[pickIdx] = true
		chosen := candidates[pickIdx]
		if chosen.MetaData == nil {
			chosen.MetaData = make(map[string]interface{})
		}
		if placedAsExplore {
			chosen.MetaData["slot_type"] = "exploration"
			if bestSeed := metaString(chosen.MetaData, "best_seed"); bestSeed != "" {
				chosen.MetaData["reason"] = fmt.Sprintf("探索雷达 · 声学贴近《%s》的高潜宝藏曲", bestSeed)
			} else {
				chosen.MetaData["reason"] = "探索雷达 · 为你发掘的高契合度宝藏单曲"
			}
			explorePlaced++
		} else {
			chosen.MetaData["slot_type"] = "main"
		}

		pickedIdx = append(pickedIdx, pickIdx)
		art := candArtist(chosen)
		if art != "" {
			artistCnt[art]++
			lastArtistSlot[art] = slot
		}
		bt := candBaseTitle(chosen)
		if bt != "" {
			seenTitles[bt] = struct{}{}
			seenTitles[strings.ReplaceAll(bt, "·", "")] = struct{}{}
		}
		delete(chosen.MetaData, "row_idx")
		selected = append(selected, chosen)
	}

	ctx.UpdateCandidates(selected)
	ctx.SetExtra("explore_slots_filled", explorePlaced)
	ctx.AddLog(fmt.Sprintf(
		"MMRRerank (%s) selected %d items (explore=%d, lambda=%.2f, max_artist=%d) in %v",
		n.name, len(selected), explorePlaced, n.lambda, n.maxPerArtist, time.Since(t0).Round(time.Millisecond),
	))
	return nil
}
