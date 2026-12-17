package nodes

import (
	"fmt"
	"math"
	"strings"

	"recommend_engine/internal/catalog"
	"recommend_engine/internal/feedback"
	"recommend_engine/internal/history"
	"recommend_engine/internal/profile"
	"recommend_engine/internal/workflow"
)

// ProfileBuilderNode builds the shared UserProfile (multi-interest clusters, dislikes, and 14-day history mask).
type ProfileBuilderNode struct {
	name          string
	catalog       *catalog.Catalog
	audioIdx      *catalog.VectorIndex
	cfIdx         *catalog.VectorIndex
	historyStore  history.Store
	feedbackStore feedback.Store
	lookbackDays  int
	defaultMode   string
	clusterJitter float64
}

// NewProfileBuilderNode creates a ProfileBuilderNode backed by cached shared catalog and Int8 vector indexes.
func NewProfileBuilderNode(
	cfg workflow.NodeConfig,
	historyStore history.Store,
	feedbackStore feedback.Store,
) (workflow.Node, error) {
	catPath, _ := cfg.Config["catalog_path"].(string)
	audioPath, _ := cfg.Config["audio_index_path"].(string)
	cfPath, _ := cfg.Config["cf_index_path"].(string)
	if catPath == "" {
		return nil, fmt.Errorf("profile_builder '%s' requires 'catalog_path'", cfg.Name)
	}

	cat, err := catalog.LoadCatalogCached(catPath)
	if err != nil {
		return nil, err
	}
	var audioIdx, cfIdx *catalog.VectorIndex
	if audioPath != "" {
		audioIdx, err = catalog.LoadVectorIndexCached(audioPath, cat.Len())
		if err != nil {
			return nil, err
		}
	}
	if cfPath != "" {
		cfIdx, err = catalog.LoadVectorIndexCached(cfPath, cat.Len())
		if err != nil {
			return nil, err
		}
	}

	defaultMode, _ := cfg.Config["default_mode"].(string)
	if defaultMode == "" {
		defaultMode = profile.ModeRefresh
	}

	return &ProfileBuilderNode{
		name:          cfg.Name,
		catalog:       cat,
		audioIdx:      audioIdx,
		cfIdx:         cfIdx,
		historyStore:  historyStore,
		feedbackStore: feedbackStore,
		lookbackDays:  intCfgAllowZero(cfg.Config, "lookback_days", 14),
		defaultMode:   defaultMode,
		clusterJitter: floatCfg(cfg.Config, "cluster_jitter", 0.15),
	}, nil
}

func (n *ProfileBuilderNode) Name() string { return n.name }
func (n *ProfileBuilderNode) Type() string { return "profile" }

func (n *ProfileBuilderNode) Execute(ctx *workflow.Context) error {
	scene := ctx.Scene
	if scene == "" {
		if d, ok := ctx.Config["domain"].(string); ok && d != "" {
			scene = d
		} else {
			scene = "music"
		}
	}

	prof := profile.BuildProfile(profile.BuildParams{
		UserID:        ctx.UserID,
		Scene:         scene,
		Favorites:     ctx.User.Favorites,
		Options:       ctx.Options,
		Catalog:       n.catalog,
		AudioIdx:      n.audioIdx,
		CFIdx:         n.cfIdx,
		HistoryStore:  n.historyStore,
		FeedbackStore: n.feedbackStore,
		LookbackDays:  n.lookbackDays,
		DefaultMode:   n.defaultMode,
		ClusterJitter: n.clusterJitter,
	})
	ctx.Profile = prof
	ctx.SetExtra("matched_seeds", prof.MatchedSeeds)
	ctx.SetExtra("total_input_seeds", prof.TotalInputSeeds)
	ctx.SetExtra("history_excluded", prof.HistoryExcluded)
	ctx.SetExtra("mode", prof.Mode)
	ctx.SetExtra("date_key", prof.DateKey)
	ctx.SetExtra("feedback_count", prof.FeedbackCount)
	ctx.SetExtra("audio_clusters", len(prof.AudioClusters))
	ctx.SetExtra("cf_clusters", len(prof.CFClusters))

	ctx.AddLog(fmt.Sprintf(
		"ProfileBuilder (%s): mode=%s date=%s matched=%d/%d seeds, clusters(A=%d,CF=%d), hist_excl=%d, fb=%d",
		n.name, prof.Mode, prof.DateKey, prof.MatchedSeeds, prof.TotalInputSeeds,
		len(prof.AudioClusters), len(prof.CFClusters), prof.HistoryExcluded, prof.FeedbackCount,
	))
	return nil
}

// Shared helpers used across v2 nodes in package nodes.

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func clampFloat64(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func round3(v float64) float64 {
	return math.Round(v*1000.0) / 1000.0
}

func strCfg(m map[string]interface{}, key, def string) string {
	if v, ok := m[key].(string); ok && v != "" {
		return v
	}
	return def
}

func metaFloat(m map[string]interface{}, key string) float64 {
	if m == nil {
		return 0
	}
	switch v := m[key].(type) {
	case float64:
		return v
	case float32:
		return float64(v)
	case int:
		return float64(v)
	case int64:
		return float64(v)
	}
	return 0
}

func metaInt(m map[string]interface{}, key string) int {
	if m == nil {
		return -1
	}
	switch v := m[key].(type) {
	case int:
		return v
	case int64:
		return int(v)
	case float64:
		return int(v)
	}
	return -1
}

func metaString(m map[string]interface{}, key string) string {
	if m == nil {
		return ""
	}
	s, _ := m[key].(string)
	return s
}

func metaTags(m map[string]interface{}, key string) []string {
	if m == nil {
		return nil
	}
	switch v := m[key].(type) {
	case []string:
		return v
	case []interface{}:
		out := make([]string, 0, len(v))
		for _, el := range v {
			if s, ok := el.(string); ok {
				out = append(out, s)
			}
		}
		return out
	}
	return nil
}

func hashTagName(s string) int64 {
	var h int64 = 1469598103934665603
	for i := 0; i < len(s); i++ {
		h ^= int64(s[i])
		h *= 1099511628211
	}
	return h
}

func splitMix64Float01(x uint64) float64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	x = x ^ (x >> 31)
	return float64(x>>11) / float64(uint64(1)<<53)
}

func profileFromContext(ctx *workflow.Context) (*profile.UserProfile, error) {
	if ctx.Profile == nil {
		return nil, fmt.Errorf("workflow Context.Profile is nil (ensure profile_builder runs before vector/graph/rank nodes)")
	}
	prof, ok := ctx.Profile.(*profile.UserProfile)
	if !ok || prof == nil {
		return nil, fmt.Errorf("unexpected Context.Profile type %T", ctx.Profile)
	}
	return prof, nil
}

func bestSeedTitleForVec(prof *profile.UserProfile, vec []float32, space string) string {
	if prof == nil || len(vec) == 0 {
		return ""
	}
	var seedRows []int
	var seedVecs [][]float32
	if strings.EqualFold(space, "cf") {
		seedRows = prof.CFSeedRows
		seedVecs = prof.CFSeedVecs
	} else {
		seedRows = prof.AudioSeedRows
		seedVecs = prof.AudioSeedVecs
	}
	if len(seedRows) == 0 || len(seedRows) != len(seedVecs) {
		return ""
	}
	bestRow := -1
	bestSim := float32(-math.MaxFloat32)
	for i, sv := range seedVecs {
		if sim := catalog.DotFloat32(vec, sv); sim > bestSim {
			bestSim = sim
			bestRow = seedRows[i]
		}
	}
	if bestRow >= 0 && bestSim > 0.25 {
		return prof.Catalog.Name(bestRow)
	}
	return ""
}

func bestSeedTitleForRow(prof *profile.UserProfile, row int, space string) string {
	if len(prof.SeedRows) == 0 {
		return ""
	}
	var vIdx *catalog.VectorIndex
	if strings.EqualFold(space, "cf") {
		vIdx = prof.CFIdx
	} else {
		vIdx = prof.AudioIdx
	}
	if !vIdx.HasRow(row) {
		return ""
	}
	var stackBuf [256]float32
	vec, ok := vIdx.CopyVector(row, stackBuf[:0])
	if !ok {
		return ""
	}
	return bestSeedTitleForVec(prof, vec, space)
}
