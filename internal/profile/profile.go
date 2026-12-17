package profile

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math/rand"
	"strings"
	"sync/atomic"
	"time"

	"recommend_engine/internal/catalog"
	"recommend_engine/internal/feedback"
	"recommend_engine/internal/history"
	"recommend_engine/internal/model"
)

const (
	ModeRefresh       = "refresh"
	ModeDaily         = "daily"
	ModeDeterministic = "deterministic"
)

var refreshSeq uint64

// UserProfile captures the resolved multi-interest vectors, dislikes, exposure bitsets, and RNG state for a request.
type UserProfile struct {
	UserID   string
	Scene    string
	Catalog  *catalog.Catalog
	AudioIdx *catalog.VectorIndex
	CFIdx    *catalog.VectorIndex

	TotalInputSeeds int
	MatchedSeeds    int
	HistoryExcluded int

	SeedRows    []int
	SeedWeights []float32
	SeedNames   map[int]string

	AudioSeedRows []int
	AudioSeedVecs [][]float32
	CFSeedRows    []int
	CFSeedVecs    [][]float32

	DislikeRows    []int
	DislikeVecs    [][]float32
	excludeBits    []uint64
	ExcludeTitles  map[string]struct{}
	BlockedArtists map[string]struct{}
	LangFilter     map[string]struct{}
	langFilterMask uint64
	hasLangFilter  bool

	LangDist     map[string]float32
	TagAffinity  map[string]float32
	LikedArtists map[string]float32

	AudioClusters       [][]float32
	AudioClusterWeights []float32
	CFClusters          [][]float32
	CFClusterWeights    []float32

	Mode          string
	DateKey       string
	RNGSeed       int64
	FeedbackCount int
}

// BuildParams configures BuildProfile.
type BuildParams struct {
	UserID        string
	Scene         string
	Favorites     []string
	Options       model.RecommendOptions
	Catalog       *catalog.Catalog
	AudioIdx      *catalog.VectorIndex
	CFIdx         *catalog.VectorIndex
	HistoryStore  history.Store
	FeedbackStore feedback.Store
	LookbackDays  int
	DefaultMode   string
	ClusterJitter float64
}

func resolveModeAndSeed(userID, scene string, opts model.RecommendOptions, defaultMode string) (mode, dateKey string, seed int64) {
	mode = strings.ToLower(strings.TrimSpace(opts.Mode))
	if mode == "" {
		mode = strings.ToLower(strings.TrimSpace(defaultMode))
	}
	switch mode {
	case ModeDaily, ModeDeterministic, ModeRefresh:
	default:
		mode = ModeRefresh
	}

	dateKey = strings.TrimSpace(opts.DateOverride)
	if len(dateKey) != 10 {
		dateKey = time.Now().Format("2006-01-02")
	} else if _, err := time.Parse("2006-01-02", dateKey); err != nil {
		dateKey = time.Now().Format("2006-01-02")
	}

	var rawKey string
	switch mode {
	case ModeDaily:
		rawKey = fmt.Sprintf("daily|%s|%s|%s", userID, scene, dateKey)
	case ModeDeterministic:
		rawKey = fmt.Sprintf("det|%s|%s|%s", userID, scene, opts.Seed)
	default:
		seq := atomic.AddUint64(&refreshSeq, 1)
		rawKey = fmt.Sprintf("refresh|%s|%s|%d|%d", userID, scene, time.Now().UnixNano(), seq)
	}
	sum := sha256.Sum256([]byte(rawKey))
	seed = int64(binary.LittleEndian.Uint64(sum[:8]))
	return mode, dateKey, seed
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func (p *UserProfile) markExcluded(row int) {
	if row >= 0 && row < len(p.excludeBits)*64 {
		p.excludeBits[row>>6] |= uint64(1) << uint(row&63)
	}
}

func (p *UserProfile) isRowExcluded(row int) bool {
	if row < 0 || row >= len(p.excludeBits)*64 {
		return false
	}
	return (p.excludeBits[row>>6] & (uint64(1) << uint(row&63))) != 0
}

// BuildProfile resolves user seeds, recent plays, persistent feedback, 14-day history, and multi-interest clusters.
func BuildProfile(p BuildParams) *UserProfile {
	mode, dateKey, rngSeed := resolveModeAndSeed(p.UserID, p.Scene, p.Options, p.DefaultMode)
	rng := rand.New(rand.NewSource(rngSeed))

	nSongs := p.Catalog.Len()
	prof := &UserProfile{
		UserID:         p.UserID,
		Scene:          p.Scene,
		Catalog:        p.Catalog,
		AudioIdx:       p.AudioIdx,
		CFIdx:          p.CFIdx,
		SeedNames:      make(map[int]string),
		excludeBits:    make([]uint64, (nSongs+63)/64),
		ExcludeTitles:  make(map[string]struct{}),
		BlockedArtists: make(map[string]struct{}),
		LangFilter:     make(map[string]struct{}),
		LangDist:       make(map[string]float32),
		TagAffinity:    make(map[string]float32),
		LikedArtists:   make(map[string]float32),
		Mode:           mode,
		DateKey:        dateKey,
		RNGSeed:        rngSeed,
	}

	for _, lf := range p.Options.LanguageFilter {
		l := strings.TrimSpace(strings.ToLower(lf))
		if l != "" {
			prof.LangFilter[l] = struct{}{}
			prof.hasLangFilter = true
			if lid, ok := p.Catalog.LangIDFor(l); ok && lid < 64 {
				prof.langFilterMask |= uint64(1) << lid
			}
		}
	}

	var fbState feedback.UserState
	if p.FeedbackStore != nil {
		fbState = p.FeedbackStore.GetUserState(p.UserID)
		prof.FeedbackCount = fbState.EventCount
	}
	prof.TotalInputSeeds = len(p.Favorites) + len(p.Options.RecentPlays) + len(fbState.LikedSongs) + len(fbState.RecentPlays)

	// Collect hard dislikes separately from temporary skips (skips only exclude, never repel audio vectors)
	hardDislikes := make([]string, 0, len(p.Options.Dislikes)+len(fbState.DislikedSongs))
	hardDislikes = append(hardDislikes, p.Options.Dislikes...)
	hardDislikes = append(hardDislikes, fbState.DislikedSongs...)

	dislikeSet := make(map[int]struct{})
	for _, r := range p.Catalog.ResolveSongsExact(hardDislikes) {
		dislikeSet[r] = struct{}{}
		prof.markExcluded(r)
		prof.DislikeRows = append(prof.DislikeRows, r)
	}
	catalog.CollectSeenTitles(hardDislikes, prof.ExcludeTitles)

	if len(fbState.SkippedSongs) > 0 {
		for _, r := range p.Catalog.ResolveSongsExact(fbState.SkippedSongs) {
			prof.markExcluded(r)
		}
		catalog.CollectSeenTitles(fbState.SkippedSongs, prof.ExcludeTitles)
	}

	for _, rawA := range append(append([]string{}, p.Options.DislikeArtists...), fbState.DislikedArtists...) {
		for _, a := range catalog.SplitArtists(rawA) {
			if a != "" {
				prof.BlockedArtists[a] = struct{}{}
			}
		}
	}

	// Exclude recent recommendation history directly inside recall scans
	lookback := p.LookbackDays
	if lookback < 0 {
		lookback = 0
	}
	if p.HistoryStore != nil && lookback > 0 {
		var recentHist []string
		var err error
		if mode == ModeDaily {
			recentHist, err = p.HistoryStore.GetHistoryExcludingDate(p.UserID, p.Scene, lookback, dateKey)
		} else {
			recentHist, err = p.HistoryStore.GetRecentHistory(p.UserID, p.Scene, lookback)
		}
		if err == nil && len(recentHist) > 0 {
			prof.HistoryExcluded = len(recentHist)
			catalog.CollectSeenTitles(recentHist, prof.ExcludeTitles)
			for _, hr := range p.Catalog.ResolveSongsExact(recentHist) {
				prof.markExcluded(hr)
			}
		}
	}

	// Resolve weighted positive seeds: Favorites (1.0), Persisted Likes (1.6), Recent Plays (1.8)
	seedWeightByRow := make(map[int]float32)
	addWeightedSeeds := func(items []string, w float32, countTowardInput bool) {
		rows := p.Catalog.ResolveFavorites(items)
		for _, r := range rows {
			// Disliked songs or blocked artists (including collaborators) cannot act as positive anchors
			if _, bad := dislikeSet[r]; bad {
				continue
			}
			if isArtistBlocked(prof.BlockedArtists, p.Catalog.Artist(r)) {
				continue
			}
			if prev, exists := seedWeightByRow[r]; !exists || w > prev {
				seedWeightByRow[r] = w
			}
			prof.markExcluded(r)
			prof.SeedNames[r] = p.Catalog.Name(r)
		}
		if countTowardInput {
			catalog.CollectSeenTitles(items, prof.ExcludeTitles)
		}
	}

	addWeightedSeeds(p.Favorites, 1.0, true)
	addWeightedSeeds(fbState.LikedSongs, 1.6, true)
	addWeightedSeeds(fbState.RecentPlays, 1.5, false)
	addWeightedSeeds(p.Options.RecentPlays, 1.8, false)
	catalog.CollectSeenTitles(p.Options.RecentPlays, prof.ExcludeTitles)

	// Materialize deterministic slice ordering by row index
	prof.SeedRows = make([]int, 0, len(seedWeightByRow))
	for r := range seedWeightByRow {
		prof.SeedRows = append(prof.SeedRows, r)
		if nt := catalog.NormalizeTitle(p.Catalog.Name(r)); nt != "" {
			prof.ExcludeTitles[nt] = struct{}{}
			if bt := catalog.StripBaseTitle(nt); bt != "" {
				prof.ExcludeTitles[bt] = struct{}{}
			}
		}
	}
	// Pre-expand all blocked artists and excluded titles into O(1) excludeBits bitset
	for art := range prof.BlockedArtists {
		for _, r := range p.Catalog.RowsByArtist(art) {
			prof.markExcluded(r)
		}
	}
	for title := range prof.ExcludeTitles {
		for _, r := range p.Catalog.MatchTitleRows(title) {
			prof.markExcluded(r)
		}
	}

	// Sort ascending for reproducibility across Go map iteration randomness
	for i := 1; i < len(prof.SeedRows); i++ {
		for j := i; j > 0 && prof.SeedRows[j] < prof.SeedRows[j-1]; j-- {
			prof.SeedRows[j], prof.SeedRows[j-1] = prof.SeedRows[j-1], prof.SeedRows[j]
		}
	}
	prof.MatchedSeeds = len(prof.SeedRows)
	prof.SeedWeights = make([]float32, len(prof.SeedRows))

	// Aggregate language distribution, tag affinity, and artist affinity
	var totalLangW, totalTagW float32
	for i, r := range prof.SeedRows {
		w := seedWeightByRow[r]
		prof.SeedWeights[i] = w
		if lang := p.Catalog.Language(r); lang != "" {
			prof.LangDist[lang] += w
			totalLangW += w
		}
		for idxT, tag := range p.Catalog.TopTags(r) {
			if tag == "" {
				continue
			}
			// Top-1 tag carries slightly stronger weight
			tw := w / float32(idxT+1)
			prof.TagAffinity[tag] += tw
			totalTagW += tw
		}
		for _, art := range catalog.SplitArtists(p.Catalog.Artist(r)) {
			if _, blocked := prof.BlockedArtists[art]; !blocked && art != "未知艺人" {
				prof.LikedArtists[art] += w
			}
		}
	}
	if totalLangW > 0 {
		for k, v := range prof.LangDist {
			prof.LangDist[k] = v / totalLangW
		}
	}
	if totalTagW > 0 {
		maxTag := float32(0)
		for _, v := range prof.TagAffinity {
			if v > maxTag {
				maxTag = v
			}
		}
		if maxTag > 0 {
			for k, v := range prof.TagAffinity {
				prof.TagAffinity[k] = v / maxTag
			}
		}
	}

	// Build dislike vectors in audio space for repulsion
	var meanDislike []float32
	if p.AudioIdx != nil && len(prof.DislikeRows) > 0 {
		meanDislike = make([]float32, p.AudioIdx.Dim)
		cnt := 0
		for _, dr := range prof.DislikeRows {
			if vec, ok := p.AudioIdx.CopyVector(dr, nil); ok {
				prof.DislikeVecs = append(prof.DislikeVecs, vec)
				for j := range vec {
					meanDislike[j] += vec[j]
				}
				cnt++
			}
		}
		if cnt > 0 && !catalog.NormalizeInPlace(meanDislike) {
			meanDislike = nil
		}
	}

	// Helper to build weighted spherical K-Means++ clusters while caching up to 64 seed vectors
	buildSpaceClusters := func(
		vIdx *catalog.VectorIndex,
		applyRepulsion bool,
		outSeedRows *[]int,
		outSeedVecs *[][]float32,
	) ([][]float32, []float32) {
		if vIdx == nil || len(prof.SeedRows) == 0 {
			return nil, nil
		}
		vecs := make([][]float32, 0, len(prof.SeedRows))
		wts := make([]float32, 0, len(prof.SeedRows))
		for i, r := range prof.SeedRows {
			if v, ok := vIdx.CopyVector(r, nil); ok {
				vecs = append(vecs, v)
				wts = append(wts, prof.SeedWeights[i])
				if len(*outSeedRows) < 64 {
					*outSeedRows = append(*outSeedRows, r)
					*outSeedVecs = append(*outSeedVecs, v)
				}
			}
		}
		if len(vecs) == 0 {
			return nil, nil
		}

		var centers [][]float32
		var cWeights []float32
		if len(vecs) <= 5 {
			centers = make([][]float32, len(vecs))
			cWeights = make([]float32, len(wts))
			for i, v := range vecs {
				cp := make([]float32, len(v))
				copy(cp, v)
				centers[i] = cp
				cWeights[i] = wts[i]
			}
		} else {
			k := clampInt(len(vecs)/4, 2, 10)
			centers, cWeights = catalog.WeightedSphericalKMeans(vecs, wts, vIdx.Dim, k, 12)
		}

		// Apply gentle repulsion from disliked centroid and seeded cluster weight jitter
		for c := range centers {
			if applyRepulsion && meanDislike != nil && len(meanDislike) == len(centers[c]) {
				sim := catalog.DotFloat32(centers[c], meanDislike)
				if sim > 0.35 {
					for j := range centers[c] {
						centers[c][j] -= 0.18 * meanDislike[j]
					}
					catalog.NormalizeInPlace(centers[c])
				}
			}
			if mode != ModeDeterministic && p.ClusterJitter > 0 && len(centers) > 1 {
				factor := 1.0 + (rng.Float64()*2.0-1.0)*p.ClusterJitter
				if factor < 0.25 {
					factor = 0.25
				}
				cWeights[c] *= float32(factor)
			}
		}
		return centers, cWeights
	}

	prof.AudioClusters, prof.AudioClusterWeights = buildSpaceClusters(p.AudioIdx, true, &prof.AudioSeedRows, &prof.AudioSeedVecs)
	prof.CFClusters, prof.CFClusterWeights = buildSpaceClusters(p.CFIdx, false, &prof.CFSeedRows, &prof.CFSeedVecs)
	return prof
}

func isArtistBlocked(blocked map[string]struct{}, rawArtist string) bool {
	if len(blocked) == 0 || rawArtist == "" {
		return false
	}
	for _, a := range catalog.SplitArtists(rawArtist) {
		if _, ok := blocked[a]; ok {
			return true
		}
	}
	return false
}

// IsExcluded reports whether candidate row r (or its artist/title/language) must be skipped for this user.
func (p *UserProfile) IsExcluded(row int, minPl, maxPl int, filterFanfic bool) bool {
	if p == nil || row < 0 || row >= p.Catalog.Len() {
		return true
	}
	if p.isRowExcluded(row) {
		return true
	}
	npl := p.Catalog.NPlaylists(row)
	if npl < minPl {
		return true
	}
	if maxPl > 0 && npl > maxPl {
		return true
	}
	if filterFanfic && p.Catalog.IsFanfic(row) {
		return true
	}
	if p.hasLangFilter {
		lid := p.Catalog.LangID(row)
		if lid == 0 || lid >= 64 || (p.langFilterMask&(uint64(1)<<lid)) == 0 {
			return true
		}
	}
	return false
}

// MaxDislikeSimilarityVec computes the max audio cosine similarity against preloaded L2-normalized dislike vectors.
func (p *UserProfile) MaxDislikeSimilarityVec(audioVec []float32) float32 {
	if len(audioVec) == 0 || len(p.DislikeVecs) == 0 {
		return 0
	}
	var maxSim float32
	for _, dv := range p.DislikeVecs {
		if sim := catalog.DotFloat32(audioVec, dv); sim > maxSim {
			maxSim = sim
		}
	}
	if maxSim < 0 {
		return 0
	}
	return maxSim
}

// MaxDislikeSimilarity returns the highest audio cosine similarity to any explicitly disliked song.
func (p *UserProfile) MaxDislikeSimilarity(row int) float32 {
	if p.AudioIdx == nil || len(p.DislikeVecs) == 0 {
		return 0
	}
	var stackBuf [256]float32
	vec, ok := p.AudioIdx.CopyVector(row, stackBuf[:0])
	if !ok {
		return 0
	}
	return p.MaxDislikeSimilarityVec(vec)
}
