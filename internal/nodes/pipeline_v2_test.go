package nodes

import (
	"compress/gzip"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"recommend_engine/internal/catalog"
	"recommend_engine/internal/feedback"
	"recommend_engine/internal/history"
	"recommend_engine/internal/model"
	"recommend_engine/internal/workflow"
)

func buildV2SyntheticEnv(t *testing.T) (catPath, audioIdxPath, cfIdxPath string, hist *history.FileStore, fb *feedback.FileStore) {
	t.Helper()
	dir := t.TempDir()
	dim := 16

	songs := make([]catalog.Song, 0, 48)
	audioVecs := make([][]float32, 0, 48)
	cfVecs := make([][]float32, 0, 48)

	// 25 mainstream Chinese pop/folk songs (cluster axis 0,1) across 15 distinct artists
	for i := 0; i < 25; i++ {
		artist := fmt.Sprintf("歌手_%02d", i%15)
		tags := []string{"华语", "流行"}
		if i%3 == 0 {
			tags = []string{"华语", "民谣"}
		}
		songs = append(songs, catalog.Song{
			ID:         int64(100 + i),
			Name:       fmt.Sprintf("华语热歌_%02d", i),
			Artist:     artist,
			Language:   "zh",
			NPlaylists: 40 - i,
			TopTags:    tags,
		})
		audioVecs = append(audioVecs, makeBasisVec(dim, 0, 1, 0.25+float32(i)*0.01))
		cfVecs = append(cfVecs, makeBasisVec(dim, 0, 2, 0.20+float32(i)*0.01))
	}

	// 8 lower-popularity / discovery Chinese tracks closely matching cluster axis 0,1
	for i := 0; i < 8; i++ {
		songs = append(songs, catalog.Song{
			ID:         int64(200 + i),
			Name:       fmt.Sprintf("宝藏单曲_%02d", i),
			Artist:     fmt.Sprintf("独立音乐人_%02d", i),
			Language:   "zh",
			NPlaylists: 3 + i,
			TopTags:    []string{"华语", "民谣"},
		})
		audioVecs = append(audioVecs, makeBasisVec(dim, 0, 1, 0.28+float32(i)*0.005))
		cfVecs = append(cfVecs, make([]float32, dim)) // zero CF row to exercise cross-channel completion!
	}

	// 5 disliked-style tracks on orthogonal cluster axis 8,9 (plus one explicitly blocked artist)
	for i := 0; i < 5; i++ {
		art := fmt.Sprintf("反感风格歌手_%d", i)
		if i == 4 {
			art = "屏蔽歌手X"
		}
		songs = append(songs, catalog.Song{
			ID:         int64(300 + i),
			Name:       fmt.Sprintf("电子吵闹_%02d", i),
			Artist:     art,
			Language:   "zh",
			NPlaylists: 30,
			TopTags:    []string{"电音"},
		})
		audioVecs = append(audioVecs, makeBasisVec(dim, 8, 9, 0.2+float32(i)*0.02))
		cfVecs = append(cfVecs, makeBasisVec(dim, 8, 9, 0.2))
	}

	// 6 English mainstream hits on axis 4,5 (for balanced cold start)
	for i := 0; i < 6; i++ {
		songs = append(songs, catalog.Song{
			ID:         int64(400 + i),
			Name:       fmt.Sprintf("GlobalHit_%02d", i),
			Artist:     fmt.Sprintf("PopStar_%02d", i),
			Language:   "en",
			NPlaylists: 80 - i*5,
			TopTags:    []string{"欧美", "流行"},
		})
		audioVecs = append(audioVecs, makeBasisVec(dim, 4, 5, 0.3))
		cfVecs = append(cfVecs, makeBasisVec(dim, 4, 5, 0.3))
	}

	catPath = filepath.Join(dir, "catalog_v2.json.gz")
	cf, err := os.Create(catPath)
	if err != nil {
		t.Fatal(err)
	}
	gz := gzip.NewWriter(cf)
	if err := json.NewEncoder(gz).Encode(songs); err != nil {
		t.Fatal(err)
	}
	_ = gz.Close()
	_ = cf.Close()

	writeInt8 := func(fname string, vecs [][]float32) string {
		p := filepath.Join(dir, fname)
		f, err := os.Create(p)
		if err != nil {
			t.Fatal(err)
		}
		var hdr [24]byte
		copy(hdr[:8], "MAUD01\x00\x00")
		binary.LittleEndian.PutUint32(hdr[8:12], 1)
		binary.LittleEndian.PutUint32(hdr[12:16], uint32(len(songs)))
		binary.LittleEndian.PutUint32(hdr[16:20], uint32(dim))
		binary.LittleEndian.PutUint32(hdr[20:24], catalog.DTypeInt8)
		_, _ = f.Write(hdr[:])

		scales := make([]byte, len(songs)*4)
		q := make([]byte, len(songs)*dim)
		for r, v := range vecs {
			var maxAbs float32
			for _, x := range v {
				if ax := float32(math.Abs(float64(x))); ax > maxAbs {
					maxAbs = ax
				}
			}
			sc := maxAbs / 127.0
			if maxAbs == 0 {
				sc = 0
			} else if sc < 1e-8 {
				sc = 1e-8
			}
			binary.LittleEndian.PutUint32(scales[r*4:], math.Float32bits(sc))
			for j := 0; j < dim; j++ {
				if sc == 0 {
					continue
				}
				val := math.Round(float64(v[j] / sc))
				if val > 127 {
					val = 127
				} else if val < -127 {
					val = -127
				}
				q[r*dim+j] = byte(int8(val))
			}
		}
		_, _ = f.Write(scales)
		_, _ = f.Write(q)
		_ = f.Close()
		return p
	}

	audioIdxPath = writeInt8("audio_int8.bin", audioVecs)
	cfIdxPath = writeInt8("cf_int8.bin", cfVecs)

	hist, err = history.NewFileStore(filepath.Join(dir, "history.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	fb, err = feedback.NewFileStore(filepath.Join(dir, "feedback.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	return catPath, audioIdxPath, cfIdxPath, hist, fb
}

func buildTestEngine(t *testing.T, catPath, audioIdxPath, cfIdxPath string, hist history.Store, fb feedback.Store) *workflow.Engine {
	t.Helper()
	reg := workflow.NewRegistry()
	reg.Register("profile_builder", func(cfg workflow.NodeConfig) (workflow.Node, error) {
		return NewProfileBuilderNode(cfg, hist, fb)
	})
	reg.Register("recall_vector", NewVectorRecallNode)
	reg.Register("recall_graph", NewGraphRecallNode)
	reg.Register("rank_multifeature", NewMultiFeatureRankNode)
	reg.Register("rerank_mmr", NewMMRRerankNode)

	makePipe := func(mode string, exploreRatio float64) workflow.PipelineConfig {
		return workflow.PipelineConfig{
			Description: mode,
			TimeoutMs:   5000,
			Nodes: []workflow.NodeConfig{
				{
					Name: "profile",
					Type: "profile_builder",
					Config: map[string]interface{}{
						"catalog_path":     catPath,
						"audio_index_path": audioIdxPath,
						"cf_index_path":    cfIdxPath,
						"lookback_days":    float64(14),
						"default_mode":     mode,
					},
				},
				{
					Name: "recall_group",
					Type: "parallel",
					Nodes: []workflow.NodeConfig{
						{
							Name: "audio_bal", Type: "recall_vector",
							Config: map[string]interface{}{
								"space": "audio", "index_path": audioIdxPath, "catalog_path": catPath,
								"count": float64(25), "min_playlists": float64(3), "popularity_alpha": -0.05,
								"jitter_sigma": 0.025, "max_per_artist": float64(3), "score_scale": 50.0,
							},
						},
						{
							Name: "cf_main", Type: "recall_vector",
							Config: map[string]interface{}{
								"space": "cf", "index_path": cfIdxPath, "catalog_path": catPath,
								"count": float64(25), "min_playlists": float64(3), "popularity_alpha": -0.02,
								"jitter_sigma": 0.02, "max_per_artist": float64(3), "score_scale": 45.0,
							},
						},
						{
							Name: "audio_disc", Type: "recall_vector",
							Config: map[string]interface{}{
								"space": "audio", "index_path": audioIdxPath, "catalog_path": catPath,
								"count": float64(20), "min_playlists": float64(2), "max_playlists": float64(15),
								"min_similarity": 0.70, "jitter_sigma": 0.03, "is_discovery": true, "score_scale": 24.0,
							},
						},
						{
							Name: "graph", Type: "recall_graph",
							Config: map[string]interface{}{
								"catalog_path": catPath, "count": float64(20), "min_playlists": float64(3), "score_scale": 30.0,
							},
						},
					},
				},
				{
					Name: "rank", Type: "rank_multifeature",
					Config: map[string]interface{}{
						"w_audio": 0.36, "w_cf": 0.28, "w_consensus": 0.14, "w_popularity": 0.12,
						"w_lang": 0.06, "w_tag": 0.06, "w_dislike": 0.35, "w_jitter": 0.03,
					},
				},
				{
					Name: "rerank", Type: "rerank_mmr",
					Config: map[string]interface{}{
						"limit": float64(6), "lambda": 0.78, "mmr_window": float64(6),
						"max_per_artist": float64(2), "artist_window": float64(3),
						"explore_ratio": exploreRatio, "explore_min_sim": 0.70, "explore_max_pl": float64(15),
					},
				},
			},
		}
	}

	cfg := workflow.GlobalConfig{
		Pipelines: map[string]workflow.PipelineConfig{
			"music":       makePipe("refresh", 0.20),
			"music_daily": makePipe("daily", 0.20),
		},
	}
	cfgPath := filepath.Join(filepath.Dir(catPath), "pipes.json")
	b, _ := json.Marshal(cfg)
	if err := os.WriteFile(cfgPath, b, 0644); err != nil {
		t.Fatal(err)
	}
	eng, err := workflow.NewEngine(cfgPath, reg)
	if err != nil {
		t.Fatal(err)
	}
	return eng
}

func TestFourStageRefreshNeverRepeatsAndExplainable(t *testing.T) {
	catPath, audioIdxPath, cfIdxPath, hist, fb := buildV2SyntheticEnv(t)
	eng := buildTestEngine(t, catPath, audioIdxPath, cfIdxPath, hist, fb)

	favs := []string{"华语热歌_00 - 歌手_00", "华语热歌_01 - 歌手_01"}
	seenAll := make(map[string]int)

	for round := 0; round < 5; round++ {
		ctx := workflow.NewContext(context.Background(), "u1", &model.User{ID: "u1", Favorites: favs})
		if err := eng.Run(ctx, "music"); err != nil {
			t.Fatalf("round %d run failed: %v", round, err)
		}
		cands := ctx.GetCandidates()
		if len(cands) != 6 {
			t.Fatalf("round %d expected 6 items, got %d", round, len(cands))
		}
		names := make([]string, 0, len(cands))
		for _, c := range cands {
			if c.Name == "华语热歌_00" || c.Name == "华语热歌_01" {
				t.Fatalf("seed leaked: %s", c.Name)
			}
			if prev, dup := seenAll[c.Name]; dup {
				t.Fatalf("song %s repeated in round %d (first seen in round %d)", c.Name, round, prev)
			}
			seenAll[c.Name] = round
			names = append(names, c.Name)
			if metaString(c.MetaData, "reason") == "" {
				t.Fatalf("expected explanation reason on %s", c.Name)
			}
			if _, ok := c.MetaData["score_breakdown"]; !ok {
				t.Fatalf("expected score_breakdown on %s", c.Name)
			}
		}
		if err := hist.SaveHistoryWithDate("u1", "music", names, "2026-12-17"); err != nil {
			t.Fatal(err)
		}
	}
}

func TestDailyModeSameDayIdempotentAndNextDayFresh(t *testing.T) {
	catPath, audioIdxPath, cfIdxPath, hist, fb := buildV2SyntheticEnv(t)
	eng := buildTestEngine(t, catPath, audioIdxPath, cfIdxPath, hist, fb)
	favs := []string{"华语热歌_00 - 歌手_00", "华语热歌_01 - 歌手_01"}

	runDay := func(dateStr string) []string {
		ctx := workflow.NewContext(context.Background(), "u1", &model.User{ID: "u1", Favorites: favs})
		ctx.Options = model.RecommendOptions{DateOverride: dateStr}
		if err := eng.Run(ctx, "music_daily"); err != nil {
			t.Fatal(err)
		}
		cands := ctx.GetCandidates()
		names := make([]string, len(cands))
		for i, c := range cands {
			names[i] = c.Name
		}
		if err := hist.SaveHistoryWithDate("u1", "music_daily", names, dateStr); err != nil {
			t.Fatal(err)
		}
		return names
	}

	day1a := runDay("2026-12-17")
	day1b := runDay("2026-12-17")
	for i := range day1a {
		if day1a[i] != day1b[i] {
			t.Fatalf("same-day daily recommendation differed at pos %d: %v vs %v", i, day1a, day1b)
		}
	}

	day2 := runDay("2026-12-18")
	day1Set := make(map[string]struct{}, len(day1a))
	for _, n := range day1a {
		day1Set[n] = struct{}{}
	}
	for _, n := range day2 {
		if _, dup := day1Set[n]; dup {
			t.Fatalf("next-day daily recommendation repeated song %s from day1", n)
		}
	}
}

func TestFeedbackBlockingAndExplorationAndColdStart(t *testing.T) {
	catPath, audioIdxPath, cfIdxPath, hist, fb := buildV2SyntheticEnv(t)
	eng := buildTestEngine(t, catPath, audioIdxPath, cfIdxPath, hist, fb)

	_ = fb.Record(feedback.Event{UserID: "u_fb", SongName: "电子吵闹_00", Artist: "反感风格歌手_0", Action: feedback.ActionDislike})
	_ = fb.Record(feedback.Event{UserID: "u_fb", Artist: "屏蔽歌手X", Action: feedback.ActionDislikeArtist})

	ctx := workflow.NewContext(context.Background(), "u_fb", &model.User{
		ID:        "u_fb",
		Favorites: []string{"华语热歌_00 - 歌手_00"},
	})
	if err := eng.Run(ctx, "music"); err != nil {
		t.Fatal(err)
	}
	cands := ctx.GetCandidates()
	hasExplore := false
	for idx, c := range cands {
		if c.Name == "电子吵闹_00" {
			t.Fatalf("disliked song appeared")
		}
		if metaString(c.MetaData, "artist") == "屏蔽歌手X" {
			t.Fatalf("blocked artist appeared: %s", c.Name)
		}
		if metaString(c.MetaData, "slot_type") == "exploration" {
			if idx < 3 {
				t.Fatalf("exploration slot placed too early at rank %d", idx+1)
			}
			hasExplore = true
		}
	}
	if !hasExplore {
		t.Fatalf("expected at least 1 exploration slot in results")
	}

	// Empty favorites cold-start should mix languages safely (not zero results)
	coldCtx := workflow.NewContext(context.Background(), "u_cold", &model.User{ID: "u_cold"})
	if err := eng.Run(coldCtx, "music"); err != nil {
		t.Fatal(err)
	}
	coldCands := coldCtx.GetCandidates()
	if len(coldCands) != 6 {
		t.Fatalf("expected 6 cold start items, got %d", len(coldCands))
	}
	seenZh, seenEn := false, false
	for _, c := range coldCands {
		switch metaString(c.MetaData, "language") {
		case "zh":
			seenZh = true
		case "en":
			seenEn = true
		}
	}
	if !seenZh || !seenEn {
		t.Fatalf("expected balanced multi-language cold start, got zh=%v en=%v", seenZh, seenEn)
	}
}

func TestDailyStrictDeterminismNoRowIdxAndGraphRoundRobin(t *testing.T) {
	catPath, audioIdxPath, cfIdxPath, hist, fb := buildV2SyntheticEnv(t)
	eng := buildTestEngine(t, catPath, audioIdxPath, cfIdxPath, hist, fb)
	favs := []string{"华语热歌_00 - 歌手_00", "华语热歌_01 - 歌手_01"}

	// 1. Run music_daily 5 times on same date WITHOUT saving between calls: must be 100% identical in items, order, scores, sources, and reasons
	var baseline []*model.Item
	for round := 0; round < 5; round++ {
		ctx := workflow.NewContext(context.Background(), "u_det", &model.User{ID: "u_det", Favorites: favs})
		ctx.Options = model.RecommendOptions{DateOverride: "2026-12-17"}
		if err := eng.Run(ctx, "music_daily"); err != nil {
			t.Fatal(err)
		}
		got := ctx.GetCandidates()
		for _, it := range got {
			if _, hasRowIdx := it.MetaData["row_idx"]; hasRowIdx {
				t.Fatalf("final item %s exposed internal row_idx", it.Name)
			}
		}
		if round == 0 {
			baseline = got
		} else {
			if len(got) != len(baseline) {
				t.Fatalf("round %d len mismatch: %d vs %d", round, len(got), len(baseline))
			}
			for i := range baseline {
				if got[i].Name != baseline[i].Name || got[i].Score != baseline[i].Score || got[i].Source != baseline[i].Source ||
					metaString(got[i].MetaData, "reason") != metaString(baseline[i].MetaData, "reason") {
					t.Fatalf("daily round %d drifted at %d: %+v vs %+v", round, i, got[i], baseline[i])
				}
			}
		}
	}

	// 2. GraphRecallNode multi-pass round-robin: single artist with multiple songs yields up to max_per_artist
	// Note i%15 means Artist "歌手_00" has row 0 and row 15; add a second test with "宝藏单曲" or dedicated tiny catalog for 3+ tracks per artist.
	cat3Path := filepath.Join(t.TempDir(), "graph_rr.json.gz")
	rrSongs := []catalog.Song{
		{ID: 1, Name: "Seed", Artist: "SingleArtist", Language: "zh", NPlaylists: 50, TopTags: []string{"华语"}},
		{ID: 2, Name: "WorkA", Artist: "SingleArtist", Language: "zh", NPlaylists: 45, TopTags: []string{"华语"}},
		{ID: 3, Name: "WorkB", Artist: "SingleArtist", Language: "zh", NPlaylists: 40, TopTags: []string{"华语"}},
		{ID: 4, Name: "WorkC", Artist: "SingleArtist", Language: "zh", NPlaylists: 35, TopTags: []string{"华语"}},
		{ID: 5, Name: "WorkD", Artist: "SingleArtist", Language: "zh", NPlaylists: 30, TopTags: []string{"华语"}},
	}
	cf, err := os.Create(cat3Path)
	if err != nil {
		t.Fatal(err)
	}
	gz := gzip.NewWriter(cf)
	_ = json.NewEncoder(gz).Encode(rrSongs)
	_ = gz.Close()
	_ = cf.Close()

	pbNode, err := NewProfileBuilderNode(workflow.NodeConfig{
		Name:   "p",
		Config: map[string]interface{}{"catalog_path": cat3Path},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	grNode, err := NewGraphRecallNode(workflow.NodeConfig{
		Name: "g",
		Config: map[string]interface{}{
			"catalog_path":   cat3Path,
			"count":          float64(20),
			"artist_quota":   float64(10),
			"tag_quota":      float64(0),
			"max_per_artist": float64(3),
			"min_playlists":  float64(1),
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	ctxG := workflow.NewContext(context.Background(), "u_gr", &model.User{ID: "u_gr", Favorites: []string{"Seed - SingleArtist"}})
	if err := pbNode.Execute(ctxG); err != nil {
		t.Fatal(err)
	}
	if err := grNode.Execute(ctxG); err != nil {
		t.Fatal(err)
	}
	if gotG := ctxG.GetCandidates(); len(gotG) != 3 {
		t.Fatalf("expected 3 round-robin graph picks for SingleArtist (max_per_artist=3), got %d", len(gotG))
	} else {
		for _, it := range gotG {
			if sig := metaString(it.MetaData, "graph_signal"); sig != "artist:singleartist" {
				t.Fatalf("expected artist:singleartist graph signal, got %q", sig)
			}
		}
	}
}

func TestExploreRatioHalfSkipNoRepulsionAndColdStartBreakdown(t *testing.T) {
	catPath, audioIdxPath, cfIdxPath, hist, fb := buildV2SyntheticEnv(t)
	eng := buildTestEngine(t, catPath, audioIdxPath, cfIdxPath, hist, fb)

	// 1. Test explore_ratio = 0.50 places 50% exploration slots (6 items -> 3 exploration slots in positions >= 3)
	ratioHalf := 0.50
	ctxExp := workflow.NewContext(context.Background(), "u_exp50", &model.User{
		ID:        "u_exp50",
		Favorites: []string{"华语热歌_00 - 歌手_00"},
	})
	ctxExp.Options = model.RecommendOptions{ExploreRatio: &ratioHalf, Count: 6}
	if err := eng.Run(ctxExp, "music"); err != nil {
		t.Fatal(err)
	}
	expCnt := 0
	for i, c := range ctxExp.GetCandidates() {
		if metaString(c.MetaData, "slot_type") == "exploration" {
			if i < 3 {
				t.Fatalf("top 3 slot %d must not be exploration", i)
			}
			expCnt++
		}
	}
	if expCnt != 3 {
		t.Fatalf("expected 3 exploration slots (50%% of 6), got %d", expCnt)
	}

	// 2. Skip must exclude skipped song WITHOUT applying dislike repulsion (dislike_penalty == 0 on similar songs)
	_ = fb.Record(feedback.Event{UserID: "u_skip", SongName: "电子吵闹_00", Artist: "反感风格歌手_0", Action: feedback.ActionSkip})
	ctxSkip := workflow.NewContext(context.Background(), "u_skip", &model.User{
		ID:        "u_skip",
		Favorites: []string{"华语热歌_00 - 歌手_00"},
	})
	if err := eng.Run(ctxSkip, "music"); err != nil {
		t.Fatal(err)
	}
	for _, c := range ctxSkip.GetCandidates() {
		if c.Name == "电子吵闹_00" {
			t.Fatalf("skipped song leaked into recommendations")
		}
		if bd, ok := c.MetaData["score_breakdown"].(map[string]float64); ok {
			if bd["dislike_penalty"] != 0 {
				t.Fatalf("skip triggered dislike repulsion: %+v", bd)
			}
		}
	}

	// 3. Cold-start score_breakdown must sum accurately to item.Score
	ctxCold := workflow.NewContext(context.Background(), "u_cold_bd", &model.User{ID: "u_cold_bd"})
	if err := eng.Run(ctxCold, "music"); err != nil {
		t.Fatal(err)
	}
	for _, c := range ctxCold.GetCandidates() {
		bd, ok := c.MetaData["score_breakdown"].(map[string]float64)
		if !ok {
			t.Fatalf("missing score_breakdown on %s", c.Name)
		}
		sum := bd["audio"] + bd["cf"] + bd["consensus"] + bd["popularity"] + bd["lang"] + bd["tag"] + bd["dislike_penalty"] + bd["freshness"]
		if math.Abs(sum-c.Score) > 0.05 {
			t.Fatalf("cold-start breakdown sum %.3f != Score %.3f (%+v)", sum, c.Score, bd)
		}
	}
}
