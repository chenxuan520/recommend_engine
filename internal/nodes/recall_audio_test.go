package nodes

import (
	"compress/gzip"
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"recommend_engine/internal/model"
	"recommend_engine/internal/workflow"
)

func float32ToFloat16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x7FFFFF
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant = (mant | 0x800000) >> uint(1-exp)
		return sign | uint16((mant+0x1000)>>13)
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}

func writeTestArtifacts(t *testing.T, dir string, dtype uint32, dim int, songs []CatalogSong, vecs [][]float32) (string, string) {
	t.Helper()
	catPath := filepath.Join(dir, "catalog.json.gz")
	cf, err := os.Create(catPath)
	if err != nil {
		t.Fatal(err)
	}
	gz := gzip.NewWriter(cf)
	if err := json.NewEncoder(gz).Encode(songs); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	if err := cf.Close(); err != nil {
		t.Fatal(err)
	}

	idxName := "index_fp16.bin"
	if dtype == 2 {
		idxName = "index_int8.bin"
	}
	idxPath := filepath.Join(dir, idxName)
	f, err := os.Create(idxPath)
	if err != nil {
		t.Fatal(err)
	}
	var hdr [24]byte
	copy(hdr[:8], maudMagic)
	binary.LittleEndian.PutUint32(hdr[8:12], 1)
	binary.LittleEndian.PutUint32(hdr[12:16], uint32(len(songs)))
	binary.LittleEndian.PutUint32(hdr[16:20], uint32(dim))
	binary.LittleEndian.PutUint32(hdr[20:24], dtype)
	if _, err := f.Write(hdr[:]); err != nil {
		t.Fatal(err)
	}

	if dtype == 1 {
		buf := make([]byte, len(songs)*dim*2)
		for r, v := range vecs {
			for j := 0; j < dim; j++ {
				h := float32ToFloat16Bits(v[j])
				binary.LittleEndian.PutUint16(buf[(r*dim+j)*2:], h)
			}
		}
		if _, err := f.Write(buf); err != nil {
			t.Fatal(err)
		}
	} else {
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
			if sc < 1e-8 {
				sc = 1e-8
			}
			binary.LittleEndian.PutUint32(scales[r*4:], math.Float32bits(sc))
			for j := 0; j < dim; j++ {
				val := math.Round(float64(v[j] / sc))
				if val > 127 {
					val = 127
				} else if val < -127 {
					val = -127
				}
				q[r*dim+j] = byte(int8(val))
			}
		}
		if _, err := f.Write(scales); err != nil {
			t.Fatal(err)
		}
		if _, err := f.Write(q); err != nil {
			t.Fatal(err)
		}
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return idxPath, catPath
}

func makeBasisVec(dim, axis int, second int, w2 float32) []float32 {
	v := make([]float32, dim)
	v[axis] = 1.0
	if second >= 0 && second != axis {
		v[second] = w2
	}
	normalizeInPlace(v)
	return v
}

func TestAudioRecallFP16AndInt8AndMultiInterest(t *testing.T) {
	dir := t.TempDir()
	dim := 16
	songs := []CatalogSong{
		{ID: 1, Name: "写给黄淮 (Demo)", Artist: "邵帅", Language: "zh", NPlaylists: 50, TopTags: []string{"民谣", "治愈"}},
		{ID: 2, Name: "写给黄淮", Artist: "翻唱路人", Language: "zh", NPlaylists: 2, TopTags: []string{"民谣"}},
		{ID: 3, Name: "可能否 (新版)", Artist: "木小雅", Language: "zh", NPlaylists: 40, TopTags: []string{"民谣"}},
		{ID: 4, Name: "理想三旬", Artist: "陈鸿宇", Language: "zh", NPlaylists: 45, TopTags: []string{"民谣", "怀旧"}},
		{ID: 5, Name: "南山南", Artist: "马頔", Language: "zh", NPlaylists: 60, TopTags: []string{"民谣"}},
		{ID: 6, Name: "同歌手重复1", Artist: "陈鸿宇", Language: "zh", NPlaylists: 15},
		{ID: 7, Name: "同歌手重复2", Artist: "陈鸿宇", Language: "zh", NPlaylists: 12},
		{ID: 8, Name: "The Emperor", Artist: "HOYO-MiX", Language: "instrumental", NPlaylists: 30, TopTags: []string{"ACG", "轻音乐"}},
		{ID: 9, Name: "Dreamweaver", Artist: "HOYO-MiX", Language: "instrumental", NPlaylists: 25, TopTags: []string{"ACG"}},
		{ID: 10, Name: "冷门宝藏民谣", Artist: "独立音乐人", Language: "zh", NPlaylists: 1, TopTags: []string{"民谣"}},
	}
	vecs := [][]float32{
		makeBasisVec(dim, 0, 1, 0.2),   // 0: 邵帅 写给黄淮 (folk cluster)
		makeBasisVec(dim, 15, -1, 0.0), // 1: fake cover (different sound & lower pl)
		makeBasisVec(dim, 0, 1, 0.3),   // 2: 可能否 (folk)
		makeBasisVec(dim, 0, 1, 0.22),  // 3: 理想三旬 (folk)
		makeBasisVec(dim, 0, 2, 0.25),  // 4: 南山南 (folk)
		makeBasisVec(dim, 0, 1, 0.21),  // 5: 陈鸿宇 duplicate artist test
		makeBasisVec(dim, 0, 1, 0.20),  // 6: 陈鸿宇 duplicate artist test
		makeBasisVec(dim, 5, 6, 0.3),   // 7: HOYO-MiX OST cluster
		makeBasisVec(dim, 5, 6, 0.28),  // 8: Dreamweaver OST cluster
		makeBasisVec(dim, 0, 1, 0.21),  // 9: niche folk (pl=1)
	}

	for _, dtype := range []uint32{1, 2} {
		idxPath, catPath := writeTestArtifacts(t, dir, dtype, dim, songs, vecs)
		node, err := NewAudioRecallNode(workflow.NodeConfig{
			Name: "audio_test",
			Type: "recall_audio",
			Config: map[string]interface{}{
				"index_path":      idxPath,
				"catalog_path":    catPath,
				"count":           float64(6),
				"max_per_artist":  float64(1),
				"discovery_alpha": float64(0.0),
				"score_scale":     float64(40.0),
				"lang_boost":      float64(0.05),
			},
		})
		if err != nil {
			t.Fatalf("dtype=%d load failed: %v", dtype, err)
		}

		// Mixed favorites: "《写给黄淮》" (tests stripping brackets + parenthetical base match picking ShaoShuai pl=50)
		// and "The Emperor - HOYO-MiX" (tests mixed multi-interest preservation!)
		ctx := workflow.NewContext(context.Background(), "u1", &model.User{
			ID:        "u1",
			Favorites: []string{"《写给黄淮》", "The Emperor - HOYO-MiX"},
		})
		if err := node.Execute(ctx); err != nil {
			t.Fatalf("dtype=%d execute failed: %v", dtype, err)
		}
		cands := ctx.GetCandidates()
		if len(cands) == 0 {
			t.Fatalf("dtype=%d expected non-empty recommendations", dtype)
		}

		// Should exclude seed titles (including alt "写给黄淮" cover)
		// Should include Dreamweaver (from OST cluster) AND folk tracks (max 1 per artist ChenHongyu!)
		chenCount := 0
		foundOST := false
		foundFolk := false
		for _, c := range cands {
			if c.Name == "写给黄淮 (Demo)" || c.Name == "写给黄淮" {
				t.Fatalf("dtype=%d seed title or duplicate cover leaked into results: %s", dtype, c.Name)
			}
			if c.Name == "Dreamweaver" {
				foundOST = true
			}
			if c.Name == "可能否 (新版)" || c.Name == "理想三旬" || c.Name == "冷门宝藏民谣" {
				foundFolk = true
			}
			if art, _ := c.MetaData["artist"].(string); art == "陈鸿宇" {
				chenCount++
			}
		}
		if !foundOST || !foundFolk {
			t.Fatalf("dtype=%d multi-interest failed (foundOST=%v, foundFolk=%v)", dtype, foundOST, foundFolk)
		}
		if chenCount > 1 {
			t.Fatalf("dtype=%d artist diversity cap violated: 陈鸿宇 appeared %d times", dtype, chenCount)
		}

		// Cold-start empty favorites fallback
		coldCtx := workflow.NewContext(context.Background(), "u2", &model.User{ID: "u2", Favorites: nil})
		if err := node.Execute(coldCtx); err != nil {
			t.Fatalf("dtype=%d cold execute failed: %v", dtype, err)
		}
		if len(coldCtx.GetCandidates()) == 0 {
			t.Fatalf("dtype=%d cold-start fallback returned empty", dtype)
		}
	}
}

func TestSphericalKMeansClusterSeparation(t *testing.T) {
	dim := 8
	seeds := [][]float32{
		makeBasisVec(dim, 0, -1, 0),
		makeBasisVec(dim, 0, 1, 0.05),
		makeBasisVec(dim, 0, 2, 0.05),
		makeBasisVec(dim, 4, -1, 0),
		makeBasisVec(dim, 4, 5, 0.05),
		makeBasisVec(dim, 4, 6, 0.05),
	}
	centers, counts := sphericalKMeans(seeds, dim, 2, 10)
	if len(centers) != 2 || len(counts) != 2 {
		t.Fatalf("expected 2 centers/counts, got %d / %d", len(centers), len(counts))
	}
	if counts[0] != 3 || counts[1] != 3 {
		t.Fatalf("expected balanced cluster counts [3, 3], got %v", counts)
	}
	d := dotProduct(centers[0], centers[1])
	if d > 0.2 {
		t.Fatalf("expected two distinct orthogonal clusters, got dot=%v", d)
	}
}

func TestMessyTitleResolutionFanficAndProportionalClusters(t *testing.T) {
	dir := t.TempDir()
	dim := 8
	songs := []CatalogSong{
		// Large cluster (6 seeds on axis 0)
		{ID: 1, Name: "鼓楼", Artist: "赵雷", Language: "zh", NPlaylists: 40},
		{ID: 2, Name: "老男孩", Artist: "筷子兄弟", Language: "zh", NPlaylists: 35},
		{ID: 3, Name: "民谣seed3", Artist: "A3", Language: "zh", NPlaylists: 20},
		{ID: 4, Name: "民谣seed4", Artist: "A4", Language: "zh", NPlaylists: 20},
		{ID: 5, Name: "民谣seed5", Artist: "A5", Language: "zh", NPlaylists: 20},
		{ID: 6, Name: "民谣seed6", Artist: "A6", Language: "zh", NPlaylists: 20},
		// Candidate from large cluster (pl >= 3)
		{ID: 7, Name: "正规民谣候选1", Artist: "C1", Language: "zh", NPlaylists: 15},
		{ID: 8, Name: "正规民谣候选2", Artist: "C2", Language: "zh", NPlaylists: 12},
		{ID: 9, Name: "正规民谣候选3", Artist: "C3", Language: "zh", NPlaylists: 10},
		// Small cluster (2 seeds on axis 4) + tight pl=1 fanfic candidate
		{ID: 10, Name: "古风seed1", Artist: "G1", Language: "zh", NPlaylists: 10},
		{ID: 11, Name: "古风seed2", Artist: "G2", Language: "zh", NPlaylists: 10},
		{ID: 12, Name: "某角色同人曲||念白", Artist: "Fan1", Language: "zh", NPlaylists: 1},
		{ID: 13, Name: "低口碑冷门歌", Artist: "Ind", Language: "zh", NPlaylists: 1},
		{ID: 14, Name: "正规古风候选", Artist: "G3", Language: "zh", NPlaylists: 8},
	}
	vecs := [][]float32{
		makeBasisVec(dim, 0, 1, 0.1), // 1
		makeBasisVec(dim, 0, 1, 0.1), // 2
		makeBasisVec(dim, 0, 1, 0.1), // 3
		makeBasisVec(dim, 0, 1, 0.1), // 4
		makeBasisVec(dim, 0, 1, 0.1), // 5
		makeBasisVec(dim, 0, 1, 0.1), // 6
		makeBasisVec(dim, 0, 1, 0.1), // 7
		makeBasisVec(dim, 0, 1, 0.1), // 8
		makeBasisVec(dim, 0, 1, 0.1), // 9
		makeBasisVec(dim, 4, 5, 0.1), // 10
		makeBasisVec(dim, 4, 5, 0.1), // 11
		makeBasisVec(dim, 4, 5, 0.1), // 12 (fanfic)
		makeBasisVec(dim, 4, 5, 0.1), // 13 (pl=1)
		makeBasisVec(dim, 4, 5, 0.1), // 14 (clean pl=8)
	}

	idxPath, catPath := writeTestArtifacts(t, dir, 1, dim, songs, vecs)
	idx, err := LoadAudioIndex(idxPath, catPath)
	if err != nil {
		t.Fatal(err)
	}

	favs := []string{
		"赵雷《鼓楼 (网友改编)》",
		"老男孩 筷子兄弟",
		"民谣seed3", "民谣seed4", "民谣seed5", "民谣seed6",
		"古风seed1", "古风seed2",
	}
	cands, matched := idx.RecommendWithOpts(favs, AudioRecommendOpts{
		Count:          4,
		DiscoveryAlpha: -0.035,
		MaxPerArtist:   1,
		LangBoost:      0.05,
		MinPlaylists:   3,
		FilterFanfic:   true,
	})
	if matched != 8 {
		t.Fatalf("expected all 8 messy+clean favorites to match, got %d", matched)
	}
	if len(cands) != 4 {
		t.Fatalf("expected 4 candidates, got %d", len(cands))
	}
	folkCnt := 0
	for _, c := range cands {
		name := idx.Songs[c.idx].Name
		if name == "某角色同人曲||念白" || name == "低口碑冷门歌" {
			t.Fatalf("filtered item leaked: %s", name)
		}
		if name == "鼓楼" || name == "老男孩" {
			t.Fatalf("seed leaked: %s", name)
		}
		if len(name) >= 12 && name[:6] == "正规" && idx.Songs[c.idx].Artist[0] == 'C' {
			folkCnt++
		}
	}
	if folkCnt < 2 {
		t.Fatalf("expected dominant large cluster to get >= 2/4 slots via proportional RR, got %d", folkCnt)
	}
}

func BenchmarkAudioRecall120k(b *testing.B) {
	nSongs := 120000
	dim := 256
	vecs := make([]float32, nSongs*dim)
	songs := make([]CatalogSong, nSongs)
	byNorm := make(map[string][]int, nSongs)
	byBase := make(map[string][]int, nSongs)
	byNA := make(map[string]int, nSongs)
	for i := 0; i < nSongs; i++ {
		base := i * dim
		vecs[base+(i%dim)] = 1.0
		vecs[base+((i+7)%dim)] = 0.35
		normalizeInPlace(vecs[base : base+dim])
		name := "song_" + string(rune('a'+(i%26))) + "_" + string(rune('0'+(i%10)))
		if i < 5 {
			name = []string{"写给黄淮", "可能否", "童话镇", "晴天", "成都"}[i]
		}
		songs[i] = CatalogSong{
			ID:            int64(i + 1),
			Name:          name,
			Artist:        "Artist",
			Language:      "zh",
			NPlaylists:    10,
			normTitle:     name,
			baseTitle:     name,
			primaryArtist: "artist_" + string(rune('a'+(i%500))),
			logPop:        2.4,
		}
		byNorm[name] = append(byNorm[name], i)
		byBase[name] = append(byBase[name], i)
	}
	idx := &AudioIndex{
		NumSongs:         nSongs,
		Dim:              dim,
		DType:            1,
		Vecs:             vecs,
		Songs:            songs,
		byNormTitle:      byNorm,
		byBaseTitle:      byBase,
		byNormWithArtist: byNA,
	}
	favs := []string{"写给黄淮", "可能否", "童话镇", "晴天", "成都"}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		cands, matched := idx.Recommend(favs, 40, 0.0, 2, 0.05)
		if matched == 0 || len(cands) == 0 {
			b.Fatalf("unexpected empty recommend: matched=%d cands=%d", matched, len(cands))
		}
	}
}

