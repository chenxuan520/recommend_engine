package server

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"recommend_engine/internal/catalog"
	"recommend_engine/internal/feedback"
	"recommend_engine/internal/history"
	"recommend_engine/internal/nodes"
	taskpkg "recommend_engine/internal/task"
	"recommend_engine/internal/user"
	"recommend_engine/internal/workflow"
)

func setupHTTPTestServer(t *testing.T) (*Server, string) {
	t.Helper()
	dir := t.TempDir()
	dim := 16

	songs := make([]catalog.Song, 0, 30)
	vecs := make([][]float32, 0, 30)
	for i := 0; i < 30; i++ {
		name := fmt.Sprintf("测试曲目_%02d", i)
		art := fmt.Sprintf("艺人_%02d", i%12)
		if i == 0 {
			name = "晴天"
			art = "周杰伦"
		} else if i == 25 {
			name = "屏蔽目标曲"
			art = "黑名单艺人"
		}
		songs = append(songs, catalog.Song{
			ID:         int64(1000 + i),
			Name:       name,
			Artist:     art,
			Language:   "zh",
			NPlaylists: 40 - i,
			TopTags:    []string{"华语", "流行"},
		})
		v := make([]float32, dim)
		v[0] = 1.0
		v[1] = 0.1 + float32(i)*0.02
		catalog.NormalizeInPlace(v)
		vecs = append(vecs, v)
	}

	catPath := filepath.Join(dir, "cat.json.gz")
	cf, _ := os.Create(catPath)
	gz := gzip.NewWriter(cf)
	_ = json.NewEncoder(gz).Encode(songs)
	_ = gz.Close()
	_ = cf.Close()

	idxPath := filepath.Join(dir, "idx.bin")
	f, _ := os.Create(idxPath)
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
		binary.LittleEndian.PutUint32(scales[r*4:], math.Float32bits(sc))
		for j := 0; j < dim; j++ {
			q[r*dim+j] = byte(int8(math.Round(float64(v[j] / sc))))
		}
	}
	_, _ = f.Write(scales)
	_, _ = f.Write(q)
	_ = f.Close()

	usersPath := filepath.Join(dir, "users.yaml")
	_ = os.WriteFile(usersPath, []byte("users:\n  - id: u1\n    token: test-token-1\n    name: Alice\n"), 0644)
	up, err := user.NewStaticProvider(usersPath)
	if err != nil {
		t.Fatal(err)
	}
	hs, err := history.NewFileStore(filepath.Join(dir, "history.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	fb, err := feedback.NewFileStore(filepath.Join(dir, "feedback.jsonl"))
	if err != nil {
		t.Fatal(err)
	}

	reg := workflow.NewRegistry()
	reg.Register("profile_builder", func(cfg workflow.NodeConfig) (workflow.Node, error) {
		return nodes.NewProfileBuilderNode(cfg, hs, fb)
	})
	reg.Register("recall_vector", nodes.NewVectorRecallNode)
	reg.Register("recall_graph", nodes.NewGraphRecallNode)
	reg.Register("rank_multifeature", nodes.NewMultiFeatureRankNode)
	reg.Register("rerank_mmr", nodes.NewMMRRerankNode)

	pipeCfg := workflow.GlobalConfig{
		Pipelines: map[string]workflow.PipelineConfig{
			"music": {
				Description: "refresh scene",
				TimeoutMs:   5000,
				Nodes: []workflow.NodeConfig{
					{Name: "p", Type: "profile_builder", Config: map[string]interface{}{"catalog_path": catPath, "audio_index_path": idxPath, "cf_index_path": idxPath, "lookback_days": float64(14), "default_mode": "refresh"}},
					{Name: "r", Type: "recall_vector", Config: map[string]interface{}{"space": "audio", "index_path": idxPath, "catalog_path": catPath, "count": float64(25), "min_playlists": float64(1)}},
					{Name: "k", Type: "rank_multifeature", Config: map[string]interface{}{}},
					{Name: "m", Type: "rerank_mmr", Config: map[string]interface{}{"limit": float64(5), "max_per_artist": float64(2)}},
				},
			},
			"music_daily": {
				Description: "daily scene",
				TimeoutMs:   5000,
				Nodes: []workflow.NodeConfig{
					{Name: "p", Type: "profile_builder", Config: map[string]interface{}{"catalog_path": catPath, "audio_index_path": idxPath, "cf_index_path": idxPath, "lookback_days": float64(14), "default_mode": "daily"}},
					{Name: "r", Type: "recall_vector", Config: map[string]interface{}{"space": "audio", "index_path": idxPath, "catalog_path": catPath, "count": float64(25), "min_playlists": float64(1)}},
					{Name: "k", Type: "rank_multifeature", Config: map[string]interface{}{}},
					{Name: "m", Type: "rerank_mmr", Config: map[string]interface{}{"limit": float64(5), "max_per_artist": float64(2)}},
				},
			},
		},
	}
	pipePath := filepath.Join(dir, "pipes.json")
	pb, _ := json.Marshal(pipeCfg)
	_ = os.WriteFile(pipePath, pb, 0644)
	eng, err := workflow.NewEngine(pipePath, reg)
	if err != nil {
		t.Fatal(err)
	}
	cat, err := catalog.LoadCatalogCached(catPath)
	if err != nil {
		t.Fatal(err)
	}

	return NewServer(up, eng, hs, fb, taskpkg.NewManager(), cat), "test-token-1"
}

func doJSONReq(t *testing.T, h http.Handler, method, path, token string, body interface{}) *httptest.ResponseRecorder {
	t.Helper()
	var buf bytes.Buffer
	if body != nil {
		_ = json.NewEncoder(&buf).Encode(body)
	}
	req := httptest.NewRequest(method, path, &buf)
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func TestV2ServerEndpointsAndFeedbackFlow(t *testing.T) {
	srv, tok := setupHTTPTestServer(t)
	h := srv.Handler()

	// Public healthz & playground
	if rec := doJSONReq(t, h, "GET", "/healthz", "", nil); rec.Code != http.StatusOK {
		t.Fatalf("/healthz status=%d", rec.Code)
	}
	if rec := doJSONReq(t, h, "GET", "/playground", "", nil); rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "Recommend Engine v2") {
		t.Fatalf("/playground unexpected status=%d", rec.Code)
	}

	// Auth required on /api/v1/*
	if rec := doJSONReq(t, h, "GET", "/api/v1/scenes", "", nil); rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without token, got %d", rec.Code)
	}

	// Search catalog
	recSearch := doJSONReq(t, h, "GET", "/api/v1/catalog/search?q=周杰伦&limit=5", tok, nil)
	if recSearch.Code != http.StatusOK || !strings.Contains(recSearch.Body.String(), "晴天") {
		t.Fatalf("unexpected catalog search: %d %s", recSearch.Code, recSearch.Body.String())
	}

	// Feedback blocking then verify excluded
	recFb := doJSONReq(t, h, "POST", "/api/v1/feedback", tok, map[string]string{
		"artist": "黑名单艺人", "action": "dislike_artist",
	})
	if recFb.Code != http.StatusOK {
		t.Fatalf("feedback failed: %d %s", recFb.Code, recFb.Body.String())
	}

	// 3 consecutive refresh calls must yield 0 overlap
	seen := make(map[string]bool)
	for r := 0; r < 3; r++ {
		rec := doJSONReq(t, h, "POST", "/api/v1/recommend/music?debug=true", tok, map[string]interface{}{
			"favorites": []string{"晴天 - 周杰伦"},
		})
		if rec.Code != http.StatusOK {
			t.Fatalf("recommend round %d failed: %d %s", r, rec.Code, rec.Body.String())
		}
		var out struct {
			Items []struct {
				Name     string                 `json:"name"`
				MetaData map[string]interface{} `json:"meta_data"`
			} `json:"items"`
			Debug map[string]interface{} `json:"debug"`
		}
		_ = json.Unmarshal(rec.Body.Bytes(), &out)
		if len(out.Items) != 5 {
			t.Fatalf("round %d expected 5 items, got %d", r, len(out.Items))
		}
		if out.Debug == nil {
			t.Fatalf("expected debug payload")
		}
		for _, it := range out.Items {
			if it.Name == "屏蔽目标曲" {
				t.Fatalf("blocked artist song leaked!")
			}
			if seen[it.Name] {
				t.Fatalf("duplicate across refreshes: %s", it.Name)
			}
			seen[it.Name] = true
		}
	}

	// Daily same-day determinism vs next-day rotation
	dailyReq := func(date string) []string {
		rec := doJSONReq(t, h, "POST", "/api/v1/recommend/music_daily", tok, map[string]interface{}{
			"favorites": []string{"晴天 - 周杰伦"},
			"date":      date,
		})
		if rec.Code != http.StatusOK {
			t.Fatalf("daily %s failed: %d", date, rec.Code)
		}
		var out struct {
			Items []struct {
				Name string `json:"name"`
			} `json:"items"`
		}
		_ = json.Unmarshal(rec.Body.Bytes(), &out)
		names := make([]string, len(out.Items))
		for i, it := range out.Items {
			names[i] = it.Name
		}
		return names
	}
	d1a := dailyReq("2026-12-17")
	d1b := dailyReq("2026-12-17")
	for i := range d1a {
		if d1a[i] != d1b[i] {
			t.Fatalf("same-day daily differed: %v vs %v", d1a, d1b)
		}
	}
	d2 := dailyReq("2026-12-18")
	d1Map := make(map[string]bool)
	for _, n := range d1a {
		d1Map[n] = true
	}
	for _, n := range d2 {
		if d1Map[n] {
			t.Fatalf("next-day daily repeated %s", n)
		}
	}

	// Clear history & feedback
	if rec := doJSONReq(t, h, "DELETE", "/api/v1/history?scene=music", tok, nil); rec.Code != http.StatusOK {
		t.Fatalf("clear history failed: %d", rec.Code)
	}
	if rec := doJSONReq(t, h, "GET", "/api/v1/profile?scene=music", tok, nil); rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), `"recent_history_len":0`) {
		t.Fatalf("expected cleared history len=0, got %s", rec.Body.String())
	}
	if rec := doJSONReq(t, h, "DELETE", "/api/v1/feedback", tok, nil); rec.Code != http.StatusOK {
		t.Fatalf("clear feedback failed: %d", rec.Code)
	}
}

func TestV2ServerValidationAndAsyncConcurrency(t *testing.T) {
	srv, tok := setupHTTPTestServer(t)
	h := srv.Handler()

	// Invalid date returns 400
	if rec := doJSONReq(t, h, "POST", "/api/v1/recommend/music_daily", tok, map[string]interface{}{
		"favorites": []string{"晴天 - 周杰伦"},
		"date":      "not-a-date",
	}); rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 on invalid date, got %d (%s)", rec.Code, rec.Body.String())
	}

	// Invalid feedback action returns 400
	if rec := doJSONReq(t, h, "POST", "/api/v1/feedback", tok, map[string]string{
		"song_name": "晴天", "action": "invalid_op",
	}); rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 on invalid action, got %d", rec.Code)
	}

	// dislike_artist with empty artist (even with song_name set) returns 400
	if rec := doJSONReq(t, h, "POST", "/api/v1/feedback", tok, map[string]string{
		"song_name": "晴天", "artist": "", "action": "dislike_artist",
	}); rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 on dislike_artist with empty artist, got %d", rec.Code)
	}

	// Overlong field (>256) returns 400
	if rec := doJSONReq(t, h, "POST", "/api/v1/feedback", tok, map[string]string{
		"song_name": strings.Repeat("歌", 300), "action": "like",
	}); rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 on oversized song_name, got %d", rec.Code)
	}

	// Async execution + tight polling under -race
	recAsync := doJSONReq(t, h, "POST", "/api/v1/recommend/music?async=true", tok, map[string]interface{}{
		"favorites": []string{"晴天 - 周杰伦"},
	})
	if recAsync.Code != http.StatusAccepted {
		t.Fatalf("expected 202 on async, got %d (%s)", recAsync.Code, recAsync.Body.String())
	}
	var asyncResp struct {
		TaskID string `json:"task_id"`
	}
	_ = json.Unmarshal(recAsync.Body.Bytes(), &asyncResp)
	if asyncResp.TaskID == "" {
		t.Fatalf("missing task_id")
	}

	for attempt := 0; attempt < 200; attempt++ {
		poll := doJSONReq(t, h, "GET", "/api/v1/recommend/result/"+asyncResp.TaskID, tok, nil)
		if poll.Code != http.StatusOK {
			t.Fatalf("poll status=%d", poll.Code)
		}
		var pr struct {
			Status string `json:"status"`
			Data   struct {
				Items []interface{} `json:"items"`
			} `json:"data"`
		}
		_ = json.Unmarshal(poll.Body.Bytes(), &pr)
		if pr.Status == "completed" {
			if len(pr.Data.Items) == 0 {
				t.Fatalf("completed async task has empty items")
			}
			return
		}
		if pr.Status == "failed" {
			t.Fatalf("async task failed: %s", poll.Body.String())
		}
	}
	t.Fatalf("async task did not complete within 200 polls")
}
