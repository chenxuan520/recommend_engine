package server

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"strconv"
	"strings"
	"time"

	"recommend_engine/internal/catalog"
	"recommend_engine/internal/feedback"
	"recommend_engine/internal/history"
	"recommend_engine/internal/model"
	"recommend_engine/internal/profile"
	taskpkg "recommend_engine/internal/task"
	"recommend_engine/internal/user"
	"recommend_engine/internal/web"
	"recommend_engine/internal/workflow"

	"github.com/gin-gonic/gin"
)

// Server 代表 HTTP API 服务器
type Server struct {
	router        *gin.Engine
	userProvider  user.Provider
	engine        *workflow.Engine
	historyStore  history.Store
	feedbackStore feedback.Store
	taskManager   *taskpkg.Manager
	catalog       *catalog.Catalog
}

// NewServer 创建新的 HTTP 服务器
func NewServer(
	up user.Provider,
	engine *workflow.Engine,
	hs history.Store,
	fb feedback.Store,
	tm *taskpkg.Manager,
	cat *catalog.Catalog,
) *Server {
	s := &Server{
		router:        gin.Default(),
		userProvider:  up,
		engine:        engine,
		historyStore:  hs,
		feedbackStore: fb,
		taskManager:   tm,
		catalog:       cat,
	}
	s.router.Use(s.corsMiddleware())
	s.setupRoutes()
	return s
}

// Handler returns the underlying HTTP handler (useful for httptest unit tests).
func (s *Server) Handler() http.Handler {
	return s.router
}

func (s *Server) corsMiddleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		c.Writer.Header().Set("Access-Control-Allow-Origin", "*")
		c.Writer.Header().Set("Access-Control-Allow-Credentials", "true")
		c.Writer.Header().Set("Access-Control-Allow-Headers", "Content-Type, Content-Length, Accept-Encoding, X-CSRF-Token, Authorization, accept, origin, Cache-Control, X-Requested-With")
		c.Writer.Header().Set("Access-Control-Allow-Methods", "POST, OPTIONS, GET, PUT, DELETE")

		if c.Request.Method == "OPTIONS" {
			c.AbortWithStatus(204)
			return
		}
		c.Next()
	}
}

// Run 启动服务器
func (s *Server) Run(addr string) error {
	return s.router.Run(addr)
}

func (s *Server) setupRoutes() {
	s.router.GET("/healthz", func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{
			"status": "ok",
			"scenes": s.engine.ListScenes(),
		})
	})
	s.router.GET("/", func(c *gin.Context) {
		c.Redirect(http.StatusFound, "/playground")
	})
	s.router.GET("/playground", func(c *gin.Context) {
		c.Data(http.StatusOK, "text/html; charset=utf-8", []byte(web.PlaygroundHTML))
	})

	v1 := s.router.Group("/api/v1")
	v1.Use(s.authMiddleware())

	v1.GET("/scenes", s.handleListScenes)
	v1.POST("/recommend/:scene", s.handleRecommend)
	v1.GET("/recommend/result/:task_id", s.handleGetResult)
	v1.POST("/feedback", s.handleFeedback)
	v1.DELETE("/feedback", s.handleClearFeedback)
	v1.GET("/profile", s.handleGetProfile)
	v1.DELETE("/history", s.handleClearHistory)
	v1.GET("/catalog/search", s.handleCatalogSearch)
}

func (s *Server) authMiddleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		authHeader := c.GetHeader("Authorization")
		if authHeader == "" {
			c.AbortWithStatusJSON(http.StatusUnauthorized, gin.H{"error": "missing authorization header"})
			return
		}

		parts := strings.SplitN(authHeader, " ", 2)
		if len(parts) != 2 || parts[0] != "Bearer" {
			c.AbortWithStatusJSON(http.StatusUnauthorized, gin.H{"error": "invalid authorization format"})
			return
		}

		u, err := s.userProvider.GetUserByToken(strings.TrimSpace(parts[1]))
		if err != nil {
			c.AbortWithStatusJSON(http.StatusUnauthorized, gin.H{"error": "invalid token"})
			return
		}

		c.Set("user", u)
		c.Next()
	}
}

func (s *Server) handleListScenes(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{
		"scenes": s.engine.ListScenes(),
	})
}

func (s *Server) handleGetResult(c *gin.Context) {
	taskID := c.Param("task_id")
	if taskID == "" {
		c.JSON(http.StatusBadRequest, gin.H{"error": "task_id parameter is required"})
		return
	}

	task, err := s.taskManager.GetTask(taskID)
	if err != nil {
		c.JSON(http.StatusNotFound, gin.H{"error": err.Error()})
		return
	}

	switch task.Status {
	case "completed":
		c.JSON(http.StatusOK, gin.H{
			"status": task.Status,
			"data":   task.Result,
		})
	case "failed":
		c.JSON(http.StatusOK, gin.H{
			"status": task.Status,
			"error":  task.Error,
		})
	default:
		c.JSON(http.StatusOK, gin.H{
			"status": task.Status,
		})
	}
}

// RecommendRequest carries user favorites plus optional v2 freshness, dislikes, and tuning overrides.
type RecommendRequest struct {
	Favorites       []string `json:"favorites"`
	RecentPlays     []string `json:"recent_plays,omitempty"`
	Dislikes        []string `json:"dislikes,omitempty"`
	DislikeArtists  []string `json:"dislike_artists,omitempty"`
	Mode            string   `json:"mode,omitempty"`
	Count           int      `json:"count,omitempty"`
	ExploreRatio    *float64 `json:"explore_ratio,omitempty"`
	PopularityBias  *float64 `json:"popularity_bias,omitempty"`
	LanguageFilter  []string `json:"language_filter,omitempty"`
	Seed            string   `json:"seed,omitempty"`
	DateOverride    string   `json:"date,omitempty"`
	SkipHistorySave bool     `json:"skip_history_save,omitempty"`
}

func (r RecommendRequest) toOptions() model.RecommendOptions {
	return model.RecommendOptions{
		Mode:            r.Mode,
		Count:           r.Count,
		ExploreRatio:    r.ExploreRatio,
		PopularityBias:  r.PopularityBias,
		RecentPlays:     r.RecentPlays,
		Dislikes:        r.Dislikes,
		DislikeArtists:  r.DislikeArtists,
		LanguageFilter:  r.LanguageFilter,
		Seed:            r.Seed,
		DateOverride:    r.DateOverride,
		SkipHistorySave: r.SkipHistorySave,
	}
}

func isValidDateString(dt string) bool {
	if len(dt) != 10 {
		return false
	}
	_, err := time.Parse("2006-01-02", dt)
	return err == nil
}

func resolveActiveDateKey(wfCtx *workflow.Context, req RecommendRequest) string {
	if prof, ok := wfCtx.Profile.(*profile.UserProfile); ok && prof != nil && prof.DateKey != "" {
		return prof.DateKey
	}
	if dt := strings.TrimSpace(req.DateOverride); isValidDateString(dt) {
		return dt
	}
	return time.Now().Format("2006-01-02")
}

func (s *Server) persistHistory(uID, scene, dateKey string, candidates []*model.Item) {
	if s.historyStore == nil || len(candidates) == 0 {
		return
	}
	itemNames := make([]string, 0, len(candidates))
	for _, item := range candidates {
		itemNames = append(itemNames, item.Name)
	}
	if err := s.historyStore.SaveHistoryWithDate(uID, scene, itemNames, dateKey); err != nil {
		fmt.Printf("Warning: Failed to save history for user %s scene %s: %v\n", uID, scene, err)
	}
}

func (s *Server) handleRecommend(c *gin.Context) {
	scene := c.Param("scene")
	if scene == "" {
		c.JSON(http.StatusBadRequest, gin.H{"error": "scene parameter is required"})
		return
	}

	var req RecommendRequest
	if err := c.ShouldBindJSON(&req); err != nil && !errors.Is(err, io.EOF) {
		c.JSON(http.StatusBadRequest, gin.H{"error": "invalid request body: " + err.Error()})
		return
	}
	req.DateOverride = strings.TrimSpace(req.DateOverride)
	if req.DateOverride != "" && !isValidDateString(req.DateOverride) {
		c.JSON(http.StatusBadRequest, gin.H{"error": "invalid date format, expected YYYY-MM-DD"})
		return
	}

	uVal, exists := c.Get("user")
	if !exists {
		c.JSON(http.StatusUnauthorized, gin.H{"error": "user not authenticated"})
		return
	}
	u := uVal.(*model.User)

	requestUser := &model.User{
		ID:        u.ID,
		Name:      u.Name,
		Token:     u.Token,
		Favorites: req.Favorites,
	}
	opts := req.toOptions()
	isAsync := c.Query("async") == "true"
	wantDebug := c.Query("debug") == "true"

	if isAsync {
		task := s.taskManager.NewTask()
		taskID := task.ID
		c.JSON(http.StatusAccepted, gin.H{"task_id": taskID})

		go func() {
			defer func() {
				if r := recover(); r != nil {
					log.Printf("Async recommendation panic for task %s: %v", taskID, r)
					_ = s.taskManager.SetError(taskID, fmt.Errorf("internal panic: %v", r))
				}
			}()
			_ = s.taskManager.UpdateStatus(taskID, taskpkg.StatusProcessing)
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
			defer cancel()

			wfCtx := workflow.NewContext(ctx, requestUser.ID, requestUser)
			wfCtx.Options = opts
			wfCtx.Scene = scene
			wfCtx.Config = map[string]interface{}{"domain": scene}

			t0 := time.Now()
			if err := s.engine.Run(wfCtx, scene); err != nil {
				_ = s.taskManager.SetError(taskID, err)
				return
			}

			candidates := wfCtx.GetCandidates()
			if !req.SkipHistorySave {
				s.persistHistory(u.ID, scene, resolveActiveDateKey(wfCtx, req), candidates)
			}

			payload := gin.H{
				"scene":      scene,
				"items":      candidates,
				"latency_ms": time.Since(t0).Milliseconds(),
			}
			if wantDebug {
				timings, logs, extra := wfCtx.SnapshotDebug()
				payload["debug"] = gin.H{
					"timings_ms": timings,
					"extra":      extra,
					"logs":       logs,
				}
			}
			_ = s.taskManager.SetResult(taskID, payload)
		}()
		return
	}

	ctx, cancel := context.WithTimeout(c.Request.Context(), 300*time.Second)
	defer cancel()

	wfCtx := workflow.NewContext(ctx, requestUser.ID, requestUser)
	wfCtx.Options = opts
	wfCtx.Scene = scene
	wfCtx.Config = map[string]interface{}{"domain": scene}

	t0 := time.Now()
	if err := s.engine.Run(wfCtx, scene); err != nil {
		if strings.Contains(err.Error(), "pipeline not found") {
			c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("scene '%s' not supported", scene)})
			return
		}
		c.JSON(http.StatusInternalServerError, gin.H{"error": fmt.Sprintf("recommendation failed: %v", err)})
		return
	}

	candidates := wfCtx.GetCandidates()
	dateKey := resolveActiveDateKey(wfCtx, req)
	if !req.SkipHistorySave {
		s.persistHistory(u.ID, scene, dateKey, candidates)
	}

	resp := gin.H{
		"scene":      scene,
		"items":      candidates,
		"latency_ms": time.Since(t0).Milliseconds(),
	}
	if wantDebug {
		timings, logs, extra := wfCtx.SnapshotDebug()
		resp["debug"] = gin.H{
			"timings_ms": timings,
			"extra":      extra,
			"logs":       logs,
		}
	}
	c.JSON(http.StatusOK, resp)
}

type feedbackRequest struct {
	SongName string `json:"song_name"`
	Artist   string `json:"artist"`
	Action   string `json:"action"`
}

func (s *Server) handleFeedback(c *gin.Context) {
	if s.feedbackStore == nil {
		c.JSON(http.StatusServiceUnavailable, gin.H{"error": "feedback store unavailable"})
		return
	}
	c.Request.Body = http.MaxBytesReader(c.Writer, c.Request.Body, 16*1024)
	var req feedbackRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "invalid feedback body: " + err.Error()})
		return
	}
	u := c.MustGet("user").(*model.User)
	ev := feedback.Event{
		UserID:    u.ID,
		SongName:  strings.TrimSpace(req.SongName),
		Artist:    strings.TrimSpace(req.Artist),
		Action:    strings.TrimSpace(strings.ToLower(req.Action)),
		Timestamp: time.Now().Unix(),
	}
	if !feedback.IsValidAction(ev.Action) {
		c.JSON(http.StatusBadRequest, gin.H{"error": "unsupported feedback action"})
		return
	}
	if len(ev.SongName) > 256 || len(ev.Artist) > 256 {
		c.JSON(http.StatusBadRequest, gin.H{"error": "song_name or artist too long"})
		return
	}
	if ev.Action == feedback.ActionDislikeArtist && ev.Artist == "" {
		c.JSON(http.StatusBadRequest, gin.H{"error": "artist is required for dislike_artist"})
		return
	}
	if ev.Action != feedback.ActionDislikeArtist && ev.SongName == "" {
		c.JSON(http.StatusBadRequest, gin.H{"error": "song_name is required"})
		return
	}
	if err := s.feedbackStore.Record(ev); err != nil {
		log.Printf("Error saving feedback for user %s: %v", u.ID, err)
		c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to save feedback"})
		return
	}
	c.JSON(http.StatusOK, gin.H{
		"status": "recorded",
		"state":  s.feedbackStore.GetUserState(u.ID),
	})
}

func (s *Server) handleClearFeedback(c *gin.Context) {
	if s.feedbackStore == nil {
		c.JSON(http.StatusServiceUnavailable, gin.H{"error": "feedback store unavailable"})
		return
	}
	u := c.MustGet("user").(*model.User)
	if err := s.feedbackStore.ClearUser(u.ID); err != nil {
		log.Printf("Error clearing feedback for user %s: %v", u.ID, err)
		c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to clear feedback"})
		return
	}
	c.JSON(http.StatusOK, gin.H{
		"status": "cleared",
		"state":  s.feedbackStore.GetUserState(u.ID),
	})
}

func (s *Server) handleGetProfile(c *gin.Context) {
	u := c.MustGet("user").(*model.User)
	var fbState feedback.UserState
	if s.feedbackStore != nil {
		fbState = s.feedbackStore.GetUserState(u.ID)
	}
	scene := c.Query("scene")
	if scene == "" {
		scene = "music"
	}
	histCount := 0
	if s.historyStore != nil {
		if h, err := s.historyStore.GetRecentHistory(u.ID, scene, 14); err == nil {
			histCount = len(h)
		}
	}
	c.JSON(http.StatusOK, gin.H{
		"user_id":            u.ID,
		"name":               u.Name,
		"feedback":           fbState,
		"recent_history_len": histCount,
		"history_scene":      scene,
	})
}

func (s *Server) handleClearHistory(c *gin.Context) {
	if s.historyStore == nil {
		c.JSON(http.StatusServiceUnavailable, gin.H{"error": "history store unavailable"})
		return
	}
	u := c.MustGet("user").(*model.User)
	scene := c.Query("scene")
	if err := s.historyStore.ClearUserHistory(u.ID, scene); err != nil {
		log.Printf("Error clearing history for user %s scene %s: %v", u.ID, scene, err)
		c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to clear history"})
		return
	}
	c.JSON(http.StatusOK, gin.H{
		"status": "cleared",
		"scene":  scene,
	})
}

func (s *Server) handleCatalogSearch(c *gin.Context) {
	if s.catalog == nil {
		c.JSON(http.StatusServiceUnavailable, gin.H{"error": "catalog not loaded"})
		return
	}
	q := strings.TrimSpace(c.Query("q"))
	if q == "" {
		c.JSON(http.StatusOK, gin.H{"items": []interface{}{}, "catalog_size": s.catalog.Len()})
		return
	}
	limit := 12
	if rawLim := c.Query("limit"); rawLim != "" {
		if v, err := strconv.Atoi(rawLim); err == nil && v > 0 && v <= 50 {
			limit = v
		}
	}
	rows := s.catalog.Search(q, limit)
	out := make([]gin.H, 0, len(rows))
	for _, r := range rows {
		song := s.catalog.SongView(r)
		out = append(out, gin.H{
			"id":          song.ID,
			"name":        song.Name,
			"artist":      song.Artist,
			"language":    song.Language,
			"n_playlists": song.NPlaylists,
			"top_tags":    song.TopTags,
		})
	}
	c.JSON(http.StatusOK, gin.H{
		"items":        out,
		"catalog_size": s.catalog.Len(),
	})
}
