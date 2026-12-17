package main

import (
	"encoding/json"
	"log"
	"os"
	"runtime"
	"runtime/debug"
	"sort"
	"time"

	"recommend_engine/internal/catalog"
	"recommend_engine/internal/feedback"
	"recommend_engine/internal/history"
	"recommend_engine/internal/logger"
	"recommend_engine/internal/server"
	taskpkg "recommend_engine/internal/task"
	"recommend_engine/internal/user"
	"recommend_engine/internal/workflow"
)

func findFirstCatalogPath(nodes []workflow.NodeConfig) string {
	for _, n := range nodes {
		if p, ok := n.Config["catalog_path"].(string); ok && p != "" {
			return p
		}
		if len(n.Nodes) > 0 {
			if p := findFirstCatalogPath(n.Nodes); p != "" {
				return p
			}
		}
	}
	return ""
}

func resolveDefaultCatalog(pipelinesPath string) *catalog.Catalog {
	data, err := os.ReadFile(pipelinesPath)
	if err != nil {
		return nil
	}
	var cfg workflow.GlobalConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil
	}
	scenes := make([]string, 0, len(cfg.Pipelines))
	for scene := range cfg.Pipelines {
		if scene == "music" {
			continue
		}
		scenes = append(scenes, scene)
	}
	sort.Strings(scenes)
	if _, hasMusic := cfg.Pipelines["music"]; hasMusic {
		scenes = append([]string{"music"}, scenes...)
	}
	for _, scene := range scenes {
		p := cfg.Pipelines[scene]
		if catPath := findFirstCatalogPath(p.Nodes); catPath != "" {
			cat, err := catalog.LoadCatalogCached(catPath)
			if err == nil {
				return cat
			}
		}
	}
	return nil
}

func main() {
	if os.Getenv("GOGC") == "" {
		debug.SetGCPercent(35)
	}
	serverCfg := InitServerConfig()

	logger.SetDebug(serverCfg.Server.Debug)
	if serverCfg.Server.Debug {
		logger.Info("Debug logging enabled")
	}

	userProvider, err := user.NewStaticProvider(serverCfg.Paths.Users)
	if err != nil {
		log.Fatalf("Failed to init user provider: %v", err)
	}

	historyStore, err := history.NewFileStore(serverCfg.Paths.History)
	if err != nil {
		log.Fatalf("Failed to init history store: %v", err)
	}
	if err := historyStore.Cleanup(30); err != nil {
		log.Printf("Warning: Failed to perform initial history cleanup: %v", err)
	}
	go func() {
		ticker := time.NewTicker(24 * time.Hour)
		defer ticker.Stop()
		for range ticker.C {
			if err := historyStore.Cleanup(30); err != nil {
				log.Printf("Error during scheduled history cleanup: %v", err)
			} else {
				log.Println("History cleanup completed successfully")
			}
		}
	}()

	feedbackStore, err := feedback.NewFileStore(serverCfg.Paths.Feedback)
	if err != nil {
		log.Fatalf("Failed to init feedback store: %v", err)
	}

	llmCfg, err := loadLLMConfig(serverCfg.Paths.LLM)
	if err != nil {
		log.Fatalf("Failed to load llm config: %v", err)
	}

	registry := RegisterNodes(llmCfg, serverCfg.Paths.LLM, historyStore, feedbackStore)

	engine, err := workflow.NewEngine(serverCfg.Paths.Pipelines, registry)
	if err != nil {
		log.Fatalf("Failed to init engine (pipelines=%s): %v (run ./scripts/download_models.sh to fetch v2 model weights)", serverCfg.Paths.Pipelines, err)
	}

	defaultCatalog := resolveDefaultCatalog(serverCfg.Paths.Pipelines)
	runtime.GC()
	debug.FreeOSMemory()
	taskManager := taskpkg.NewManager()

	srv := server.NewServer(userProvider, engine, historyStore, feedbackStore, taskManager, defaultCatalog)
	log.Printf("Starting HTTP server on port %s (pipelines=%s)...", serverCfg.Server.Port, serverCfg.Paths.Pipelines)
	if err := srv.Run(":" + serverCfg.Server.Port); err != nil {
		log.Fatalf("Server failed: %v", err)
	}
}
