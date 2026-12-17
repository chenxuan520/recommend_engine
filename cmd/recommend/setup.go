package main

import (
	"fmt"
	"recommend_engine/internal/feedback"
	"recommend_engine/internal/history"
	"recommend_engine/internal/nodes"
	"recommend_engine/internal/workflow"
	"recommend_engine/pkg/llm"
)

// RegisterNodes 注册所有可用的 Workflow 节点（含 v2 四阶段节点与经典兼容节点）
func RegisterNodes(
	llmCfg *LLMGlobalConfig,
	llmConfigPath string,
	historyStore history.Store,
	feedbackStore feedback.Store,
) *workflow.Registry {
	registry := workflow.NewRegistry()

	// v2 四阶段核心节点
	registry.Register("profile_builder", func(cfg workflow.NodeConfig) (workflow.Node, error) {
		return nodes.NewProfileBuilderNode(cfg, historyStore, feedbackStore)
	})
	registry.Register("recall_vector", nodes.NewVectorRecallNode)
	registry.Register("recall_graph", nodes.NewGraphRecallNode)
	registry.Register("rank_multifeature", nodes.NewMultiFeatureRankNode)
	registry.Register("rerank_mmr", nodes.NewMMRRerankNode)

	// LLM 召回（可选，仅在配置中包含对应 key 且有效时使用）
	registry.Register("recall_llm", func(cfg workflow.NodeConfig) (workflow.Node, error) {
		key, ok := cfg.Config["llm_config_key"].(string)
		if !ok {
			return nil, fmt.Errorf("llm_recall_node '%s' missing 'llm_config_key'", cfg.Name)
		}
		if llmCfg == nil {
			return nil, fmt.Errorf("llm config not loaded (missing %s)", llmConfigPath)
		}
		cred, ok := llmCfg.LLMs[key]
		if !ok {
			return nil, fmt.Errorf("llm config key '%s' not found in %s", key, llmConfigPath)
		}
		client := llm.NewOpenAIClient(cred.ChatEndpoint, cred.APIKey, cred.Model)
		count, _ := cfg.Config["count"].(float64)
		variant, _ := cfg.Config["variant"].(string)
		temperature, _ := cfg.Config["temperature"].(float64)
		return nodes.NewLLMRecallNode(cfg.Name, client, int(count), variant, temperature), nil
	})

	// 经典本地节点与过滤器（保持向后兼容）
	registry.Register("recall_audio", nodes.NewAudioRecallNode)
	registry.Register("filter_history", func(cfg workflow.NodeConfig) (workflow.Node, error) {
		return nodes.NewHistoryFilterNode(cfg, historyStore)
	})
	registry.Register("filter_favorites", nodes.NewFavoritesFilterNode)
	registry.Register("rank_simple", nodes.NewSimpleRankNode)
	registry.Register("rank_mix_favorites", nodes.NewMixFavoritesRankNode)

	return registry
}
