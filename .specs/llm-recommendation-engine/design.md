# 架构设计文档

## 概述

本系统旨在构建一个高度可扩展、配置驱动的推荐引擎框架，MVP 版本专注于利用大语言模型（LLM）进行音乐推荐。系统核心采用**Pipeline/Workflow** 模式，将推荐流程拆解为一系列可独立执行、可编排的 **节点 (Node)**。通过 JSON 配置文件定义 Node 的执行顺序，实现流程的动态编排。

## 架构

系统采用 **配置驱动的管道架构 (Configuration-Driven Pipeline Architecture)**：

1.  **流程上下文 (Workflow Context)**: 一个贯穿整个请求生命周期的“大结构体”，承载所有状态（用户信息、候选集、中间结果、最终结果）。
2.  **节点 (Node)**: 最小执行单元。每个 Node 负责处理 Context 中的特定数据。
    *   **Recall Node**: 负责召回（如 LLM 召回）。
    *   **Filter Node**: 负责过滤（如历史去重）。
    *   **Rank Node**: 负责排序（粗排/精排）。
    *   **ReRank Node**: 负责重排（混排）。
3.  **管道引擎 (Pipeline Engine)**: 负责解析 JSON 编排配置，构建执行链路，并依次驱动 Node 执行。
4.  **节点注册表 (Node Registry)**: 负责注册和管理所有可用的 Node 实现，支持插件化扩展。

```mermaid
graph TD
    Config[Pipeline Config (JSON)] --> Engine[Pipeline Engine]
    Registry[Node Registry] -.-> Engine
    
    subgraph "Execution Flow"
        Ctx[Workflow Context]
        Engine --Execute Node 1--> Node1[Parallel: Multi LLM Recall + 去重/共识加权]
        Node1 --Update Ctx--> Ctx
        Engine --Execute Node 2--> Node2[History Filter Node]
        Node2 --Update Ctx--> Ctx
        Engine --Execute Node 3--> Node3[Favorites Filter Node]
        Node3 --Update Ctx--> Ctx
        Engine --Execute Node 4--> Node4[Relevance Rank Node desc]
        Node4 --Update Ctx--> Ctx
    end
    
    User[User Provider] --> Ctx
    DB[History Store] --> Node2
    LLM[LLM Service] --> Node1
```

## 组件和接口

### 1. Workflow Core (`internal/workflow`)

*   **`Context`**: 核心上下文结构体，在 Node 间传递。**注意：必须保证并发安全，特别是写操作。**
    ```go
    type WorkflowContext struct {
        Ctx          context.Context
        UserID       string
        User         *User              
        Config       map[string]interface{} 
        
        // 数据流转区 (并发安全访问)
        mu             sync.RWMutex
        Candidates     []*Item            // 当前候选集（随流程不断变化）
        RecallResults  map[string][]*Item // Key: 召回源名称
        seen           map[string]*Item   // 去重索引：Key 为 Item.ID（空则 Name）
        // ...
    }
    ```
    > **召回合并去重 + 共识加权**：`SetRecallResult`/`AddCandidates` 写入候选集时按 `seen` 去重；被多路召回同时命中的条目会把 `Score` 累加到同一对象上作为「共识」信号，使其在后续精排中排得更靠前。

*   **`Node`**: 通用节点接口。
*   **`ParallelNode`**: 组合节点，负责并发执行子节点。
    *   类型标识: `group` 或 `parallel`
    *   逻辑: 启动多个 Goroutine 执行子节点，等待所有完成，并处理错误聚合。

*   **`Engine`**: 流程执行引擎。
    *   `NewEngine(config PipelinesConfig, registry *Registry) *Engine`
    *   `Run(ctx *WorkflowContext, scene string) error` // 根据 scene 选择执行哪条 pipeline

### 2. Pipeline Configuration

*   **`pipelines.json`**: 编排配置文件。支持为每个场景配置独立的属性和流程。
    *   引入 `type: "parallel"` 节点支持多路并发召回。
    ```json
    {
      "pipelines": {
        "music": {
          "description": "Music Recommendation Pipeline",
          "timeout_ms": 300000,
          "nodes": [
            {
              "name": "llm_recall_group",
              "type": "parallel",
              "nodes": [
                {
                  "name": "doubao_recall_classic",
                  "type": "recall_llm",
                  "config": { "llm_config_key": "doubao", "count": 40, "temperature": 0.4, "variant": "侧重经典代表作" }
                },
                {
                  "name": "doubao_recall_niche",
                  "type": "recall_llm",
                  "config": { "llm_config_key": "doubao", "count": 40, "temperature": 0.8, "variant": "侧重小众冷门" }
                }
              ]
            },
            {
              "name": "history_dedup",
              "type": "filter_history",
              "config": { "lookback_days": 1 }
            },
            {
              "name": "favorites_dedup",
              "type": "filter_favorites",
              "config": {}
            },
            {
              "name": "relevance_rank",
              "type": "rank_simple",
              "config": { "order": "desc", "limit": 30 }
            }
          ]
        }
      }
    }
    ```

### 3. Node Implementations (`internal/nodes`)

*   **`LLMRecallNode`**: 实现 `Node` 接口。
    *   从 `WorkflowContext` 读取 `User.Favorites`；为空时改用「热门兜底」Prompt（冷启动）。
    *   支持 `variant`（召回视角）与 `temperature`（采样温度）配置，用于差异化多路召回。
    *   调用 LLM 服务，按返回顺序给每个 `Item.Score` 赋「位置分」（越靠前越相关）。
    *   通过 `SetRecallResult` 写入 `WorkflowContext`（合并时自动去重 + 共识加权）。
*   **`HistoryFilterNode`**: 实现 `Node` 接口。
    *   读取 `WorkflowContext.Candidates`。
    *   调用 `HistoryStore` 获取 `lookback_days`（默认 1 天）内的历史。
    *   剔除命中历史的项，更新 `WorkflowContext.Candidates`。
*   **`FavoritesFilterNode`**: 实现 `Node` 接口。
    *   过滤掉本次请求 `favorites` 中已收藏的歌曲，避免推荐用户已有内容。
*   **`SimpleRankNode`**: 实现 `Node` 接口。
    *   对 `WorkflowContext.Candidates` 按 `Score` 排序（`order: desc/asc`）或 `shuffle`，并按 `limit` 截断。当前 `music` 流程使用 `desc`，即按相关性/共识分降序。
*   **`MixFavoritesRankNode`**（可选混排）: 实现 `Node` 接口。
    *   随机回捞少量收藏、去重后随机插入候选集（不打乱既有排序）。默认不在 `music` 流程启用。

## 数据模型

### User
```go
type User struct {
    ID        string
    Name      string
    Favorites []string 
}
```

### Item
```go
type Item struct {
    ID       string
    Name     string
    Score    float64
    Source   string // 召回源标记
    MetaData map[string]interface{}
}
```

## 错误处理

*   **Node 执行失败**: 
    *   **Fail-Fast**: 关键节点（如所有召回都失败）直接返回错误。
    *   **Fail-Safe**: 非关键节点（如某个辅助排序失效）记录日志并跳过，流程继续。
    *   可在 JSON 配置中为每个 Node 指定 `on_error: "continue" | "abort"`。

## 测试策略

1.  **单元测试**:
    *   测试各个 `Node` 的 `Execute` 方法，Mock `WorkflowContext` 数据。
2.  **引擎测试**:
    *   构建一个包含 Mock Node 的 Pipeline，验证执行顺序和 Context 传递是否正确。
3.  **集成测试**:
    *   加载真实的 `pipeline.json`，运行完整流程。
