# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 常用开发命令

- 构建全部包：`go build -v ./...`
- 构建服务二进制：`go build -o recommend-server ./cmd/recommend`
- 本地运行：`go run ./cmd/recommend`
- 开启调试日志运行：`go run ./cmd/recommend -debug`
- 运行全部 Go 测试：`go test -v ./...`
- 运行单个测试：`go test -v ./path/to/package -run TestName`
- 运行集成测试脚本：`./test/run.sh`
- 运行异步集成测试脚本：`./test/test_async.sh`

本仓库的 README 和 CI 中没有提供 lint 命令，不要自行补充不存在的 lint 流程。

## 配置与运行约定

- 服务默认从 `configs/server.yaml` 读取配置，也可以通过命令行参数覆盖。
- `cmd/recommend/config.go` 中的配置优先级为：CLI flags > `configs/server.yaml` > 硬编码默认值。
- 关键参数：`-config`、`-port`、`-debug`、`-users`、`-pipelines`、`-llm`、`-history`。
- 关键配置文件：
  - `configs/users.yaml`：Bearer Token 鉴权用户
  - `configs/llm.yaml`：按名称管理的 LLM endpoint / key / model
  - `configs/demo_llm.yaml`：LLM 配置示例
  - `configs/pipelines.json`：按 scene 定义推荐流水线
  - `configs/server.yaml`：服务端口、debug 和配置路径
- 推荐历史会持久化到配置中的 history 路径，默认是 `data/history.jsonl`。
- README 中的本地 API 示例使用 `configs/users.yaml` 中的 Bearer Token，并默认请求 `music` scene。

## 架构概览

- `cmd/recommend/main.go` 是程序入口，负责串联配置加载、静态用户提供者、文件型历史记录存储、LLM 配置加载、节点注册、工作流引擎、异步任务管理器和 Gin 服务。
- `cmd/recommend/setup.go` 是节点类型到具体实现的装配点。`recall_llm` 节点会根据 `configs/llm.yaml` 中的命名配置创建客户端，并读取 pipeline 节点里的 `count`、`variant`（召回视角）、`temperature`（采样温度）参数。
- `internal/server/server.go` 提供 `/api/v1` 下的 HTTP API，核心接口是 `POST /recommend/:scene` 和 `GET /recommend/result/:task_id`。所有路由都走 Bearer Token 鉴权。`POST /recommend/:scene?async=true` 会走后台异步执行，并把结果存到内存任务管理器中。
- `internal/workflow/engine.go` 负责读取 `configs/pipelines.json`，基于 registry 构建不同 scene 的流水线。推荐流程是配置驱动的，不是写死在 handler 里的。
- `internal/workflow/` 是工作流框架实现，其中 `parallel` 是框架级组合节点，用来并发执行子节点。
- `internal/nodes/` 放具体推荐节点实现，如 `recall_llm`、`filter_history`、`filter_favorites`、`rank_simple`、`rank_mix_favorites`。
- `pkg/llm/openai.go` 提供 OpenAI 兼容协议的 HTTP 客户端，供 LLM 召回节点使用。
- `internal/history/store.go` 是主要持久化状态；`internal/task/manager.go` 仅存内存，用于异步任务查询。

## 当前推荐流水线

当前启用的流水线定义在 `configs/pipelines.json` 的 `music` scene 中：

1. 先进入一个 `parallel` 组，并发执行 4 个使用 `doubao` 配置的 `recall_llm` 节点。四路通过 `variant`（召回视角：经典 / 小众 / 新歌 / 情绪）和 `temperature`（0.4~1.0）做差异化。
2. 各路召回结果在写入候选集（`workflow.Context.SetRecallResult`）时按 `ID`（空则 `Name`）去重；被多路同时命中的歌曲会累加分数作为共识信号。
3. `filter_history` 过滤最近推荐过的结果（`lookback_days` 默认按配置，当前为 1 天）。
4. `filter_favorites` 过滤请求里已经收藏的内容。
5. `rank_simple` 按相关性分数降序（`order: desc`）排序并截断到 `limit`。

> 说明：`rank_mix_favorites`（把少量收藏混回结果）已从 `music` 流程移除，以避免与 `filter_favorites` 自相矛盾；其节点实现仍保留并已修复（去重 + 随机插入、不再整体打乱排序），可按需在 pipeline 中重新启用。

## 扩展方式

- 新的工作流节点实现放在 `internal/nodes/`。
- 新节点类型需要在 `cmd/recommend/setup.go` 中注册。
- 调整推荐流程时，优先修改 `configs/pipelines.json` 中的节点编排，而不是直接改 HTTP 层逻辑。
- 如果接入的是 OpenAI 兼容模型，通常只需要改 `configs/llm.yaml` 并在 pipeline 中引用；如果不兼容，则需要在 `pkg/llm/` 下新增客户端实现。
