# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 常用开发命令

- 构建全部包：`go build -v ./...`
- 构建服务二进制：`go build -o recommend-server ./cmd/recommend`
- 本地运行（默认启用 `configs/pipelines_v2.json` 与 `/playground`）：`go run ./cmd/recommend`
- 开启调试日志运行：`go run ./cmd/recommend -debug`
- 运行全部 Go 竞态检测测试：`go test -race -count=1 -v ./...`
- 运行单个测试：`go test -race -v ./internal/nodes -run TestFourStageRefreshNeverRepeatsAndExplainable`

本仓库的 Go 版本约束为 `go 1.18`（`go.mod`），编写代码时避免使用 Go 1.21+ 新增内置函数/包（如 `min`/`max`、`slices`、`maps`、`math/rand/v2`）。

## 配置与运行约定

- 服务默认从 `configs/server.yaml` 读取配置，命令行 flags 优先级更高。
- 关键参数：`-config`、`-port`、`-debug`、`-users`、`-pipelines`、`-llm`、`-history`、`-feedback`。
- 关键配置文件：
  - `configs/users.yaml`：Bearer Token 鉴权用户
  - `configs/server.yaml`：默认指向 `configs/pipelines_v2.json`、`data/history.jsonl`、`data/feedback.jsonl`
  - `configs/pipelines_v2.json`：v2 四阶段多场景流水线（`music`, `music_daily`, `music_radar`, `music_similar`）
  - `configs/pipelines_audio_only.json`：单场景 v2 本地流水线
  - `configs/pipelines_hybrid.json`：本地 v2 + Doubao LLM 混合流水线
  - `configs/pipelines.json`：纯 LLM 原始兼容流水线
  - `configs/demo_llm.yaml` / `configs/llm.yaml`：LLM 配置（无本地文件或不使用 `recall_llm` 时可安全跳过而不阻塞启动）

## 架构概览（四阶段 v2 + 兼容旧节点）

1. **`internal/catalog/`**：全局按路径单例缓存共享 Gzip 曲库（40 字节无指针定长记录 + 连续字符串 arena + FNV-64 排序二分索引）与原生 **Int8 磁盘流式向量索引**（仅保留 scales 与 1-bit `HasRow` 位图在内存中，按需 `ReadAt` 流式检索，整机常驻内存 ~55–80 MiB），同时支持 `FP16` 兼容与余弦点积；默认权重路径 `models/v2/`（可通过 `./scripts/download_models.sh` 下载）。
2. **`internal/feedback/` & `internal/history/`**：
   - `feedback.FileStore` 持久化 `like` / `play_complete` / `skip` / `dislike` / `dislike_artist`（后置 `like` 可覆盖同曲 `dislike`）。
   - `history.FileStore` 记录 `DateKey`，支持 `GetHistoryExcludingDate` 以保证 `music_daily` 同天幂等、跨日换新与 30 天留存清理。
3. **`internal/profile/`**：将收藏、近期播放、持久化反馈与 14 天推荐历史统一解析进 `UserProfile`，构建加权球面 K-Means++ 音频/协同多兴趣中心，并施加不喜欢向量排斥与刷新/日推确定性种子。
4. **`internal/nodes/`**：
   - **Stage 1 (`profile_builder`)**：构建 `ctx.Profile` 与统计 telemetry。
   - **Stage 2 (`recall_vector`, `recall_graph`, 可选 `recall_llm`)**：在并行多线程扫描阶段下推排除历史、屏蔽艺人、低热度/同人曲过滤，使用 Gumbel-Top-K 扰动防刷空，无种子冷启动时按语种均衡兜底。
   - **Stage 3 (`rank_multifeature`)**：补全跨通道音频/CF 相似度、多路共识分、对数饱和热度、标签与语种贴合、负反馈排斥，并输出 `score_breakdown` 与中文推荐理由 `reason`。
   - **Stage 4 (`rerank_mmr`)**：基于音频向量的滑动窗口 MMR 多样性重排、同艺人间隔窗口、全局艺人上限与均匀探索槽位插入。
   - 兼容节点保留：`recall_audio`、`filter_history`、`filter_favorites`、`rank_simple`、`rank_mix_favorites`。
5. **`internal/server/` & `internal/web/`**：提供 `/api/v1/recommend/:scene`、`?debug=true`、`?async=true`、`/api/v1/feedback`、`/api/v1/profile`、`/api/v1/scenes`、`/api/v1/catalog/search`、`DELETE /api/v1/history|feedback` 以及零依赖嵌入式 `/playground` 页面。
