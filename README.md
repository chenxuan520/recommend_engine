# Recommend Engine v2（多模态工业级四阶段音乐推荐引擎）

一个基于 Go 的本地低延迟推荐引擎框架，默认对接 **v2 华语扩充多模态曲库（`343,890` 首歌曲，其中纯净华语 `230,589` 首）** 与原生 Int8 双向量索引（`Audio` 声学歌词融合向量 + `CF` 歌单协同过滤向量），并保留可选 LLM 协同节点。内建 **四阶段架构（用户画像与负反馈 -> 多路并发召回 -> 多特征精排 -> MMR 多样性重排）** 与零依赖交互式 Web 调试台（`/playground`）。

## 核心架构（四阶段 Pipeline）

1. **Stage 1 · 用户画像与上下文（`profile_builder`）**
   - 合并请求中的 `favorites`、`recent_plays`（1.8x 权重）、持久化 `like` / `play_complete`、负反馈 `dislike` / `skip` / `dislike_artist`，并将近 14 天推荐历史直接**下推至召回扫描阶段排除**。
   - 使用加权球面 K-Means++ 生成多兴趣中心（支持多流派防串味），并对不喜欢歌曲方向做向量排斥（repulsion）。
2. **Stage 2 · 多路并发召回（`parallel`）**
   - `recall_vector (audio)`：跨 34.4 万曲库 2D/VGGish/BGE 多模态声学向量并行扫描（原生 Int8 量化，无需全库解压）。
   - `recall_vector (cf)`：歌单共现 SVD-256 协同过滤向量并行召回。
   - `recall_vector (audio discovery)`：限定低至中热度区间的高相似宝藏单曲掘新通道。
   - `recall_graph`：基于共享倒排表（`ByArtist` + `ByTag`）的高口碑歌手与标签图谱召回。
   - 可选 `recall_llm`：支持接入 Doubao / OpenAI 兼容模型做混合共识召回。
3. **Stage 3 · 多特征精排（`rank_multifeature`）**
   - 对全量候选补全跨通道特征（音频相似度、CF 相似度、多路共识分、对数饱和热度、语种贴合、标签贴合、负反馈排斥惩罚、可控新鲜度扰动），输出 `score_breakdown` 分项打分与中文可解释推荐理由（`reason`）。
4. **Stage 4 · MMR 多样性重排与探索槽位（`rerank_mmr`）**
   - 基于音频向量两两余弦相似度执行 **MMR（Maximal Marginal Relevance）** 重排，结合同艺人最小间隔窗口（`artist_window`）、全局同艺人上限（`max_per_artist`）、同曲去重及按比例均匀插入的高契合探索槽位。

## 新鲜度与不重复保障

- **`music`（默认推荐流，Refresh 模式）**：每次刷新引入按用户与序列号派生的 Gumbel-Top-K 可控微扰动 + 14 天历史下推排除，连续刷多批保持 0% 重复且不亏空。
- **`music_daily`（网易云风日推，Daily 模式）**：以 `SHA256(user + scene + date)` 为种子并忽略当天自身写入的日期记录——**同一天多次请求 100% 稳定一致，跨天自动换新，且 14 天内跨日不重复**。
- **`music_radar` / `music_similar`**：分别侧重 30% 探索宝藏单曲与弱化热度的近邻相似电台。

## 文档与训练方法论

* 📐 **[模型训练、量化格式与架构详解](docs/model_training_and_architecture.md)**：五源华语曲库合并（34.4 万首 / 23 万华语）、`MusicUnifiedRecNetV2` 多模态对比学习、严格防泄露评测数据、`MAUD01` Int8 量化规范与 `pread` 低内存（53–81 MiB）改造。
* 🏋️ **[训练与新歌编码脚本](training/README.md)**：`colab/` 完整训练与导出流水线及 `tools/encode_new_song.py` 离线编码工具。
* 🔌 **[HTTP API 文档](docs/api.md)** & 🛠️ **[开发扩展指南](docs/development.md)**。

### v1 vs v2 关键升级对比

| 维度 | v1 (`S16k` 单源) | v2 (`5 源融合`) |
|---|---|---|
| 净候选曲库 / 纯净华语数 | `162,728` / `38,057` | **`343,890` / `230,589`（6.06× 华语）** |
| S16k 常规歌单 `z_fused Recall@20` | `3.01%` | **`8.74%`**（混合 `Route 1+2` `8.95%`） |
| 外部华语歌单 `sp2025_zh Recall@20` | - | **`20.35%`**（`HitRate@20 = 61.11%`） |
| 服务端常驻内存（全库加载后） | 全堆加载 ~`1.59 GiB`（v2 未压缩前） | **压缩至 ~`53–81 MiB` RSS（~10–14× 下降）** |

## 快速开始

### 1. 下载 v2 权重与曲库产物

运行仓库自带脚本，从 GitHub Release（`v2.0.0-models`）下载 3 个服务端运行文件（总计约 `179 MiB`）到 `models/v2/`（纯本地运行，无需配置任何 LLM Key）：

```bash
./scripts/download_models.sh

# 国内服务器可使用镜像前缀加速：
# GH_PROXY="https://ghfast.top/" ./scripts/download_models.sh
```

> 服务采用无指针紧凑曲库 + Int8 向量磁盘流式读取，启动后常驻内存仅约 **55–80 MiB**。

### 2. 启动服务与 Web 调试台

```bash
go run ./cmd/recommend
```

服务默认监听 `:8080`：
- **Web 交互调试台**: 打开浏览器访问 `http://localhost:8080/playground`（支持直接上传 NetEase 风格收藏 JSON、搜索 34 万曲库、切换 4 个场景、调节探索比例与热度偏好、实时查看推荐理由与打分拆解，并点击喜欢/不喜欢/屏蔽歌手测试反馈闭环）。
- **健康检查**: `GET http://localhost:8080/healthz`

### 3. API 快速示例

```bash
# 获取默认刷新流推荐（带 ?debug=true 查看阶段耗时与得分详情）
curl -X POST -H "Authorization: Bearer sk-token-alice" \
     -H "Content-Type: application/json" \
     -d '{"favorites": ["七里香 - 周杰伦", "说谎 - 林宥嘉", "写给黄淮 - 邵帅"]}' \
     "http://localhost:8080/api/v1/recommend/music?debug=true"

# 获取今日固定日推（支持 ?date=YYYY-MM-DD 覆盖测试跨日轮换）
curl -X POST -H "Authorization: Bearer sk-token-alice" \
     -H "Content-Type: application/json" \
     -d '{"favorites": ["七里香 - 周杰伦", "说谎 - 林宥嘉"]}' \
     "http://localhost:8080/api/v1/recommend/music_daily"

# 记录实时正/负反馈（like / play_complete / skip / dislike / dislike_artist）
curl -X POST -H "Authorization: Bearer sk-token-alice" \
     -H "Content-Type: application/json" \
     -d '{"song_name": "水星记", "artist": "郭顶", "action": "dislike"}' \
     "http://localhost:8080/api/v1/feedback"
```

更多接口参数请查阅 [docs/api.md](docs/api.md)。

## 目录结构

*   `cmd/recommend/`: 入口、配置解析（`configs/server.yaml` + CLI flags）与节点注册表。
*   `internal/catalog/`: 共享 gzip 曲库索引（歌曲/艺人/标签/语种倒排）与原生 Int8/FP16 向量引擎。
*   `internal/feedback/`: 持久化 JSONL 实时用户反馈存储（`like` / `play_complete` / `skip` / `dislike` / `dislike_artist`）。
*   `internal/history/`: 日期感知推荐曝光历史存储与清理。
*   `internal/profile/`: 多兴趣球面聚类、负反馈向量排斥与确定性/刷新种子构造。
*   `internal/nodes/`: 四阶段核心节点（`profile_builder`, `recall_vector`, `recall_graph`, `rank_multifeature`, `rerank_mmr`）及兼容节点（`recall_audio`, `recall_llm`, `filter_history`, `filter_favorites`, `rank_simple`）。
*   `internal/workflow/`: 并发安全 Pipeline 引擎与耗时/共识上下文。
*   `internal/server/` & `internal/web/`: Gin HTTP API 与嵌入式 `/playground` 页面。
*   `training/`: Colab 模型训练、严格防泄露评测、Int8 量化导出流水线（`colab/`）及新歌零样本编码工具（`tools/`）。
*   `docs/` & `scripts/`: API 文档、开发扩展指南、训练架构解析、离线评测基准报告（`docs/benchmarks/`）与 v2 权重一键拉取脚本（`scripts/download_models.sh`）。
