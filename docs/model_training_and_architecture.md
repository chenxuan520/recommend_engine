# 多模态音乐推荐引擎：模型训练、量化存储与四阶段架构详解

本文档系统说明 `recommend_engine` v2 的**多源数据工程、神经网络结构与损失函数、防泄露离线评测基准、`MAUD01` Int8 量化格式、Go 端四阶段在线架构、以及低内存（53–81 MiB RSS）工程优化方案**。所有训练与评测脚本已开源在 [training/](../training/)。

---

## 1. 数据工程与多源华语曲库扩充（v1 -> v2）

v1 模型仅使用 `joyfuljune/S16k`（162,728 首），其中的华语歌曲只有 `38,057` 首，部分国民级歌手曲目残缺。v2 融合 **5 个开源数据集** 进行跨源对齐与去重清洗（脚本：[prepare_v2_zh.py](../training/colab/prepare_v2_zh.py)）：

| 数据集 / 来源 | 作用 | v2 贡献 |
|---|---|---|
| `joyfuljune/S16k` | 核心音频声学底座（30s Log-Mel `(64, 469)` + 31 帧 VGGish + 歌词 + 74 维标签 + 46k 歌单） | `162,733` 首候选 + 音频骨干监督 |
| `Spotify-Huge`（精选华语） | 补充声学参数（tempo/energy/valence 等 12D/22D 特征）与主流华语热歌 | `90,000` 首精选曲目 |
| `LIN3046` | 华语流行经典与热歌元数据 | `88,804` 首经典/新生代华语歌 |
| `Genius-Society/emo163` + `LeData/media-metadata-deezer-playlists` | 扩充华语情绪歌单与海外歌单共现图 | 新增共现边（共 `2,384,166` 条去重共现边，覆盖 `171,980` 首歌）+ `2,353` 首补全曲目 |

### 数据清洗与繁简归一
1. **标题与艺人清洗**：利用 `opencc` 统一繁简转换、清洗括号/翻唱后缀并过滤 `DJ/0.8x/伴奏/翻唱/同人/卡拉OK` 等低质冗余版本。
2. **最终线上候选库**：净候选取 `343,890` 首（v1 的 `2.11x`），其中 **纯净华语歌曲 `230,589` 首（v1 的 `6.06x`）**，其余含纯音乐 `51,644`、英语 `41,826`、日语 `12,740`、韩语 `2,423` 及其他语种 `4,268`。
3. **典型华语歌手收录量变化（v1 -> v2）**：
   - 周杰伦：`6 -> 257` ｜ 陈奕迅：`259 -> 582` ｜ 周深：`90 -> 423` ｜ 王菲：`164 -> 425`
   - 林俊杰：`134 -> 291` ｜ 五月天：`124 -> 291` ｜ 邓紫棋：`92 -> 278` ｜ 张学友：`267 -> 642`
   - 林宥嘉：`10 -> 165` ｜ 单依纯：`14 -> 115` ｜ 告五人：`49 -> 78` ｜ 陶喆：`67 -> 159`

---

## 2. 模型架构与训练方法论

### 2.1 双路统一模型 `MusicUnifiedRecNetV2`（`30,777,061` 参数）

模型定义在 [model_v2.py](../training/colab/model_v2.py)，将有原始音频（S16k）和仅含歌词/声学元数据（华语扩充源）的歌曲映射到**同一个 L2 归一化的 256 维超球面**中：

```text
  [30s 音频谱图]                                  [歌词+标签+艺人]
   (64, 469) Log-Mel ──▶ MelBackboneV2 (~21M) ──┐   BAAI/bge-small-zh (512D) ──┐
                         ResNet-SE + AttnPool   │   Spotify 22D 元特征 ───────┼─▶ ContentEncoderV2
   (31, 128) VGGish  ──▶ VGGishTransformerV2 ───┼─▶ audio_proj ──▶ z_audio    │    (含 Artist Dropout 40%)
                         3L Transformer + Pool  │                     │       │           │
                                                                      ▼       ▼           ▼
                                                       门控融合 fuse_modalities ◀── z_content
                                                        (支持随机模态 Drop 训练)
                                                                      │
                                                                      ▼
                                                           z_fused (256D 单位向量)
```

关键设计点（保障纯音频冷启动与无音频扩展曲库都能准确检索）：
- **声学主干防过拟合**：`MelBackboneV2` 在训练期注入随机增益抖动（`±3 dB`）与 `SpecAugment`（2 组频率遮蔽 + 2 组时间遮蔽）；`vgg_branch` 训练期按 `15%` 概率整路丢弃，确保纯 Mel 频谱编码依然独立可靠。
- **互斥模态 Dropout（`drop_content_p=0.30`, `drop_audio_p=0.25`）**：对有音频的歌曲随机屏蔽文本分支或音频分支（绝不双丢），迫使 `z_audio`、`z_content` 和 `z_fused` 落在同一语义空间内，实现“跨模态以音找词、以词找音”。
- **Artist Dropout（`artist_dropout=0.40`）**：防止内容分支偷懒记忆“歌手 ID”而忽略歌词与音乐风格，迫使泛化到同曲风的新歌手。

### 2.2 多目标联合损失函数（[train_v2_zh.py](../training/colab/train_v2_zh.py)）

训练脚本在 Colab L4 GPU（`channels_last` + `expandable_segments:True`）上同时优化 5 个子目标：

$$\mathcal{L} = \mathcal{L}_{\text{pl, fused}} + 0.7 \mathcal{L}_{\text{pl, audio}} + 0.6 \mathcal{L}_{\text{pl, content}} + 0.45 \mathcal{L}_{\text{align}} + 0.4 \mathcal{L}_{\text{tag}}$$

1. **带假阴性屏蔽的对称歌单 InfoNCE（$\mathcal{L}_{\text{pl}}$）**：采样同歌单共现曲对 `(i, j)`（对低热度曲与中文歌单做温和逆流行度重加权），并在对比矩阵中对同一批次内已知同歌单的其他歌曲通过 `masked_fill(off_diag_fn, -1e4)` 剔除，避免把真实好搭档当成负样本惩罚。
2. **音频↔内容双向对齐（$\mathcal{L}_{\text{align}}$）**：双向 InfoNCE + 停止梯度的余弦锁定 `0.5 * mean(1 - cos(z_audio.detach(), z_content))`，让没有音频波形的扩展曲库精准对齐 S16k 声学空间。
3. **多标签 BCE（$\mathcal{L}_{\text{tag}}$）**：分别从 `z_audio`、`z_content`、`z_fused` 预测官方曲风/情绪/语种/场景标签（`pos_weight` 开根号截断至 12）。

### 2.3 协同过滤双塔 `Route 1 SVD-256`

在多模态向量之外，[eval_v2_zh.py](../training/colab/eval_v2_zh.py) 对全量去重后的歌单–歌曲交互矩阵做逆流行度加权与 `TruncatedSVD(n_components=256)` 分解与 L2 归一化，产物单独导出为 `music_cf_v2_int8.bin`，在服务端作为独立召回通道与多模态音频向量互补。

---

## 3. 严格防泄露离线评测基准（源自 [eval_report_v2.json](benchmarks/eval_report_v2.json)）

评测集在训练前已完成**歌单级**与**歌手/曲目级（零样本冷启动 `cold_test`）**严格切分。第 18 轮取得最佳综合验证分 `0.09602`：

### 3.1 同池常规歌单补全（`3,395` 组未见歌单，162k 候选池）

| 方案 | `Recall@20` | `Recall@50` | `NDCG@20` | `HitRate@20` |
|---|---:|---:|---:|---:|
| Route 1 纯歌单协同过滤 (`SVD-256`) | `5.69%` | `7.95%` | `0.0520` | `20.53%` |
| 未训练原始 BGE 文本基线 | `7.08%` | `9.44%` | `0.0656` | `21.77%` |
| 本模型 纯 30s 音频 (`z_audio`) | `2.27%` | `4.70%` | `0.0173` | `11.93%` |
| **本模型 纯内容直出 (`z_content`)** | **`9.36%`** | **`13.53%`** | **`0.0837`** | `27.86%` |
| **本模型 多模态融合 (`z_fused`)** | `8.74%` | `13.04%` | `0.0766` | **`28.45%`** |

### 3.2 严格零样本冷启动与纯音频 74 维标签探测（`1,861` 组完全未训练新歌）

| 评测维度 | 基线表现 | v2 模型表现 |
|---|---|---|
| 162k 全库盲挑冷启动新歌 | `Route 1 CF`: `R@20 = 0.00%` / `BGE`: `0.64%` | **`z_audio` `R@20 = 2.13%`, `z_fused` `R@50 = 5.78%`** |
| 9.6k 冷启动新歌子池 | `Route 1 CF`: `R@20 = 0.18%` / `BGE`: `4.98%` | **`z_audio` `R@20 = 15.03%`, `z_fused` `R@20 = 16.74%` (`R@50 = 26.78%`)** |
| 纯 30s 音频线性探针（62 有效标签） | Raw VGGish `AUC = 0.7063` (`mAP = 0.2461`) | **`z_audio` `AUC = 0.7620` (`mAP = 0.2928`)**，其中语种 `0.838`、曲风 `0.810` |

### 3.3 34.4 万扩展华语全池 & 混合召回 & 外部歌单盲测

- **全量 343,890 首候选池（`3,395` 组）**：`z_fused` `Recall@20 = 8.70%`；**无泄露混合（`Route 1 + Route 2`）** 进一步提升至 **`Recall@20 = 8.95%`、`NDCG@20 = 0.0841`、`HitRate@20 = 29.90%`**。
- **外部真实华语歌单盲测（`sp2025_zh_test`, `n=18`）**：`z_fused` `Recall@20 = 20.35%`、`Recall@50 = 35.77%`、`NDCG@20 = 0.2870`（较同池纯 CF `14.18%` 提升 **+43.5%**）。
- **FP16 vs Int8 量化一致性**：全库 `343,890` 首歌曲平均余弦误差仅为 **`2.89e-5`**，`Recall@20` 为 `0.08705` vs `0.08724`（绝对差异 **`0.019%`**）。

更多定性推荐对照案例可查看 [docs/benchmarks/qualitative_samples_v2.md](benchmarks/qualitative_samples_v2.md)。

---

## 4. `MAUD01` 二进制向量格式与零堆内存流式检索

### 4.1 文件布局（[export_index.py](../training/colab/export_index.py) & [vector_index.go](../internal/catalog/vector_index.go)）

```text
Offset  Size      Type        Field
0       8 B       char[8]     magic = "MAUD01\x00\x00"
8       4 B       uint32      version = 1
12      4 B       uint32      num_songs (N = 343,890)
16      4 B       uint32      dim (D = 256)
20      4 B       uint32      dtype (1 = FP16 [N*D*2 B], 2 = scale float32 [N*4 B] + int8 [N*D B])
```

- 每个 `music_*_v2_int8.bin` 文件大小约 **`85.27 MiB`**（`343890 × (4 + 256) + 24` 字节）。

### 4.2 Go 服务端内存压缩架构（~10×–14× 内存降幅）

早期全量常驻 Go 堆时整机常驻内存约 `1.59 GiB`。通过两项核心重构，在无损召回质量与无锁并发安全的前提下将在线内存降至 **~53–81 MiB RSS**：

1. **无指针紧凑曲库 Arena（[catalog.go](../internal/catalog/catalog.go)）**：
   - 将 `343,890` 首歌流式解码为定长 40 字节无指针结构体 `[]compactSong` + 连续 UTF-8 字符串 Arena（`nameBlob` / `artistBlob`）+ 排序后连续 `(FNV-64a hash, rowIdx)` 二分查找表 + 紧凑 `[]int32` 艺人/标签/语种倒排切片。Go GC 完全跳过曲库主体指针扫描。
2. **磁盘流式 `pread` Int8 向量索引（[vector_index.go](../internal/catalog/vector_index.go)）**：
   - 启动时按 4096 行分块一次性预扫所有行的真实 L2 模长，将反量化乘子直接折叠进每行 `Scales []float32` 并建立 `1-bit` `hasVecBits []uint64` 位图。
   - **仅保留约 `1.4 MiB`/索引在内存中**，检索与精排/MMR 阶段通过 `sync.Pool` 复用的 `128 KiB`（`512 × 256`）分块缓冲区 + 无锁 `os.File.ReadAt`（POSIX `pread`）+ 8 路展开的 `int8` 点积直接流式读取 OS 页缓存，配合启动后 `GOGC=35` 调优：
     - 启动耗时：`~4.5s` ｜ 闲置 RSS：**`~53–54 MiB`** ｜ 并发请求后 RSS：**`~79 MiB`**。

---

## 5. 在线四阶段流水线与防重复机制

默认流水线定义于 [configs/pipelines_v2.json](../configs/pipelines_v2.json)，统一接入 **14 天历史防重** 与 **多场景切换**：

1. **Stage 1 · 用户画像 `profile_builder`**：合并收藏（1.0x）、`recent_plays`（1.8x）、持久化 `like`（+1.4x）/ `play_complete`（+0.6x）与负反馈（`dislike` / `skip` / `dislike_artist`），构建基于权重与随机扰动的 **球面 K-Means++ 多兴趣中心**（防止同时听摇滚、民谣、说唱时中心被平均串味），并对 `dislike` 方向施加负向量排斥，同时预构 O(1) `excludeBits` 排除位图。
2. **Stage 2 · 多路并发召回 `parallel`**：
   - `recall_vector (audio)`：多兴趣中心跨 34.4 万首曲库并行扫描声学-语义超球面；
   - `recall_vector (cf)`：歌单共现 SVD-256 协同过滤向量并行召回；
   - `recall_vector (audio discovery)`：限定低至中热度区间的高相似掘新通道；
   - `recall_graph`：基于同歌手与相似标签倒排图的协同补全。
3. **Stage 3 · 多特征精排 `rank_multifeature`**：线性融合声学相似度、CF 相似度、多路共识命中数、对数饱和流行度、语种与标签匹配度、负反馈排斥与扰动项，生成结构化 `score_breakdown` 与中文可解释 `reason`。
4. **Stage 4 · MMR 重排 `rerank_mmr`**：滑动窗口 Maximal Marginal Relevance 控制歌单语义多样性，严格限制滑窗内同艺人间隔与全局上限，并按场景比例（如日常流 `15%`、雷达 `30%`）均匀插入高契合度探索槽位。

### 刷新模式 vs 日推模式

- **`music`（`refresh` 模式）**：通过请求次数/时间戳派生可控 Gumbel-Top-K 扰动，并将每次返回的歌曲写入 `history.jsonl`，连续刷新多轮均保持新歌流与 14 天内不重复。
- **`music_daily`（`daily` 模式）**：以 `SHA256(user_id + scene + YYYY-MM-DD)` 作为确定性随机种子，并调用 `GetHistoryExcludingDate` 忽略当日记录——**同一自然日内反复调用 100% 一致，次日零点自动整体换新且跨 14 天不重样**。
