# 多模态音乐推荐模型训练与导出流水线（`training/`）

本目录收录了 v1 与 v2 两代本地多模态音乐推荐模型在 Colab GPU 上的完整数据清洗、训练、严格防泄露评测与二进制量化导出脚本，以及新歌零样本编码工具。

## 目录结构

### `colab/`（Colab L4 / T4 训练与导出脚本）

| 脚本 | 代际 | 作用 |
|---|---|---|
| `prepare_v2_zh.py` | v2 | 融合 `S16k` + `emo163` + `LIN3046` + `Spotify 2025` + `Spotify-Huge` 五源数据，完成同人/DJ/翻唱/伴奏清洗、繁简归一与歌词/元数据 BGE 编码，产出 `343,890` 首净曲库与 `2,384,166` 条去重歌单共现边（其中纯净华语 `230,589` 首） |
| `model_v2.py` | v2 | `MusicUnifiedRecNetV2`（`30,777,061` 参数）：2D Log-Mel ResNet-SE（`MelBackboneV2`）+ 3 层 VGGish Transformer（`VGGishTemporalBranchV2`）+ 内容与艺人编码器（`ContentEncoderV2`）+ 门控融合（`fuse_modalities`） |
| `train_v2_zh.py` | v2 | 联合优化对称歌单共现 InfoNCE（含同批假阴性屏蔽）、音频↔内容双向对齐 `align_loss_bidirectional` 与 86 维标签加权 BCE |
| `eval_v2_zh.py` | v2 | 严格隔离冷启动/跨歌单/外部华语歌单 `sp2025_zh_test` 盲测与 Route 1（SVD-256）+ Route 2 混合评测 |
| `export_v2_zh.py` | v2 | 校验 FP16 与 Int8 量化余弦精度（平均余弦误差 `2.89e-5`、`Recall@20` 差 `0.00019`），导出 `music_catalog_v2.json.gz`、`music_audio_v2_int8.bin`、`music_cf_v2_int8.bin` 与 `best_model_v2_fp16.pt` |
| `run_pipeline_v2.sh` | v2 | v2 四步一键流水线入口 |
| `prepare_s16k.py` / `model.py` / `train_audio_rec.py` / `eval_audio_rec.py` / `export_index.py` / `run_pipeline.sh` | v1 | 初代 `S16k`（`162,728` 首、`10,783,287` 参数 `MusicAudioRecNet`）训练与 `MAUD01` 二进制索引格式读写库 |

### `tools/`（线下编码与演示工具）

| 脚本 | 作用 |
|---|---|
| `encode_new_song.py` | 使用训练好的音频权重对库外任意本地音频或 iTunes 30s 试听预览（中间 30s Log-Mel `(64, 469)`）在 CPU 上做零样本编码并在 `MAUD01` Int8/FP16 索引中近邻检索（需 PyTorch + `librosa`） |
| `demo_recommend.py` | 不依赖 Go 服务的轻量 Python 控制台近邻检索与相似度对比脚本 |

## 复现方式与算力参考

1. **Colab 硬件与依赖**：在 Colab L4 GPU（`24 GB` 显存）上安装 `opencc-python-reimplemented` 等依赖后执行：
   ```bash
   bash colab/run_pipeline_v2.sh
   ```
2. **训练成本**：v2 全流程训练 18 轮取得最佳综合验证分（约耗费 `10.52 CU`）；v1 在 T4 上约耗费 `8.92 CU`。
3. **接入 Go 服务端**：训练与评测细节详见 [docs/model_training_and_architecture.md](../docs/model_training_and_architecture.md)。预构建权重已托管于 GitHub Release `v2.0.0-models`，可直接运行仓库根目录 `./scripts/download_models.sh` 下载启用。
