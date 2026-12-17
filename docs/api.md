# 接口文档 (API Documentation)

本系统提供基于 HTTP 的四阶段多模态推荐与实时反馈服务。所有 `/api/v1/*` 接口均使用 Bearer Token 鉴权（Token 定义在 `configs/users.yaml`）；`/healthz` 与 `/playground` 为公开访问端点。

## 基础信息

- **Base URL**: `http://localhost:8080/api/v1`
- **Web 调试台**: `http://localhost:8080/playground`
- **健康检查**: `GET http://localhost:8080/healthz`
- **Authorization Header**: `Authorization: Bearer sk-token-alice`

---

## 1. 场景列表 `GET /api/v1/scenes`

返回当前激活配置中可用的所有推荐场景标识与说明。默认 `configs/pipelines_v2.json` 包含：
- `music`: 默认刷新流（每次请求换一批，14 天防重）。
- `music_daily`: 网易云风每日推荐（当天幂等固定，次日零点换新，14 天跨日防重）。
- `music_radar`: 私人探索雷达（30% 高潜宝藏单曲探索位）。
- `music_similar`: 相似歌曲电台（弱化热门偏向，强化声学与共现贴合）。

---

## 2. 推荐接口 `POST /api/v1/recommend/:scene`

### Query 参数

| 参数 | 类型 | 说明 |
| :--- | :--- | :--- |
| `async` | boolean | 为 `true` 时走异步任务，立即返回 `202 Accepted` 与 `task_id`。 |
| `debug` | boolean | 为 `true` 时响应中附加 `debug` 对象（包含各阶段耗时 `timings_ms`、命中种子数、过滤数与执行轨迹）。 |

### Request Body（所有字段均可选）

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `favorites` | `[]string` | 用户收藏歌曲（推荐 `"歌名 - 歌手"`，也支持纯歌名、`《歌名》` 等格式）。留空按冷启动处理。 |
| `recent_plays` | `[]string` | 近期收听/单曲循环曲目，画像构筑时赋予 **1.8x** 高权重。 |
| `dislikes` | `[]string` | 请求级不想听歌曲列表（排除并触发音频向量排斥）。 |
| `dislike_artists` | `[]string` | 请求级屏蔽艺人列表。 |
| `mode` | string | 可选覆盖：`refresh` / `daily` / `deterministic`。 |
| `count` | int | 可选返回首数覆盖（`1..100`）。 |
| `explore_ratio` | float64 | 可选探索槽位比例（`0.0..0.5`）。 |
| `popularity_bias` | float64 | 热度偏好调节（`-1.0` 偏小众掘新 到 `+1.0` 偏高口碑大热门）。 |
| `language_filter` | `[]string` | 可选语种白名单（如 `["zh"]` 或 `["zh", "en"]`）。 |
| `seed` | string | `mode="deterministic"` 时的确定性种子字符串。 |
| `date` | string | 可选 `YYYY-MM-DD`，用于测试 `music_daily` 跨日轮换行为。 |
| `skip_history_save` | bool | 为 `true` 时不把本次返回结果写入曝光历史。 |

### 同步响应示例

```json
{
  "scene": "music",
  "latency_ms": 124,
  "items": [
    {
      "id": "水星记",
      "name": "水星记",
      "score": 99.7,
      "source": "audio_recall_balanced",
      "meta_data": {
        "song_id": 123456,
        "artist": "郭顶",
        "language": "zh",
        "n_playlists": 105,
        "top_tags": ["华语", "流行", "伤感"],
        "audio_sim": 0.912,
        "cf_sim": 0.884,
        "best_seed": "在你的身边",
        "slot_type": "main",
        "reason": "与你收藏的《在你的身边》高度契合 · 多路共识推荐",
        "score_breakdown": {
          "audio": 32.8,
          "cf": 24.8,
          "consensus": 14.0,
          "popularity": 11.7,
          "tag": 4.2,
          "lang": 5.8,
          "dislike_penalty": 0,
          "freshness": 1.9
        }
      }
    }
  ]
}
```

### 异步查询 `GET /api/v1/recommend/result/:task_id`
保持返回 `pending` / `processing` / `completed` / `failed` 状态格式兼容。

---

## 3. 实时反馈与画像管理接口

### 3.1 提交反馈 `POST /api/v1/feedback`
```json
{
  "song_name": "水星记",
  "artist": "郭顶",
  "action": "dislike"
}
```
支持动作 `action`：
- `like`: 收藏/红心（立即作为 1.6x 正向种子，并覆盖同一首歌此前的 `dislike`/`skip`）
- `play_complete`: 完整听完（1.5x 正向权重）
- `skip`: 跳过（加入近期排除）
- `dislike`: 不喜欢（永久排除并参与音频聚类向量排斥）
- `dislike_artist`: 屏蔽该歌手（全召回与精排阶段全局屏蔽）

### 3.2 查看用户画像摘要 `GET /api/v1/profile?scene=music`
返回持久化 `feedback` 统计与对应场景 `recent_history_len`。

### 3.3 清空历史 / 反馈
- `DELETE /api/v1/history?scene=music`（省略 `scene` 则清空该用户全部场景历史）
- `DELETE /api/v1/feedback`

---

## 4. 曲库搜索 `GET /api/v1/catalog/search?q=周杰伦&limit=10`
按热度与匹配度检索当前 34 万净曲库中的歌曲与艺人，用于前端或测试工具选取种子歌曲。
