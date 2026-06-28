# LLM Recommendation Engine

这是一个基于大语言模型（LLM）的通用推荐引擎框架，目前实现了音乐推荐场景。系统采用 **Pipeline** 架构，支持差异化多路并发召回、召回去重与多路共识加权、历史去重、收藏过滤和相关性排序。

## 功能特性

*   **差异化多路并发召回**: 支持配置多个 LLM 节点并发执行；每路可通过 `variant`（召回视角）与 `temperature`（采样温度）差异化，兼顾响应速度与结果多样性。
*   **召回去重与共识加权**: 多路召回结果在合并时按歌曲去重；被多路同时命中的歌曲会累加分数作为「共识」信号，排序更靠前。
*   **Pipeline 编排**: 通过 `pipelines.json` 灵活定义推荐流程（召回 -> 去重 -> 过滤 -> 排序）。
*   **动态上下文**: 支持通过 HTTP POST 请求动态传入用户收藏列表 (`favorites`) 作为推荐种子。
*   **智能过滤**:
    *   **历史去重**: 自动记录推荐历史，按 `lookback_days`（默认 1 天）过滤近期已推荐过的歌曲；历史记录默认保留 7 天后清理。
    *   **收藏过滤**: 自动过滤用户已收藏的歌曲。
*   **相关性排序**: 召回结果按 LLM 给出的相关性顺序赋分，最终按分数降序输出（`rank_simple` 的 `order: desc`）。
*   **可选混排**: 内置 `rank_mix_favorites` 节点可随机回捞少量收藏混入结果（默认不在 `music` 流程启用，以免与收藏过滤冲突）。
*   **冷启动兜底**: `favorites` 为可选字段；当请求未携带收藏（空数组或空 body）时，召回节点自动改用「热门兜底」Prompt 召回热门歌曲，避免返回空结果。
*   **中文优化**: 针对中文歌曲进行了 Prompt 和解析清洗优化，去除书名号。

## 快速开始

### 1. 配置

确保 `configs/` 目录下有以下配置文件：

*   `configs/users.yaml`: 定义用户和 Token（用于鉴权）。
*   `configs/llm.yaml`: 定义 LLM 的 Endpoint 和 API Key，可以参考 `configs/demo_llm.yaml` 格式。
*   `configs/pipelines.json`: 定义推荐流程。

### 2. 运行

```bash
# 直接运行
go run ./cmd/recommend

# 或者编译运行
go build -o recommend-server ./cmd/recommend
./recommend-server
```

服务默认启动在 `:8080` 端口。

如果需要查看详细的调试日志（包含 Workflow 执行轨迹和 LLM 请求/响应），可以开启 Debug 模式：

```bash
# 方式 1: 命令行参数
go run ./cmd/recommend -debug

# 方式 2: 修改配置文件 configs/server.yaml
# server:
#   debug: true
```

### 3. 测试

使用 `test/run.sh` 脚本进行自动化集成测试：

```bash
./test/run.sh
```

或者手动发送请求：

```bash
curl -X POST -H "Authorization: Bearer sk-token-alice" \
     -H "Content-Type: application/json" \
     -d '{
           "favorites": ["写给黄淮", "可能否", "童话镇"]
         }' \
     "http://localhost:8080/api/v1/recommend/music"
```

## 目录结构

*   `cmd/`: 程序入口。
*   `internal/`: 核心业务逻辑。
    *   `workflow/`: Pipeline 引擎核心。
    *   `nodes/`: 具体的业务节点实现 (LLMRecall, Filter, Rank)。
    *   `server/`: HTTP Server 实现。
*   `pkg/`: 通用工具库 (LLM Client)。
*   `configs/`: 配置文件。
*   `test/`: 测试脚本和数据。

