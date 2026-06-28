# 完成的任务

- [x] 1. 项目初始化与基础组件
  - [x] 1.1 初始化 Go Module 和目录结构
  - [x] 1.2 定义核心数据模型
  - [x] 1.3 实现静态用户提供者 (StaticUserProvider)
  - [x] 1.4 实现文件历史存储 (FileHistoryStore)

- [x] 2. 工作流引擎核心 (Workflow Core)
  - [x] 2.1 定义 WorkflowContext 和 Node 接口
  - [x] 2.2 实现并行节点 (ParallelNode)
  - [x] 2.3 实现管道引擎 (PipelineEngine)

- [x] 3. 业务节点实现 (Strategy Nodes)
  - [x] 3.1 封装 LLM Client
  - [x] 3.2 实现 LLM 召回节点 (LLMRecallNode)
  - [x] 3.3 实现历史去重节点 (HistoryFilterNode)
  - [x] 3.4 实现简单排序节点 (SimpleRankNode)

- [x] 4. 配置与入口集成
  - [x] 4.1 实现配置加载器
  - [x] 4.2 实现 CLI 入口

- [x] 8. 推荐质量优化（去重 / 共识 / 差异化召回 / 相关性排序 / 冷启动）
  - [x] 8.1 召回合并去重 + 多路共识加权（workflow/context.go）
  - [x] 8.2 修复 LLM Client 的 Option/temperature 机制（pkg/llm/openai.go）
  - [x] 8.3 差异化多路召回：recall_llm 支持 variant/temperature，pipeline 配置四路差异化
  - [x] 8.4 召回赋相关性分，rank_simple 改为 order: desc
  - [x] 8.5 理顺 favorites：保留 filter_favorites，移除并修复 rank_mix_favorites
  - [x] 8.6 冷启动兜底（空收藏走热门 Prompt）+ favorites 入参放宽为可选
  - [x] 8.7 端到端验证：真实 doubao 召回，结果零重复、按相关性降序、连续请求不重复
