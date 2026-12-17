package nodes

import (
	"encoding/json"
	"fmt"
	"strings"

	"recommend_engine/internal/logger"
	"recommend_engine/internal/model"
	"recommend_engine/internal/profile"
	"recommend_engine/internal/workflow"
	"recommend_engine/pkg/llm"
)

type LLMRecallNode struct {
	name        string
	llmClient   llm.Client
	count       int
	variant     string  // 召回视角提示，用于差异化多路召回
	temperature float64 // 采样温度，<=0 表示不显式设置（沿用服务端默认）
}

// NewLLMRecallNode 创建一个新的 LLMRecallNode
// client 由外部注入；variant/temperature 用于让多路召回产生差异化结果
func NewLLMRecallNode(name string, client llm.Client, count int, variant string, temperature float64) *LLMRecallNode {
	return &LLMRecallNode{
		name:        name,
		llmClient:   client,
		count:       count,
		variant:     variant,
		temperature: temperature,
	}
}

func (n *LLMRecallNode) Name() string { return n.name }
func (n *LLMRecallNode) Type() string { return "recall" }

func (n *LLMRecallNode) Execute(ctx *workflow.Context) error {
	favorites := ctx.User.Favorites
	count := n.count
	if count <= 0 {
		count = 20
	}

	// 构造 Prompt：有收藏走个性化召回；无收藏走热门兜底，避免冷启动用户拿到空结果
	var prompt string
	if len(favorites) == 0 {
		prompt = fmt.Sprintf(`请推荐 %d 首当下广受欢迎、传唱度高、真实存在且已发行的歌曲。%s
**严禁捏造不存在的歌名，必须是真实歌手演唱的作品**。
必须严格输出为 JSON 字符串列表格式，例如 ["歌曲A", "歌曲B"]。
不要包含任何解释、Markdown 格式标记或额外的文本。`, count, n.variantHint())
		ctx.AddLog(fmt.Sprintf("User has no favorites, %s falls back to popular recall", n.name))
	} else {
		prompt = fmt.Sprintf(`用户喜欢以下音乐：%s。
请推荐 %d 首风格相似的、真实存在的、已发行的歌曲。%s
**严禁捏造不存在的歌名，必须是真实歌手演唱的作品**。
必须严格输出为 JSON 字符串列表格式，例如 ["歌曲A", "歌曲B"]。
不要包含任何解释、Markdown 格式标记或额外的文本。
确保歌曲名称准确。`, strings.Join(favorites, "、"), count, n.variantHint())
	}

	messages := []llm.Message{
		{Role: "system", Content: "你是一个专业的音乐推荐引擎。"},
		{Role: "user", Content: prompt},
	}

	logger.Debug("[LLM Request] Node: %s, Prompt: %s", n.name, prompt)

	// 组装调用选项：按需覆盖采样温度，实现多路召回差异化
	var opts []llm.Option
	if n.temperature > 0 {
		opts = append(opts, llm.WithTemperature(n.temperature))
	}

	// 调用 LLM
	respContent, err := n.llmClient.Chat(ctx.Ctx, messages, opts...)
	if err != nil {
		return fmt.Errorf("llm chat failed: %w", err)
	}

	logger.Debug("[LLM Response] Node: %s, Content: %s", n.name, respContent)

	// 尝试清洗和解析 JSON
	cleanedResp := cleanJSON(respContent)

	// 解析结果
	var songNames []string
	if err := json.Unmarshal([]byte(cleanedResp), &songNames); err != nil {
		// 记录详细错误日志，包括原始响应
		errMsg := fmt.Sprintf("Failed to parse LLM response: %s. Raw content: [%s]", err, respContent)
		ctx.AddLog(errMsg)
		return fmt.Errorf("failed to parse llm response: %w", err)
	}

	// 转换为 Items；按 LLM 返回顺序赋相关性分（越靠前越相关），供下游精排使用
	prof, _ := ctx.Profile.(*profile.UserProfile)
	total := len(songNames)
	var items []*model.Item
	for i, name := range songNames {
		// 清理歌名中的书名号
		name = cleanSongName(name)
		if name == "" {
			continue
		}

		item := &model.Item{
			ID:     name, // 简单起见 ID 使用 name
			Name:   name,
			Score:  float64(total - i), // 位置分：保留 LLM 给出的相关性顺序
			Source: n.name,             // 使用节点名作为来源标记 (e.g., llm_gpt4)
		}
		if prof != nil && prof.Catalog != nil {
			if row, ok := prof.Catalog.ResolveSong(name, false); ok && row >= 0 && row < prof.Catalog.Len() {
				s := prof.Catalog.SongView(row)
				item.ID = s.Name
				item.Name = s.Name
				item.MetaData = map[string]interface{}{
					"row_idx":      row,
					"song_id":      s.ID,
					"artist":       s.Artist,
					"language":     s.Language,
					"n_playlists":  s.NPlaylists,
					"top_tags":     s.TopTags,
					"is_discovery": false,
				}
			}
		}
		items = append(items, item)
	}

	// 写入 Context
	ctx.SetRecallResult(n.name, items)
	ctx.AddLog(fmt.Sprintf("LLM Recall (%s) returned %d items", n.name, len(items)))

	return nil
}

// variantHint 把配置的召回视角转成附加到 Prompt 的中文指令；为空时返回空串。
func (n *LLMRecallNode) variantHint() string {
	if strings.TrimSpace(n.variant) == "" {
		return ""
	}
	return "\n额外偏好：" + n.variant
}

// cleanJSON 尝试从文本中提取并清理 JSON 数组
func cleanJSON(content string) string {
	content = strings.TrimSpace(content)

	// 1. 移除 Markdown 代码块标记
	content = strings.TrimPrefix(content, "```json")
	content = strings.TrimPrefix(content, "```")
	content = strings.TrimSuffix(content, "```")
	content = strings.TrimSpace(content)

	// 2. 如果包含 '[' 和 ']'，尝试提取中间的部分
	start := strings.Index(content, "[")
	end := strings.LastIndex(content, "]")
	if start != -1 && end != -1 && end > start {
		content = content[start : end+1]
	}

	return content
}

// cleanSongName 去除歌名中的书名号和多余空白
func cleanSongName(name string) string {
	name = strings.ReplaceAll(name, "《", "")
	name = strings.ReplaceAll(name, "》", "")
	return strings.TrimSpace(name)
}
