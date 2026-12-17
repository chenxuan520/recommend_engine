package workflow

import (
	"context"
	"fmt"
	"sync"

	"recommend_engine/internal/logger"
	"recommend_engine/internal/model"
)

// Context 承载推荐流程的所有状态信息
// 它是并发安全的，支持多路召回并行写入
type Context struct {
	Ctx     context.Context
	UserID  string
	User    *model.User
	Scene   string
	Options model.RecommendOptions
	Config  map[string]interface{}
	Profile interface{}

	// 数据流转区 (需要锁保护)
	mu            sync.RWMutex
	Candidates    []*model.Item                   // 当前的主候选集
	RecallResults map[string][]*model.Item        // 各路召回的原始结果 key: source_name
	recallOrder   []string                        // RecallResults 插入顺序（保证并行合并确定性）
	TraceLog      []string                        // 执行日志
	StageTimings  map[string]int64                // 各阶段耗时 (ms)
	Extra         map[string]interface{}          // 流程级元数据（给 debug/UI 展示）
	seen          map[string]*model.Item          // 召回去重索引
	itemChannels  map[*model.Item]map[string]float64 // 记录每个候选来自哪些召回通道及得分
}

// NewContext 创建一个新的工作流上下文
func NewContext(ctx context.Context, userID string, user *model.User) *Context {
	return &Context{
		Ctx:           ctx,
		UserID:        userID,
		User:          user,
		Config:        make(map[string]interface{}),
		RecallResults: make(map[string][]*model.Item),
		Candidates:    make([]*model.Item, 0),
		TraceLog:      make([]string, 0),
		StageTimings:  make(map[string]int64),
		Extra:         make(map[string]interface{}),
		seen:          make(map[string]*model.Item),
		itemChannels:  make(map[*model.Item]map[string]float64),
	}
}

// ForkForParallel creates an isolated child Context for deterministic concurrent execution in ParallelNode.
func (c *Context) ForkForParallel() *Context {
	c.mu.RLock()
	cfgCopy := make(map[string]interface{}, len(c.Config))
	for k, v := range c.Config {
		cfgCopy[k] = v
	}
	c.mu.RUnlock()

	return &Context{
		Ctx:           c.Ctx,
		UserID:        c.UserID,
		User:          c.User,
		Scene:         c.Scene,
		Options:       c.Options,
		Config:        cfgCopy,
		Profile:       c.Profile,
		RecallResults: make(map[string][]*model.Item),
		Candidates:    make([]*model.Item, 0),
		TraceLog:      make([]string, 0),
		StageTimings:  make(map[string]int64),
		Extra:         make(map[string]interface{}),
		seen:          make(map[string]*model.Item),
		itemChannels:  make(map[*model.Item]map[string]float64),
	}
}

// MergeParallelChild merges a completed child Context into c in deterministic child order.
func (c *Context) MergeParallelChild(child *Context) {
	if child == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	child.mu.RLock()
	defer child.mu.RUnlock()

	c.TraceLog = append(c.TraceLog, child.TraceLog...)
	for k, v := range child.StageTimings {
		c.StageTimings[k] = v
	}
	for k, v := range child.Extra {
		c.Extra[k] = v
	}
	for _, src := range child.recallOrder {
		if items, ok := child.RecallResults[src]; ok {
			if _, exists := c.RecallResults[src]; !exists {
				c.recallOrder = append(c.recallOrder, src)
			}
			c.RecallResults[src] = items
		}
	}
	for _, item := range child.Candidates {
		c.addItemLockedWithChannels(item, child.itemChannels[item])
	}
}

// AppendChildLogs appends only trace logs from a child Context (e.g. when a parallel child failed).
func (c *Context) AppendChildLogs(child *Context) {
	if child == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	child.mu.RLock()
	defer child.mu.RUnlock()
	c.TraceLog = append(c.TraceLog, child.TraceLog...)
}

// ChannelScores returns a copy of per-channel recall scores recorded for item, or nil if none.
func (c *Context) ChannelScores(item *model.Item) map[string]float64 {
	if item == nil {
		return nil
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	ch := c.itemChannels[item]
	if len(ch) == 0 {
		return nil
	}
	out := make(map[string]float64, len(ch))
	for k, v := range ch {
		out[k] = v
	}
	return out
}

func songIDFromMeta(meta map[string]interface{}) (int64, bool) {
	if meta == nil {
		return 0, false
	}
	switch v := meta["song_id"].(type) {
	case int64:
		if v != 0 {
			return v, true
		}
	case int:
		if v != 0 {
			return int64(v), true
		}
	case float64:
		if v != 0 {
			return int64(v), true
		}
	}
	return 0, false
}

// itemKey 返回用于多路去重的唯一键：优先 song_id，次选 ID，最后退回 Name
func itemKey(item *model.Item) string {
	if sid, ok := songIDFromMeta(item.MetaData); ok {
		return fmt.Sprintf("sid:%d", sid)
	}
	if item.ID != "" {
		return item.ID
	}
	return item.Name
}

func toIntMeta(v interface{}) (int64, bool) {
	switch x := v.(type) {
	case int:
		return int64(x), true
	case int64:
		return x, true
	case float64:
		return int64(x), true
	}
	return 0, false
}

func toFloatMeta(v interface{}) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case float32:
		return float64(x), true
	case int:
		return float64(x), true
	case int64:
		return float64(x), true
	}
	return 0, false
}

func mergeMetaField(dst, src map[string]interface{}, key string) {
	v, ok := src[key]
	if !ok || v == nil {
		return
	}
	cur, exists := dst[key]

	switch key {
	case "row_idx":
		srcInt, okSrc := toIntMeta(v)
		if !okSrc || srcInt < 0 {
			return
		}
		if !exists || cur == nil {
			dst[key] = v
			return
		}
		if curInt, okCur := toIntMeta(cur); !okCur || curInt < 0 {
			dst[key] = v
		}
		return

	case "audio_sim", "cf_sim":
		srcF, okSrc := toFloatMeta(v)
		if !okSrc {
			return
		}
		if !exists || cur == nil {
			dst[key] = v
			return
		}
		if curF, okCur := toFloatMeta(cur); !okCur || srcF > curF {
			dst[key] = v
		}
		return
	}

	switch sv := v.(type) {
	case string:
		if sv == "" {
			return
		}
		if !exists || cur == nil {
			dst[key] = sv
			return
		}
		if cs, okCur := cur.(string); !okCur || cs == "" {
			dst[key] = sv
		}
	case []string:
		if len(sv) == 0 {
			return
		}
		if !exists || cur == nil {
			dst[key] = sv
			return
		}
		if curTags, okCur := cur.([]string); !okCur || len(curTags) == 0 {
			dst[key] = sv
		}
	case int, int64, float64, float32:
		srcF, okSrc := toFloatMeta(v)
		if !okSrc || srcF <= 0 {
			return
		}
		if !exists || cur == nil {
			dst[key] = v
			return
		}
		if curF, okCur := toFloatMeta(cur); !okCur || curF <= 0 {
			dst[key] = v
		}
	default:
		if !exists || cur == nil {
			dst[key] = v
		}
	}
}

func mergeMetaData(existing *model.Item, incoming *model.Item) {
	if existing.MetaData == nil && incoming.MetaData == nil {
		return
	}
	if incoming.MetaData == nil {
		return
	}
	if existing.MetaData == nil {
		existing.MetaData = make(map[string]interface{})
	}
	for _, k := range []string{
		"row_idx", "song_id", "artist", "language", "n_playlists",
		"top_tags", "audio_sim", "cf_sim", "best_seed", "graph_signal", "best_seed_artist",
	} {
		mergeMetaField(existing.MetaData, incoming.MetaData, k)
	}
	// If any non-discovery channel also recalled this track, treat it as mainstream-backed rather than pure discovery.
	if discIn, ok := incoming.MetaData["is_discovery"].(bool); ok {
		if discCur, hasCur := existing.MetaData["is_discovery"].(bool); hasCur {
			existing.MetaData["is_discovery"] = discCur && discIn
		} else {
			existing.MetaData["is_discovery"] = discIn
		}
	}
}

func (c *Context) recordItemChannelsLocked(target, sourceItem *model.Item, incomingChannels map[string]float64) {
	if c.itemChannels == nil {
		c.itemChannels = make(map[*model.Item]map[string]float64)
	}
	chMap := c.itemChannels[target]
	if chMap == nil {
		chMap = make(map[string]float64)
		c.itemChannels[target] = chMap
	}
	if sourceItem.Source != "" {
		if prev, exists := chMap[sourceItem.Source]; !exists || sourceItem.Score > prev {
			chMap[sourceItem.Source] = sourceItem.Score
		}
	}
	for src, sc := range incomingChannels {
		if src == "" {
			continue
		}
		if prev, exists := chMap[src]; !exists || sc > prev {
			chMap[src] = sc
		}
	}
}

// addItemLocked 在已持锁前提下加入单个候选并合并多路共识信号。
func (c *Context) addItemLocked(item *model.Item) {
	c.addItemLockedWithChannels(item, nil)
}

func (c *Context) addItemLockedWithChannels(item *model.Item, incomingChannels map[string]float64) {
	if item == nil {
		return
	}
	key := itemKey(item)
	if key == "" {
		return
	}
	if existing, ok := c.seen[key]; ok {
		existing.Score += item.Score
		mergeMetaData(existing, item)
		c.recordItemChannelsLocked(existing, item, incomingChannels)
		return
	}
	if item.Source != "" || len(incomingChannels) > 0 {
		c.recordItemChannelsLocked(item, item, incomingChannels)
	}
	c.seen[key] = item
	c.Candidates = append(c.Candidates, item)
}

// AddCandidates 向候选集中添加项目 (线程安全，自动去重 + 共识加权)
func (c *Context) AddCandidates(items []*model.Item) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, item := range items {
		c.addItemLocked(item)
	}
}

// SetRecallResult 记录特定召回源的结果 (线程安全)
func (c *Context) SetRecallResult(source string, items []*model.Item) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, exists := c.RecallResults[source]; !exists {
		c.recallOrder = append(c.recallOrder, source)
	}
	c.RecallResults[source] = items
	for _, item := range items {
		c.addItemLocked(item)
	}
}

// GetCandidates 获取当前候选集的副本 (线程安全)
func (c *Context) GetCandidates() []*model.Item {
	c.mu.RLock()
	defer c.mu.RUnlock()
	result := make([]*model.Item, len(c.Candidates))
	copy(result, c.Candidates)
	return result
}

// UpdateCandidates 更新整个候选集 (线程安全)
func (c *Context) UpdateCandidates(items []*model.Item) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.Candidates = items
}

// SetStageTiming 记录单节点执行耗时 (ms)
func (c *Context) SetStageTiming(name string, ms int64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.StageTimings[name] = ms
}

// SetExtra 存储流程额外信息（如命中种子数、过滤数）
func (c *Context) SetExtra(key string, val interface{}) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.Extra[key] = val
}

// SnapshotDebug 返回并发安全的调试快照（耗时与日志）
func (c *Context) SnapshotDebug() (map[string]int64, []string, map[string]interface{}) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	timings := make(map[string]int64, len(c.StageTimings))
	for k, v := range c.StageTimings {
		timings[k] = v
	}
	logs := make([]string, len(c.TraceLog))
	copy(logs, c.TraceLog)
	extra := make(map[string]interface{}, len(c.Extra))
	for k, v := range c.Extra {
		extra[k] = v
	}
	return timings, logs, extra
}

// AddLog 添加追踪日志
func (c *Context) AddLog(msg string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.TraceLog = append(c.TraceLog, msg)
	logger.Debug("[Workflow Trace] %s", msg)
}

// Node 定义工作流中的执行节点
type Node interface {
	Name() string
	Type() string // e.g., "profile", "recall", "filter", "rank", "rerank", "parallel"
	Execute(ctx *Context) error
}
