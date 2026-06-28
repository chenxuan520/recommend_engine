package workflow

import (
	"context"
	"sync"

	"recommend_engine/internal/logger"
	"recommend_engine/internal/model"
)

// Context 承载推荐流程的所有状态信息
// 它是并发安全的，支持多路召回并行写入
type Context struct {
	Ctx    context.Context
	UserID string
	User   *model.User
	Config map[string]interface{}

	// 数据流转区 (需要锁保护)
	mu            sync.RWMutex
	Candidates    []*model.Item             // 当前的主候选集
	RecallResults map[string][]*model.Item  // 各路召回的原始结果 key: source_name
	TraceLog      []string                  // 执行日志
	seen          map[string]*model.Item    // 召回去重索引 key: item.ID(空则 Name)，指向候选集中的同一对象
}

// NewContext 创建一个新的工作流上下文
func NewContext(ctx context.Context, userID string, user *model.User) *Context {
	return &Context{
		Ctx:           ctx,
		UserID:        userID,
		User:          user,
		RecallResults: make(map[string][]*model.Item),
		Candidates:    make([]*model.Item, 0),
		TraceLog:      make([]string, 0),
		seen:          make(map[string]*model.Item),
	}
}

// itemKey 返回用于去重的唯一键：优先 ID，为空则退回 Name
func itemKey(item *model.Item) string {
	if item.ID != "" {
		return item.ID
	}
	return item.Name
}

// addItemLocked 在已持锁前提下加入单个候选。
// 若候选集中已存在同一条目（多路召回命中），则把分数累加到已有对象上作为共识信号，并跳过重复加入。
func (c *Context) addItemLocked(item *model.Item) {
	key := itemKey(item)
	if key == "" {
		return
	}
	if existing, ok := c.seen[key]; ok {
		existing.Score += item.Score
		return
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
// 召回结果会按 key 去重后合并进 Candidates；重复命中的条目会累加分数作为多路共识信号。
func (c *Context) SetRecallResult(source string, items []*model.Item) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.RecallResults[source] = items
	for _, item := range items {
		c.addItemLocked(item)
	}
}

// GetCandidates 获取当前候选集的副本 (线程安全)
func (c *Context) GetCandidates() []*model.Item {
	c.mu.RLock()
	defer c.mu.RUnlock()
	// 返回副本以防止并发读写问题，或者由调用方保证后续只读
	// 这里简单返回切片副本
	result := make([]*model.Item, len(c.Candidates))
	copy(result, c.Candidates)
	return result
}

// UpdateCandidates 更新整个候选集 (线程安全)
// 通常用于过滤或排序阶段
func (c *Context) UpdateCandidates(items []*model.Item) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.Candidates = items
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
	Type() string // e.g., "recall", "filter", "rank", "parallel"
	Execute(ctx *Context) error
}
