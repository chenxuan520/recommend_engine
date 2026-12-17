package workflow

import (
	"fmt"
	"strings"
	"sync"
)

// ParallelNode 是一个组合节点，用于并发执行多个子节点
type ParallelNode struct {
	nodeName string
	children []Node
}

// NewParallelNode 创建一个新的并行节点
func NewParallelNode(name string, children []Node) *ParallelNode {
	return &ParallelNode{
		nodeName: name,
		children: children,
	}
}

func (n *ParallelNode) Name() string {
	return n.nodeName
}

func (n *ParallelNode) Type() string {
	return "parallel"
}

// Execute 并发执行所有子节点，并在全部完成后按配置顺序确定性合并结果。
// 采用 "Best Effort" 策略：只要有一个子节点成功，就不视为整个节点失败。
// 只有当所有子节点都失败时，才返回错误。
func (n *ParallelNode) Execute(ctx *Context) error {
	ctx.AddLog(fmt.Sprintf("Start ParallelNode: %s", n.nodeName))

	childCtxs := make([]*Context, len(n.children))
	childErrs := make([]error, len(n.children))
	var wg sync.WaitGroup

	for i, child := range n.children {
		childCtxs[i] = ctx.ForkForParallel()
		wg.Add(1)
		go func(idx int, node Node, cctx *Context) {
			defer wg.Done()
			defer func() {
				if r := recover(); r != nil {
					childErrs[idx] = fmt.Errorf("node %s panic: %v", node.Name(), r)
				}
			}()
			childErrs[idx] = node.Execute(cctx)
		}(i, child, childCtxs[i])
	}

	wg.Wait()

	successCount := 0
	var errs []string
	for i, node := range n.children {
		ctx.AddLog(fmt.Sprintf("  -> Start child node: %s", node.Name()))
		if err := childErrs[i]; err != nil {
			ctx.AppendChildLogs(childCtxs[i])
			ctx.AddLog(fmt.Sprintf("  -> Node %s failed: %v", node.Name(), err))
			errs = append(errs, err.Error())
		} else {
			ctx.MergeParallelChild(childCtxs[i])
			successCount++
			ctx.AddLog(fmt.Sprintf("  -> Node %s completed", node.Name()))
		}
	}

	// 决策逻辑：
	// 1. 如果有至少一个成功，则认为整体成功（Partial Success）
	// 2. 如果所有都失败，则返回聚合错误
	if successCount == 0 && len(errs) > 0 {
		return fmt.Errorf("all parallel nodes failed: %s", strings.Join(errs, "; "))
	}

	if len(errs) > 0 {
		ctx.AddLog(fmt.Sprintf("ParallelNode completed with %d errors (ignored due to partial success): %v", len(errs), errs))
	} else {
		ctx.AddLog(fmt.Sprintf("End ParallelNode: %s (All success)", n.nodeName))
	}

	return nil
}
