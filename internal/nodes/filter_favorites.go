package nodes

import (
	"fmt"
	"strings"

	"recommend_engine/internal/catalog"
	"recommend_engine/internal/model"
	"recommend_engine/internal/workflow"
)

type FavoritesFilterNode struct {
	name string
}

func NewFavoritesFilterNode(cfg workflow.NodeConfig) (workflow.Node, error) {
	return &FavoritesFilterNode{
		name: cfg.Name,
	}, nil
}

func (n *FavoritesFilterNode) Name() string { return n.name }
func (n *FavoritesFilterNode) Type() string { return "filter" }

func (n *FavoritesFilterNode) Execute(ctx *workflow.Context) error {
	candidates := ctx.GetCandidates()
	if len(candidates) == 0 {
		return nil
	}

	favExact := make(map[string]struct{}, len(ctx.User.Favorites))
	favNorm := make(map[string]struct{}, len(ctx.User.Favorites)*3)
	for _, raw := range ctx.User.Favorites {
		favExact[raw] = struct{}{}
	}
	catalog.CollectSeenTitles(ctx.User.Favorites, favNorm)

	var kept []*model.Item
	filteredCount := 0

	for _, item := range candidates {
		if _, exists := favExact[item.Name]; exists {
			filteredCount++
			continue
		}
		nt := catalog.NormalizeTitle(item.Name)
		bt := catalog.StripBaseTitle(nt)
		if _, exists := favNorm[nt]; exists {
			filteredCount++
			continue
		}
		if _, exists := favNorm[bt]; exists {
			filteredCount++
			continue
		}
		if _, exists := favNorm[strings.ReplaceAll(bt, "·", "")]; exists {
			filteredCount++
			continue
		}
		kept = append(kept, item)
	}

	ctx.UpdateCandidates(kept)
	ctx.AddLog(fmt.Sprintf("Favorites filter (%s) removed %d items, kept %d", n.name, filteredCount, len(kept)))
	return nil
}
