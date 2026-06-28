package nodes

import (
	"fmt"
	"math/rand"
	"time"

	"recommend_engine/internal/model"
	"recommend_engine/internal/workflow"
)

type MixFavoritesRankNode struct {
	name     string
	mixCount int
}

func NewMixFavoritesRankNode(cfg workflow.NodeConfig) (workflow.Node, error) {
	count, _ := cfg.Config["mix_count"].(float64)
	if count <= 0 {
		count = 2 // 默认插入 2 首
	}

	return &MixFavoritesRankNode{
		name:     cfg.Name,
		mixCount: int(count),
	}, nil
}

func (n *MixFavoritesRankNode) Name() string { return n.name }
func (n *MixFavoritesRankNode) Type() string { return "rank" }

func (n *MixFavoritesRankNode) Execute(ctx *workflow.Context) error {
	favorites := ctx.User.Favorites
	if len(favorites) == 0 {
		return nil
	}

	candidates := ctx.GetCandidates()

	// 已在候选集中的条目，避免把同一首歌重复混入
	existing := make(map[string]struct{}, len(candidates))
	for _, item := range candidates {
		existing[item.Name] = struct{}{}
	}

	// 随机打散收藏，挑选尚未出现在候选集中的若干首作为混入项
	r := rand.New(rand.NewSource(time.Now().UnixNano()))
	shuffledFavs := make([]string, len(favorites))
	copy(shuffledFavs, favorites)
	r.Shuffle(len(shuffledFavs), func(i, j int) {
		shuffledFavs[i], shuffledFavs[j] = shuffledFavs[j], shuffledFavs[i]
	})

	var mixItems []*model.Item
	for _, name := range shuffledFavs {
		if len(mixItems) >= n.mixCount {
			break
		}
		if _, dup := existing[name]; dup {
			continue
		}
		mixItems = append(mixItems, &model.Item{
			ID:     name,
			Name:   name,
			Score:  100.0,
			Source: "user_favorite",
			MetaData: map[string]interface{}{
				"is_mix_in": true,
			},
		})
	}

	if len(mixItems) == 0 {
		return nil
	}

	// 随机插入：保留既有候选的相对排序（相关性顺序），只在随机位置插入混入项，
	// 不再对整个列表做 shuffle，避免破坏前序节点的排序结果。
	result := candidates
	for _, item := range mixItems {
		pos := r.Intn(len(result) + 1)
		result = append(result, nil)
		copy(result[pos+1:], result[pos:])
		result[pos] = item
	}

	ctx.UpdateCandidates(result)
	ctx.AddLog(fmt.Sprintf("MixFavorites (%s) injected %d items", n.name, len(mixItems)))

	return nil
}
