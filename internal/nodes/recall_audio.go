package nodes

import (
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"regexp"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode"

	"recommend_engine/internal/model"
	"recommend_engine/internal/workflow"
)

const maudMagic = "MAUD01\x00\x00"

var (
	parenSuffixRe   = regexp.MustCompile(`(?:\s*[\(（\[【][^\)）\]】]{1,60}[\)）\]】])+\s*$`)
	trailingOrigRe  = regexp.MustCompile(`(?i)\s*[-—]\s*(?:原唱|cover|翻唱).*$`)
	quotedTitleRe   = regexp.MustCompile(`《([^》]{1,80})》`)
	multiSpaceRe    = regexp.MustCompile(`\s+`)
	fanficTitleRe   = regexp.MustCompile(`(?i)(?:[\(（\[【]\s*cover\b|\bcover\s*[:：]|翻唱|同人曲|\|\||——|念白|抖音版|片段|0\.[789]\d*x|1\.[123]\d*x|\bdj\b|\bremix\b)`)
)

// CatalogSong 描述歌曲元数据目录中的一条记录
type CatalogSong struct {
	ID         int64    `json:"id"`
	Name       string   `json:"n"`
	Artist     string   `json:"a"`
	Language   string   `json:"l"`
	NPlaylists int      `json:"p"`
	TopTags    []string `json:"t"`

	normTitle     string
	baseTitle     string
	primaryArtist string
	logPop        float32
	isFanfic      bool
}

// AudioRecommendOpts 控制单次多兴趣音频向量召回的过滤与重排参数。
type AudioRecommendOpts struct {
	Count          int
	DiscoveryAlpha float64
	MaxPerArtist   int
	LangBoost      float64
	MinPlaylists   int
	FilterFanfic   bool
}

// AudioIndex 是只读共享的曲库向量索引与元数据目录，可被多个并发请求和节点安全复用。
type AudioIndex struct {
	NumSongs         int
	Dim              int
	DType            uint32
	Vecs             []float32 // 连续扁平切片 [NumSongs * Dim]，已做 L2 归一化
	Songs            []CatalogSong
	byNormTitle      map[string][]int
	byBaseTitle      map[string][]int
	byNormWithArtist map[string]int
}

var (
	audioIndexCacheMu sync.Mutex
	audioIndexCache   = make(map[string]*AudioIndex)
)

// LoadAudioIndexCached 加载（或从内存缓存获取）MAUD01 二进制向量索引与 gzip 目录 JSON。
func LoadAudioIndexCached(indexPath, catalogPath string) (*AudioIndex, error) {
	key := indexPath + "|" + catalogPath
	audioIndexCacheMu.Lock()
	defer audioIndexCacheMu.Unlock()

	if idx, ok := audioIndexCache[key]; ok {
		return idx, nil
	}
	idx, err := LoadAudioIndex(indexPath, catalogPath)
	if err != nil {
		return nil, err
	}
	audioIndexCache[key] = idx
	return idx, nil
}

// LoadAudioIndex 从磁盘加载 MAUD01 向量索引（支持 FP16 与 Int8 量化格式）及曲库元数据。
func LoadAudioIndex(indexPath, catalogPath string) (*AudioIndex, error) {
	f, err := os.Open(indexPath)
	if err != nil {
		return nil, fmt.Errorf("open audio index %s: %w", indexPath, err)
	}
	defer f.Close()

	var header [24]byte
	if _, err := io.ReadFull(f, header[:]); err != nil {
		return nil, fmt.Errorf("read MAUD01 header: %w", err)
	}
	if string(header[:8]) != maudMagic {
		return nil, fmt.Errorf("invalid magic in %s: %q", indexPath, string(header[:8]))
	}
	version := binary.LittleEndian.Uint32(header[8:12])
	numSongs := int(binary.LittleEndian.Uint32(header[12:16]))
	dim := int(binary.LittleEndian.Uint32(header[16:20]))
	dtype := binary.LittleEndian.Uint32(header[20:24])
	if version != 1 || numSongs <= 0 || dim <= 0 {
		return nil, fmt.Errorf("unsupported index header version=%d n=%d dim=%d", version, numSongs, dim)
	}

	vecs := make([]float32, numSongs*dim)
	switch dtype {
	case 1: // FP16
		raw := make([]byte, numSongs*dim*2)
		if _, err := io.ReadFull(f, raw); err != nil {
			return nil, fmt.Errorf("read fp16 body: %w", err)
		}
		for i := 0; i < numSongs*dim; i++ {
			bits := binary.LittleEndian.Uint16(raw[i*2 : i*2+2])
			vecs[i] = float16ToFloat32(bits)
		}
	case 2: // Int8 + per-row float32 scale
		scaleBytes := make([]byte, numSongs*4)
		if _, err := io.ReadFull(f, scaleBytes); err != nil {
			return nil, fmt.Errorf("read int8 scales: %w", err)
		}
		qBytes := make([]byte, numSongs*dim)
		if _, err := io.ReadFull(f, qBytes); err != nil {
			return nil, fmt.Errorf("read int8 vectors: %w", err)
		}
		for r := 0; r < numSongs; r++ {
			sc := math.Float32frombits(binary.LittleEndian.Uint32(scaleBytes[r*4 : r*4+4]))
			base := r * dim
			for j := 0; j < dim; j++ {
				vecs[base+j] = float32(int8(qBytes[base+j])) * sc
			}
		}
	default:
		return nil, fmt.Errorf("unsupported MAUD01 dtype: %d", dtype)
	}

	// L2 归一化，防止量化误差漂移
	for r := 0; r < numSongs; r++ {
		normalizeInPlace(vecs[r*dim : (r+1)*dim])
	}

	songs, err := loadCatalog(catalogPath)
	if err != nil {
		return nil, err
	}
	if len(songs) != numSongs {
		return nil, fmt.Errorf("catalog length mismatch: index has %d songs, catalog has %d", numSongs, len(songs))
	}

	idx := &AudioIndex{
		NumSongs:         numSongs,
		Dim:              dim,
		DType:            dtype,
		Vecs:             vecs,
		Songs:            songs,
		byNormTitle:      make(map[string][]int, numSongs),
		byBaseTitle:      make(map[string][]int, numSongs),
		byNormWithArtist: make(map[string]int, numSongs),
	}

	for i := range idx.Songs {
		s := &idx.Songs[i]
		s.normTitle = normalizeTitle(s.Name)
		s.baseTitle = stripBaseTitle(s.normTitle)
		s.primaryArtist = extractPrimaryArtist(s.Artist)
		s.isFanfic = fanficTitleRe.MatchString(s.Name)
		if s.NPlaylists > 0 {
			s.logPop = float32(math.Log1p(float64(s.NPlaylists)))
		}
		if s.normTitle != "" {
			idx.byNormTitle[s.normTitle] = append(idx.byNormTitle[s.normTitle], i)
			if s.primaryArtist != "" {
				k := s.normTitle + "\x00" + s.primaryArtist
				if _, exists := idx.byNormWithArtist[k]; !exists {
					idx.byNormWithArtist[k] = i
				}
			}
		}
		if s.baseTitle != "" {
			idx.byBaseTitle[s.baseTitle] = append(idx.byBaseTitle[s.baseTitle], i)
		}
	}

	// 确保每个查找桶内部按流行度降序排列
	sortBuckets := func(m map[string][]int) {
		for _, arr := range m {
			if len(arr) > 1 {
				sort.SliceStable(arr, func(a, b int) bool {
					return idx.Songs[arr[a]].NPlaylists > idx.Songs[arr[b]].NPlaylists
				})
			}
		}
	}
	sortBuckets(idx.byNormTitle)
	sortBuckets(idx.byBaseTitle)

	return idx, nil
}

func loadCatalog(path string) ([]CatalogSong, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open catalog %s: %w", path, err)
	}
	defer f.Close()

	var reader io.Reader = f
	if strings.HasSuffix(strings.ToLower(path), ".gz") {
		gz, err := gzip.NewReader(f)
		if err != nil {
			return nil, fmt.Errorf("open gzip catalog %s: %w", path, err)
		}
		defer gz.Close()
		reader = gz
	}

	var songs []CatalogSong
	if err := json.NewDecoder(reader).Decode(&songs); err != nil {
		return nil, fmt.Errorf("decode catalog JSON: %w", err)
	}
	return songs, nil
}

func float16ToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1F
	mant := uint32(h & 0x03FF)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		res := float32(math.Ldexp(float64(mant), -24))
		if sign != 0 {
			return -res
		}
		return res
	case 31:
		return math.Float32frombits(sign | 0x7F800000 | (mant << 13))
	default:
		return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
	}
}

func normalizeInPlace(v []float32) {
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	if sum <= 1e-12 {
		return
	}
	inv := float32(1.0 / math.Sqrt(sum))
	for i := range v {
		v[i] *= inv
	}
}

func dotProduct(a, b []float32) float32 {
	var s0, s1, s2, s3 float32
	n := len(a)
	i := 0
	for ; i+3 < n; i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	s := (s0 + s1) + (s2 + s3)
	for ; i < n; i++ {
		s += a[i] * b[i]
	}
	return s
}

func normalizeTitle(raw string) string {
	s := strings.ReplaceAll(raw, "《", "")
	s = strings.ReplaceAll(s, "》", "")
	s = strings.TrimSpace(strings.ToLower(s))
	if s == "" {
		return ""
	}
	return multiSpaceRe.ReplaceAllString(s, " ")
}

func stripBaseTitle(normTitle string) string {
	base := strings.TrimSpace(trailingOrigRe.ReplaceAllString(normTitle, ""))
	base = strings.TrimSpace(parenSuffixRe.ReplaceAllString(base, ""))
	if base == "" {
		return normTitle
	}
	return base
}

func extractPrimaryArtist(raw string) string {
	if raw == "" {
		return ""
	}
	parts := strings.SplitN(raw, ",", 2)
	return strings.TrimSpace(strings.ToLower(parts[0]))
}

func hasNonASCII(s string) bool {
	for _, r := range s {
		if r > unicode.MaxASCII {
			return true
		}
	}
	return false
}

func (idx *AudioIndex) lookupTitleWithOptionalArtist(titleNorm, artistHint string) (int, bool) {
	if titleNorm == "" {
		return -1, false
	}
	if artistHint != "" {
		if rowIdx, ok := idx.byNormWithArtist[titleNorm+"\x00"+artistHint]; ok {
			return rowIdx, true
		}
		if cands := idx.byNormTitle[titleNorm]; len(cands) > 0 {
			for _, ci := range cands {
				if strings.Contains(strings.ToLower(idx.Songs[ci].Artist), artistHint) {
					return ci, true
				}
			}
		}
	}
	if cands := idx.byNormTitle[titleNorm]; len(cands) > 0 {
		return cands[0], true
	}
	bt := stripBaseTitle(titleNorm)
	if artistHint != "" {
		if cands := idx.byBaseTitle[bt]; len(cands) > 0 {
			for _, ci := range cands {
				if strings.Contains(strings.ToLower(idx.Songs[ci].Artist), artistHint) {
					return ci, true
				}
			}
		}
	}
	if cands := idx.byBaseTitle[bt]; len(cands) > 0 {
		return cands[0], true
	}
	return -1, false
}

// ResolveFavorites 把用户传入的收藏歌名列表映射为曲库行索引。
func (idx *AudioIndex) ResolveFavorites(favorites []string) []int {
	seen := make(map[int]struct{}, len(favorites))
	seeds := make([]int, 0, len(favorites))

	addSeed := func(i int) {
		if _, ok := seen[i]; !ok {
			seen[i] = struct{}{}
			seeds = append(seeds, i)
		}
	}

	for _, fav := range favorites {
		raw := strings.TrimSpace(fav)
		if raw == "" {
			continue
		}
		// 1. 支持 "歌名 - 歌手" 格式精确匹配
		if pos := strings.LastIndex(raw, " - "); pos > 0 {
			titlePart := normalizeTitle(raw[:pos])
			artistPart := strings.TrimSpace(strings.ToLower(raw[pos+3:]))
			if titlePart != "" && artistPart != "" {
				if ci, ok := idx.lookupTitleWithOptionalArtist(titlePart, artistPart); ok {
					addSeed(ci)
					continue
				}
			}
		}

		// 2. 标准化歌名 & 去括号/原唱后缀精确匹配
		nt := normalizeTitle(raw)
		if ci, ok := idx.lookupTitleWithOptionalArtist(nt, ""); ok {
			addSeed(ci)
			continue
		}

		// 3. 若歌名包含书名号《...》（如 "赵雷《鼓楼 (网友改编)》" / "王力宏、谭维维《缘分一道桥》..."），提取内部歌名匹配
		if m := quotedTitleRe.FindStringSubmatch(raw); len(m) == 2 {
			inner := normalizeTitle(m[1])
			if ci, ok := idx.lookupTitleWithOptionalArtist(inner, ""); ok {
				addSeed(ci)
				continue
			}
			outside := normalizeTitle(strings.TrimSpace(quotedTitleRe.ReplaceAllString(raw, " ")))
			if len([]rune(outside)) >= 2 {
				if ci, ok := idx.lookupTitleWithOptionalArtist(outside, ""); ok {
					addSeed(ci)
					continue
				}
			}
		}

		// 4. 空格分隔的 "歌名 歌手" 尾词剥离匹配（如 "孤单心事 蓝又时" / "老男孩 筷子兄弟"）
		bt := stripBaseTitle(nt)
		if spPos := strings.LastIndexByte(bt, ' '); spPos > 0 {
			head := strings.TrimSpace(bt[:spPos])
			tail := strings.TrimSpace(bt[spPos+1:])
			if head != "" && tail != "" && (hasNonASCII(head) || hasNonASCII(tail)) && len([]rune(head)) >= 2 {
				if ci, ok := idx.lookupTitleWithOptionalArtist(head, tail); ok {
					addSeed(ci)
					continue
				}
			}
		}

		// 5. 仅在短列表时做子串兜底匹配，避免大收藏列表对未收录曲目重复全库线性扫描
		if len(favorites) <= 20 && len([]rune(bt)) >= 2 && len([]rune(bt)) <= 20 && !strings.Contains(bt, " ") {
			bestIdx := -1
			bestPop := -1
			for i := range idx.Songs {
				if strings.Contains(idx.Songs[i].normTitle, bt) {
					if idx.Songs[i].NPlaylists > bestPop {
						bestPop = idx.Songs[i].NPlaylists
						bestIdx = i
					}
				}
			}
			if bestIdx >= 0 {
				addSeed(bestIdx)
			}
		}
	}
	return seeds
}

func collectRawSeenTitles(favorites []string, seen map[string]struct{}) {
	for _, fav := range favorites {
		raw := strings.TrimSpace(fav)
		if raw == "" {
			continue
		}
		if pos := strings.LastIndex(raw, " - "); pos > 0 {
			nt := normalizeTitle(raw[:pos])
			if nt != "" {
				seen[nt] = struct{}{}
				seen[stripBaseTitle(nt)] = struct{}{}
			}
		}
		nt := normalizeTitle(raw)
		if nt != "" {
			seen[nt] = struct{}{}
			seen[strings.ReplaceAll(nt, "·", "")] = struct{}{}
			bt := stripBaseTitle(nt)
			seen[bt] = struct{}{}
			seen[strings.ReplaceAll(bt, "·", "")] = struct{}{}
			if spPos := strings.LastIndexByte(bt, ' '); spPos > 0 {
				head := strings.TrimSpace(bt[:spPos])
				if len([]rune(head)) >= 2 && hasNonASCII(head) {
					seen[head] = struct{}{}
				}
			}
		}
		if m := quotedTitleRe.FindStringSubmatch(raw); len(m) == 2 {
			inner := normalizeTitle(m[1])
			if inner != "" {
				seen[inner] = struct{}{}
				seen[stripBaseTitle(inner)] = struct{}{}
			}
		}
	}
}

// sphericalKMeans 运行确定性球面 K-Means++，返回多兴趣中心向量与各簇种子数量。
func sphericalKMeans(seedVecs [][]float32, dim, k, iters int) ([][]float32, []int) {
	if len(seedVecs) <= k {
		out := make([][]float32, len(seedVecs))
		counts := make([]int, len(seedVecs))
		for i, v := range seedVecs {
			cp := make([]float32, dim)
			copy(cp, v)
			out[i] = cp
			counts[i] = 1
		}
		return out, counts
	}

	centers := make([][]float32, 0, k)
	first := make([]float32, dim)
	copy(first, seedVecs[0])
	centers = append(centers, first)

	// 确定性最远点 K-Means++ 初始化
	for c := 1; c < k; c++ {
		bestIdx := 0
		smallestMaxSim := float32(math.MaxFloat32)
		for i, sv := range seedVecs {
			maxSim := float32(-math.MaxFloat32)
			for _, ctr := range centers {
				d := dotProduct(sv, ctr)
				if d > maxSim {
					maxSim = d
				}
			}
			if maxSim < smallestMaxSim {
				smallestMaxSim = maxSim
				bestIdx = i
			}
		}
		next := make([]float32, dim)
		copy(next, seedVecs[bestIdx])
		centers = append(centers, next)
	}

	assign := make([]int, len(seedVecs))
	counts := make([]int, k)
	for it := 0; it < iters; it++ {
		for i, sv := range seedVecs {
			bestC := 0
			bestSim := float32(-math.MaxFloat32)
			for c, ctr := range centers {
				d := dotProduct(sv, ctr)
				if d > bestSim {
					bestSim = d
					bestC = c
				}
			}
			assign[i] = bestC
		}

		sums := make([][]float32, k)
		for c := 0; c < k; c++ {
			sums[c] = make([]float32, dim)
			counts[c] = 0
		}
		for i, sv := range seedVecs {
			c := assign[i]
			counts[c]++
			for j := 0; j < dim; j++ {
				sums[c][j] += sv[j]
			}
		}
		for c := 0; c < k; c++ {
			if counts[c] > 0 {
				normalizeInPlace(sums[c])
				centers[c] = sums[c]
			}
		}
	}
	return centers, counts
}

type scoredCand struct {
	idx   int
	score float32
	sim   float32
}

// Recommend 根据收藏种子执行多兴趣向量检索与多样性重排（兼容旧签名）。
func (idx *AudioIndex) Recommend(
	favorites []string,
	count int,
	discoveryAlpha float64,
	maxPerArtist int,
	langBoost float64,
) ([]scoredCand, int) {
	return idx.RecommendWithOpts(favorites, AudioRecommendOpts{
		Count:          count,
		DiscoveryAlpha: discoveryAlpha,
		MaxPerArtist:   maxPerArtist,
		LangBoost:      langBoost,
		MinPlaylists:   0,
		FilterFanfic:   false,
	})
}

// RecommendWithOpts 执行按兴趣簇加权配额的多兴趣检索、质量过滤与防独占交错重排。
func (idx *AudioIndex) RecommendWithOpts(favorites []string, opts AudioRecommendOpts) ([]scoredCand, int) {
	count := opts.Count
	if count <= 0 {
		count = 30
	}
	maxPerArtist := opts.MaxPerArtist
	if maxPerArtist <= 0 {
		maxPerArtist = 2
	}

	seeds := idx.ResolveFavorites(favorites)
	seedSet := make(map[int]struct{}, len(seeds))
	seenTitles := make(map[string]struct{}, len(favorites)*3+len(seeds)*2)
	collectRawSeenTitles(favorites, seenTitles)
	for _, si := range seeds {
		seedSet[si] = struct{}{}
		seenTitles[idx.Songs[si].baseTitle] = struct{}{}
		seenTitles[idx.Songs[si].normTitle] = struct{}{}
	}

	// 冷启动或均未命中曲库：按语种分散抽取高口碑热门歌曲兜底
	if len(seeds) == 0 {
		res := make([]scoredCand, 0, count)
		artistCnt := make(map[string]int)
		for i := range idx.Songs {
			s := &idx.Songs[i]
			if s.NPlaylists < opts.MinPlaylists || (opts.FilterFanfic && s.isFanfic) {
				continue
			}
			if _, dup := seenTitles[s.baseTitle]; dup {
				continue
			}
			if artistCnt[s.primaryArtist] >= maxPerArtist {
				continue
			}
			seenTitles[s.baseTitle] = struct{}{}
			artistCnt[s.primaryArtist]++
			res = append(res, scoredCand{
				idx:   i,
				score: float32(s.logPop),
				sim:   0,
			})
			if len(res) >= count {
				break
			}
		}
		return res, 0
	}

	dim := idx.Dim
	seedVecs := make([][]float32, len(seeds))
	langCnt := make(map[string]int, 4)
	for k, si := range seeds {
		seedVecs[k] = idx.Vecs[si*dim : (si+1)*dim]
		langCnt[idx.Songs[si].Language]++
	}

	var centers [][]float32
	var clusterCounts []int
	if len(seeds) <= 5 {
		centers = seedVecs
		clusterCounts = make([]int, len(centers))
		for i := range clusterCounts {
			clusterCounts[i] = 1
		}
	} else {
		kClusters := len(seeds) / 4
		if kClusters < 2 {
			kClusters = 2
		}
		if kClusters > 5 {
			kClusters = 5
		}
		centers, clusterCounts = sphericalKMeans(seedVecs, dim, kClusters, 12)
	}
	numClusters := len(centers)

	langWeights := make(map[string]float32, len(langCnt))
	lb := float32(opts.LangBoost)
	totalSeedsF := float32(len(seeds))
	for l, c := range langCnt {
		langWeights[l] = lb * (float32(c) / totalSeedsF)
	}
	alpha := float32(opts.DiscoveryAlpha)

	// 多核并行计算候选分：每首歌仅与 K <= 5 个中心向量算点积（O(N*K)），并按最佳归属簇分桶
	workers := runtime.GOMAXPROCS(0)
	if workers > 8 {
		workers = 8
	}
	if workers < 1 {
		workers = 1
	}
	oversamplePerCluster := count * 6
	if oversamplePerCluster < 200 {
		oversamplePerCluster = 200
	}
	if oversamplePerCluster > idx.NumSongs {
		oversamplePerCluster = idx.NumSongs
	}

	// perWorkerCluster[wid][cid]
	perWorkerCluster := make([][][]scoredCand, workers)
	var wg sync.WaitGroup
	chunk := (idx.NumSongs + workers - 1) / workers

	for w := 0; w < workers; w++ {
		start := w * chunk
		end := start + chunk
		if end > idx.NumSongs {
			end = idx.NumSongs
		}
		if start >= end {
			continue
		}
		wg.Add(1)
		go func(wid, lo, hi int) {
			defer wg.Done()
			buckets := make([][]scoredCand, numClusters)
			estPerCluster := ((hi - lo) / numClusters) + 64
			for c := 0; c < numClusters; c++ {
				buckets[c] = make([]scoredCand, 0, estPerCluster)
			}

			for i := lo; i < hi; i++ {
				if _, isSeed := seedSet[i]; isSeed {
					continue
				}
				s := &idx.Songs[i]
				if s.NPlaylists < opts.MinPlaylists || (opts.FilterFanfic && s.isFanfic) {
					continue
				}
				v := idx.Vecs[i*dim : (i+1)*dim]

				bestC := 0
				top1 := float32(-math.MaxFloat32)
				top2 := float32(-math.MaxFloat32)
				for c, ctr := range centers {
					if clusterCounts[c] == 0 {
						continue
					}
					d := dotProduct(v, ctr)
					if d > top1 {
						top2 = top1
						top1 = d
						bestC = c
					} else if d > top2 {
						top2 = d
					}
				}
				var top2Mean float32
				if numClusters >= 2 && top2 > -math.MaxFloat32/2 {
					top2Mean = 0.5 * (top1 + top2)
				} else {
					top2Mean = top1
				}

				sc := top1 + 0.25*top2Mean + langWeights[s.Language] - alpha*s.logPop
				buckets[bestC] = append(buckets[bestC], scoredCand{idx: i, score: sc, sim: top1})
			}

			for c := 0; c < numClusters; c++ {
				b := buckets[c]
				if len(b) > 1 {
					sort.Slice(b, func(a, j int) bool {
						return b[a].score > b[j].score
					})
				}
				if len(b) > oversamplePerCluster {
					b = b[:oversamplePerCluster]
				}
				buckets[c] = b
			}
			perWorkerCluster[wid] = buckets
		}(w, start, end)
	}
	wg.Wait()

	clusterCands := make([][]scoredCand, numClusters)
	for c := 0; c < numClusters; c++ {
		totalLen := 0
		for w := 0; w < workers; w++ {
			if perWorkerCluster[w] != nil {
				totalLen += len(perWorkerCluster[w][c])
			}
		}
		merged := make([]scoredCand, 0, totalLen)
		for w := 0; w < workers; w++ {
			if perWorkerCluster[w] != nil {
				merged = append(merged, perWorkerCluster[w][c]...)
			}
		}
		sort.Slice(merged, func(a, b int) bool {
			if merged[a].score != merged[b].score {
				return merged[a].score > merged[b].score
			}
			return merged[a].idx < merged[b].idx
		})
		clusterCands[c] = merged
	}

	// 按各兴趣簇权重比例进行平滑加权轮询（Proportional Weighted Round-Robin），防止小众超紧簇霸榜
	pos := make([]int, numClusters)
	picked := make([]int, numClusters)
	artistCnt := make(map[string]int)
	res := make([]scoredCand, 0, count)

	// 辅助函数：把簇 c 的游标推进到下一个满足去重与同歌手限流的合法候选
	advanceNextValid := func(c int) bool {
		arr := clusterCands[c]
		for pos[c] < len(arr) {
			cand := arr[pos[c]]
			s := &idx.Songs[cand.idx]
			if _, dup := seenTitles[s.baseTitle]; dup {
				pos[c]++
				continue
			}
			if _, dup := seenTitles[strings.ReplaceAll(s.baseTitle, "·", "")]; dup {
				pos[c]++
				continue
			}
			if _, dup := seenTitles[s.normTitle]; dup {
				pos[c]++
				continue
			}
			if artistCnt[s.primaryArtist] >= maxPerArtist {
				pos[c]++
				continue
			}
			return true
		}
		return false
	}

	for len(res) < count {
		chosenC := -1
		bestRatio := math.MaxFloat64
		bestCandScore := float32(-math.MaxFloat32)

		for c := 0; c < numClusters; c++ {
			if clusterCounts[c] <= 0 || !advanceNextValid(c) {
				continue
			}
			ratio := float64(picked[c]) / float64(clusterCounts[c])
			candScore := clusterCands[c][pos[c]].score
			if ratio < bestRatio-1e-9 || (math.Abs(ratio-bestRatio) <= 1e-9 && candScore > bestCandScore) {
				bestRatio = ratio
				bestCandScore = candScore
				chosenC = c
			}
		}
		if chosenC == -1 {
			break
		}

		cand := clusterCands[chosenC][pos[chosenC]]
		pos[chosenC]++
		picked[chosenC]++

		s := &idx.Songs[cand.idx]
		seenTitles[s.baseTitle] = struct{}{}
		seenTitles[s.normTitle] = struct{}{}
		seenTitles[strings.ReplaceAll(s.baseTitle, "·", "")] = struct{}{}
		artistCnt[s.primaryArtist]++
		res = append(res, cand)
	}

	return res, len(seeds)
}

// AudioRecallNode 基于训练好的 256 维多模态音频向量索引执行毫秒级本地召回。
type AudioRecallNode struct {
	name           string
	index          *AudioIndex
	count          int
	discoveryAlpha float64
	maxPerArtist   int
	scoreScale     float64
	langBoost      float64
	minPlaylists   int
	filterFanfic   bool
}

// NewAudioRecallNode 创建 AudioRecallNode，支持复用已加载的共享曲库向量索引。
func NewAudioRecallNode(cfg workflow.NodeConfig) (workflow.Node, error) {
	indexPath, _ := cfg.Config["index_path"].(string)
	catalogPath, _ := cfg.Config["catalog_path"].(string)
	if indexPath == "" || catalogPath == "" {
		return nil, fmt.Errorf("recall_audio node '%s' requires 'index_path' and 'catalog_path'", cfg.Name)
	}

	idx, err := LoadAudioIndexCached(indexPath, catalogPath)
	if err != nil {
		return nil, err
	}

	count := intCfg(cfg.Config, "count", 30)
	maxPerArtist := intCfg(cfg.Config, "max_per_artist", 2)
	minPlaylists := intCfgAllowZero(cfg.Config, "min_playlists", 0)
	filterFanfic := boolCfg(cfg.Config, "filter_fanfic", true)
	discoveryAlpha := floatCfg(cfg.Config, "discovery_alpha", 0.0)
	scoreScale := floatCfg(cfg.Config, "score_scale", 40.0)
	langBoost := floatCfg(cfg.Config, "lang_boost", 0.05)

	return &AudioRecallNode{
		name:           cfg.Name,
		index:          idx,
		count:          count,
		discoveryAlpha: discoveryAlpha,
		maxPerArtist:   maxPerArtist,
		scoreScale:     scoreScale,
		langBoost:      langBoost,
		minPlaylists:   minPlaylists,
		filterFanfic:   filterFanfic,
	}, nil
}

func intCfg(m map[string]interface{}, key string, def int) int {
	if v, ok := m[key].(float64); ok && v > 0 {
		return int(v)
	}
	if v, ok := m[key].(int); ok && v > 0 {
		return v
	}
	return def
}

func intCfgAllowZero(m map[string]interface{}, key string, def int) int {
	if v, ok := m[key].(float64); ok && v >= 0 {
		return int(v)
	}
	if v, ok := m[key].(int); ok && v >= 0 {
		return v
	}
	return def
}

func floatCfg(m map[string]interface{}, key string, def float64) float64 {
	if v, ok := m[key].(float64); ok {
		return v
	}
	return def
}

func boolCfg(m map[string]interface{}, key string, def bool) bool {
	if v, ok := m[key].(bool); ok {
		return v
	}
	return def
}

func (n *AudioRecallNode) Name() string { return n.name }
func (n *AudioRecallNode) Type() string { return "recall" }

func (n *AudioRecallNode) Execute(ctx *workflow.Context) error {
	t0 := time.Now()
	cands, matchedSeeds := n.index.RecommendWithOpts(ctx.User.Favorites, AudioRecommendOpts{
		Count:          n.count,
		DiscoveryAlpha: n.discoveryAlpha,
		MaxPerArtist:   n.maxPerArtist,
		LangBoost:      n.langBoost,
		MinPlaylists:   n.minPlaylists,
		FilterFanfic:   n.filterFanfic,
	})
	total := len(cands)
	items := make([]*model.Item, 0, total)
	for rank, c := range cands {
		s := &n.index.Songs[c.idx]
		rankScore := n.scoreScale * float64(total-rank) / float64(maxInt(1, total))
		items = append(items, &model.Item{
			ID:     s.Name,
			Name:   s.Name,
			Score:  rankScore,
			Source: n.name,
			MetaData: map[string]interface{}{
				"artist":      s.Artist,
				"language":    s.Language,
				"similarity":  float64(c.sim),
				"raw_score":   float64(c.score),
				"song_id":     s.ID,
				"n_playlists": s.NPlaylists,
				"top_tags":    s.TopTags,
			},
		})
	}
	ctx.SetRecallResult(n.name, items)
	ctx.AddLog(fmt.Sprintf(
		"AudioRecall (%s) matched %d/%d seeds, returned %d items in %v (discovery=%.3f, min_pl=%d)",
		n.name, matchedSeeds, len(ctx.User.Favorites), len(items), time.Since(t0).Round(time.Millisecond), n.discoveryAlpha, n.minPlaylists,
	))
	return nil
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
