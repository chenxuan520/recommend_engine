package catalog

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"unicode"
)

const maxCompactTags = 4

var (
	parenSuffixRe  = regexp.MustCompile(`(?:\s*[\(（\[【][^\)）\]】]{1,60}[\)）\]】])+\s*$`)
	trailingOrigRe = regexp.MustCompile(`(?i)\s*[-—]\s*(?:原唱|cover|翻唱).*$`)
	quotedTitleRe  = regexp.MustCompile(`《([^》]{1,80})》`)
	multiSpaceRe   = regexp.MustCompile(`\s+`)
	fanficTitleRe  = regexp.MustCompile(`(?i)(?:[\(（\[【]\s*(?:cover|dj)\b|\bcover\s*[:：]|翻唱|同人曲|\|\||——|念白|抖音版|片段|0\.[6789]\d*x|1\.[123]\d*x|加快版?|降调版?|变速版?|伴奏|卡拉ok|\bdj\b|\bdj[^\s\)）\]】]{0,16}版|\bdj舞曲|\bremix\b)`)
)

// Song represents a catalog entry stored in music_catalog*.json.gz or returned by SongView.
type Song struct {
	ID         int64    `json:"id"`
	Name       string   `json:"n"`
	Artist     string   `json:"a"`
	Language   string   `json:"l"`
	NPlaylists int      `json:"p"`
	TopTags    []string `json:"t"`

	NormTitle     string  `json:"-"`
	BaseTitle     string  `json:"-"`
	PrimaryArtist string  `json:"-"`
	LogPop        float32 `json:"-"`
	IsFanfic      bool    `json:"-"`
}

// compactSong is a pointer-free fixed-width record (40 bytes) so Go GC skips scanning 344k catalog entries.
type compactSong struct {
	id         int64
	nameOff    uint32
	artistOff  uint32
	nPlaylists uint32
	logPop     float32
	nameLen    uint16
	artistLen  uint16
	tags       [maxCompactTags]uint16
	langID     uint8
	flags      uint8
}

const flagFanfic uint8 = 1 << 0

type hashIndex struct {
	hashes []uint64
	rows   []int32
}

func (idx *hashIndex) append(h uint64, row int32) {
	idx.hashes = append(idx.hashes, h)
	idx.rows = append(idx.rows, row)
}

func (idx *hashIndex) lookup(h uint64) []int32 {
	n := len(idx.hashes)
	if n == 0 {
		return nil
	}
	pos := sort.Search(n, func(i int) bool {
		return idx.hashes[i] >= h
	})
	if pos >= n || idx.hashes[pos] != h {
		return nil
	}
	end := pos + 1
	for end < n && idx.hashes[end] == h {
		end++
	}
	return idx.rows[pos:end]
}

type hashIndexSorter struct {
	idx   *hashIndex
	songs []compactSong
}

func (s hashIndexSorter) Len() int { return len(s.idx.hashes) }

func (s hashIndexSorter) Swap(i, j int) {
	s.idx.hashes[i], s.idx.hashes[j] = s.idx.hashes[j], s.idx.hashes[i]
	s.idx.rows[i], s.idx.rows[j] = s.idx.rows[j], s.idx.rows[i]
}

func (s hashIndexSorter) Less(i, j int) bool {
	if s.idx.hashes[i] != s.idx.hashes[j] {
		return s.idx.hashes[i] < s.idx.hashes[j]
	}
	pi := s.songs[s.idx.rows[i]].nPlaylists
	pj := s.songs[s.idx.rows[j]].nPlaylists
	if pi != pj {
		return pi > pj
	}
	return s.idx.rows[i] < s.idx.rows[j]
}

// Catalog holds deduplicated song metadata in pointer-free flat arenas and sorted FNV-64 indexes.
type Catalog struct {
	Path       string
	songs      []compactSong
	nameBlob   string
	artistBlob string
	langTable  []string
	langToID   map[string]uint8
	tagTable   []string
	tagToID    map[string]uint16

	normIdx   hashIndex
	baseIdx   hashIndex
	artistIdx hashIndex

	byTag     map[string][]int32
	topByLang map[string][]int32
}

var (
	catalogCacheMu sync.Mutex
	catalogCache   = make(map[string]*Catalog)
)

func fnv64a(s string) uint64 {
	var h uint64 = 14695981039346656037
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= 1099511628211
	}
	return h
}

// IsFanficTitle checks whether a track title indicates a remix, DJ edit, cover, fanfic, or speed-up variant.
func IsFanficTitle(name string) bool {
	return fanficTitleRe.MatchString(name)
}

// NormalizeTitle lowercases, removes guillemets, normalizes whitespace, and trims surrounding blanks.
func NormalizeTitle(raw string) string {
	s := strings.ReplaceAll(raw, "\u00a0", " ")
	s = strings.ReplaceAll(s, "《", "")
	s = strings.ReplaceAll(s, "》", "")
	s = strings.TrimSpace(strings.ToLower(s))
	if s == "" {
		return ""
	}
	return multiSpaceRe.ReplaceAllString(s, " ")
}

// StripBaseTitle strips trailing bracketed annotations and cover/original suffixes.
func StripBaseTitle(normTitle string) string {
	base := strings.TrimSpace(trailingOrigRe.ReplaceAllString(normTitle, ""))
	base = strings.TrimSpace(parenSuffixRe.ReplaceAllString(base, ""))
	if base == "" {
		return normTitle
	}
	return base
}

func baseKey(normTitle string) string {
	return strings.ReplaceAll(StripBaseTitle(normTitle), "·", "")
}

func appendSlashSplitArtists(piece string, seen map[string]struct{}, out []string) []string {
	add := func(tok string) {
		if tok == "" {
			return
		}
		if _, ok := seen[tok]; !ok {
			seen[tok] = struct{}{}
			out = append(out, tok)
		}
	}
	rem := piece
	for {
		idx := strings.IndexByte(rem, '/')
		if idx < 0 {
			add(strings.TrimSpace(rem))
			break
		}
		left := strings.TrimSpace(rem[:idx])
		right := strings.TrimSpace(rem[idx+1:])
		leftRunes := len([]rune(left))
		rightRunes := len([]rune(right))
		if leftRunes >= 2 && rightRunes >= 2 && (hasNonASCII(left) || hasNonASCII(right) || leftRunes >= 3) {
			add(left)
			rem = right
			continue
		}
		add(strings.TrimSpace(rem))
		break
	}
	return out
}

// SplitArtists returns all lowercased distinct artist names in an artist string.
func SplitArtists(raw string) []string {
	if raw == "" {
		return nil
	}
	s := strings.ReplaceAll(raw, "\u00a0", " ")
	rawParts := strings.FieldsFunc(s, func(r rune) bool {
		return r == ',' || r == '、' || r == ';'
	})
	out := make([]string, 0, len(rawParts))
	seen := make(map[string]struct{}, len(rawParts))
	for _, p := range rawParts {
		cl := strings.TrimSpace(strings.ToLower(p))
		if cl == "" {
			continue
		}
		out = appendSlashSplitArtists(cl, seen, out)
	}
	return out
}

// ExtractPrimaryArtist extracts the lowercased lead artist consistently with SplitArtists.
func ExtractPrimaryArtist(raw string) string {
	parts := SplitArtists(raw)
	if len(parts) > 0 {
		return parts[0]
	}
	return ""
}

func hasNonASCII(s string) bool {
	for _, r := range s {
		if r > unicode.MaxASCII {
			return true
		}
	}
	return false
}

// LoadCatalogCached loads a gzipped JSON catalog once and reuses it safely across goroutines and nodes.
func LoadCatalogCached(catalogPath string) (*Catalog, error) {
	key := filepath.Clean(catalogPath)
	catalogCacheMu.Lock()
	defer catalogCacheMu.Unlock()

	if cat, ok := catalogCache[key]; ok {
		return cat, nil
	}
	cat, err := LoadCatalog(catalogPath)
	if err != nil {
		return nil, err
	}
	catalogCache[key] = cat
	return cat, nil
}

// LoadCatalog stream-decodes and indexes a gzipped JSON song catalog into pointer-free compact storage.
func LoadCatalog(catalogPath string) (*Catalog, error) {
	cf, err := os.Open(catalogPath)
	if err != nil {
		return nil, fmt.Errorf("open catalog %s: %w", catalogPath, err)
	}
	defer cf.Close()

	gz, err := gzip.NewReader(cf)
	if err != nil {
		return nil, fmt.Errorf("open gzip catalog %s: %w", catalogPath, err)
	}
	defer gz.Close()

	dec := json.NewDecoder(gz)
	tok, err := dec.Token()
	if err != nil {
		if err == io.EOF {
			return nil, fmt.Errorf("decode catalog %s: empty JSON", catalogPath)
		}
		return nil, fmt.Errorf("decode catalog %s header token: %w", catalogPath, err)
	}
	if d, ok := tok.(json.Delim); !ok || d != '[' {
		return nil, fmt.Errorf("decode catalog %s: expected JSON array start", catalogPath)
	}

	cat := &Catalog{
		Path:      filepath.Clean(catalogPath),
		langTable: []string{""},
		langToID:  make(map[string]uint8, 16),
		tagTable:  []string{""},
		tagToID:   make(map[string]uint16, 128),
		byTag:     make(map[string][]int32, 128),
		topByLang: make(map[string][]int32, 8),
	}

	var nameBuf, artistBuf bytes.Buffer
	for dec.More() {
		var raw Song
		if err := dec.Decode(&raw); err != nil {
			return nil, fmt.Errorf("decode catalog %s entry %d: %w", catalogPath, len(cat.songs), err)
		}

		rowIdx := int32(len(cat.songs))
		nStr := raw.Name
		if len(nStr) > 65535 {
			nStr = nStr[:65535]
		}
		aStr := raw.Artist
		if len(aStr) > 65535 {
			aStr = aStr[:65535]
		}

		nameOff := uint32(nameBuf.Len())
		nameBuf.WriteString(nStr)
		artOff := uint32(artistBuf.Len())
		artistBuf.WriteString(aStr)

		var flags uint8
		if IsFanficTitle(nStr) {
			flags |= flagFanfic
		}
		npl := uint32(0)
		var logPop float32
		if raw.NPlaylists > 0 {
			npl = uint32(raw.NPlaylists)
			logPop = float32(math.Log1p(float64(raw.NPlaylists)))
		}

		var langID uint8
		if raw.Language != "" {
			if existing, ok := cat.langToID[raw.Language]; ok {
				langID = existing
			} else if len(cat.langTable) < 255 {
				langID = uint8(len(cat.langTable))
				cat.langTable = append(cat.langTable, raw.Language)
				cat.langToID[raw.Language] = langID
			}
			cat.topByLang[raw.Language] = append(cat.topByLang[raw.Language], rowIdx)
		}

		var tagIDs [maxCompactTags]uint16
		tagSlot := 0
		for _, tg := range raw.TopTags {
			if tg == "" {
				continue
			}
			if tagSlot < maxCompactTags {
				tid, ok := cat.tagToID[tg]
				if !ok && len(cat.tagTable) < 65535 {
					tid = uint16(len(cat.tagTable))
					cat.tagTable = append(cat.tagTable, tg)
					cat.tagToID[tg] = tid
					ok = true
				}
				if ok {
					tagIDs[tagSlot] = tid
					tagSlot++
				}
			}
			cat.byTag[tg] = append(cat.byTag[tg], rowIdx)
		}

		cat.songs = append(cat.songs, compactSong{
			id:         raw.ID,
			nameOff:    nameOff,
			artistOff:  artOff,
			nPlaylists: npl,
			logPop:     logPop,
			nameLen:    uint16(len(nStr)),
			artistLen:  uint16(len(aStr)),
			tags:       tagIDs,
			langID:     langID,
			flags:      flags,
		})

		nt := NormalizeTitle(nStr)
		if nt != "" {
			cat.normIdx.append(fnv64a(nt), rowIdx)
		}
		if bk := baseKey(nt); bk != "" {
			cat.baseIdx.append(fnv64a(bk), rowIdx)
		}
		for _, art := range SplitArtists(aStr) {
			if art != "" && art != "未知艺人" {
				cat.artistIdx.append(fnv64a(art), rowIdx)
			}
		}
	}

	// Copy contiguous byte arenas into compact immutable strings and free builder buffers early
	cat.nameBlob = nameBuf.String()
	nameBuf = bytes.Buffer{}
	cat.artistBlob = artistBuf.String()
	artistBuf = bytes.Buffer{}

	sort.Sort(hashIndexSorter{idx: &cat.normIdx, songs: cat.songs})
	sort.Sort(hashIndexSorter{idx: &cat.baseIdx, songs: cat.songs})
	sort.Sort(hashIndexSorter{idx: &cat.artistIdx, songs: cat.songs})

	sortDescByPop := func(rows []int32, capLen int) []int32 {
		if len(rows) > 1 {
			sort.SliceStable(rows, func(a, b int) bool {
				return cat.songs[rows[a]].nPlaylists > cat.songs[rows[b]].nPlaylists
			})
		}
		if capLen > 0 && len(rows) > capLen {
			cp := make([]int32, capLen)
			copy(cp, rows[:capLen])
			return cp
		}
		return rows
	}

	for k, rows := range cat.byTag {
		cat.byTag[k] = sortDescByPop(rows, 3000)
	}
	for k, rows := range cat.topByLang {
		cat.topByLang[k] = sortDescByPop(rows, 2000)
	}

	return cat, nil
}

// Len returns the number of songs in the catalog.
func (c *Catalog) Len() int {
	if c == nil {
		return 0
	}
	return len(c.songs)
}

func (c *Catalog) validRow(row int) bool {
	return c != nil && row >= 0 && row < len(c.songs)
}

// SongID returns the external dataset song ID for row.
func (c *Catalog) SongID(row int) int64 {
	if !c.validRow(row) {
		return 0
	}
	return c.songs[row].id
}

// Name returns the zero-allocation song title slice for row.
func (c *Catalog) Name(row int) string {
	if !c.validRow(row) {
		return ""
	}
	s := &c.songs[row]
	if s.nameLen == 0 {
		return ""
	}
	return c.nameBlob[s.nameOff : s.nameOff+uint32(s.nameLen)]
}

// Artist returns the zero-allocation artist string slice for row.
func (c *Catalog) Artist(row int) string {
	if !c.validRow(row) {
		return ""
	}
	s := &c.songs[row]
	if s.artistLen == 0 {
		return ""
	}
	return c.artistBlob[s.artistOff : s.artistOff+uint32(s.artistLen)]
}

// Language returns the interned language label for row.
func (c *Catalog) Language(row int) string {
	if !c.validRow(row) {
		return ""
	}
	lid := int(c.songs[row].langID)
	if lid <= 0 || lid >= len(c.langTable) {
		return ""
	}
	return c.langTable[lid]
}

// LangID returns the compact uint8 language identifier for row (0 if unset).
func (c *Catalog) LangID(row int) uint8 {
	if !c.validRow(row) {
		return 0
	}
	return c.songs[row].langID
}

// LangIDFor maps a language string to its compact uint8 identifier.
func (c *Catalog) LangIDFor(lang string) (uint8, bool) {
	if c == nil || lang == "" {
		return 0, false
	}
	id, ok := c.langToID[lang]
	return id, ok
}

// NumLangs returns 1 + number of distinct interned languages (valid LangID slice bound).
func (c *Catalog) NumLangs() int {
	if c == nil {
		return 1
	}
	return len(c.langTable)
}

// NPlaylists returns the playlist co-occurrence count for row.
func (c *Catalog) NPlaylists(row int) int {
	if !c.validRow(row) {
		return 0
	}
	return int(c.songs[row].nPlaylists)
}

// LogPop returns precomputed log1p(NPlaylists) for row.
func (c *Catalog) LogPop(row int) float32 {
	if !c.validRow(row) {
		return 0
	}
	return c.songs[row].logPop
}

// IsFanfic reports whether row is flagged as cover/DJ/remix/fanfic.
func (c *Catalog) IsFanfic(row int) bool {
	if !c.validRow(row) {
		return false
	}
	return (c.songs[row].flags & flagFanfic) != 0
}

// TopTags returns the tag slice for row.
func (c *Catalog) TopTags(row int) []string {
	if !c.validRow(row) {
		return nil
	}
	s := &c.songs[row]
	var out []string
	for _, tid := range s.tags {
		if tid == 0 || int(tid) >= len(c.tagTable) {
			break
		}
		out = append(out, c.tagTable[tid])
	}
	return out
}

// PrimaryArtist returns the normalized lead artist for row.
func (c *Catalog) PrimaryArtist(row int) string {
	return ExtractPrimaryArtist(c.Artist(row))
}

// BaseTitle returns the normalized stripped base title for row.
func (c *Catalog) BaseTitle(row int) string {
	return StripBaseTitle(NormalizeTitle(c.Name(row)))
}

// SongView materializes a full Song struct for cold-path API/response callers.
func (c *Catalog) SongView(row int) Song {
	if !c.validRow(row) {
		return Song{}
	}
	name := c.Name(row)
	art := c.Artist(row)
	nt := NormalizeTitle(name)
	return Song{
		ID:            c.SongID(row),
		Name:          name,
		Artist:        art,
		Language:      c.Language(row),
		NPlaylists:    c.NPlaylists(row),
		TopTags:       c.TopTags(row),
		NormTitle:     nt,
		BaseTitle:     StripBaseTitle(nt),
		PrimaryArtist: ExtractPrimaryArtist(art),
		LogPop:        c.LogPop(row),
		IsFanfic:      c.IsFanfic(row),
	}
}

// RowsByArtist returns all catalog row indexes credited to artist (sorted descending by NPlaylists).
func (c *Catalog) RowsByArtist(artist string) []int {
	if c == nil || artist == "" {
		return nil
	}
	q := strings.TrimSpace(strings.ToLower(strings.ReplaceAll(artist, "\u00a0", " ")))
	if q == "" || q == "未知艺人" {
		return nil
	}
	cands := c.artistIdx.lookup(fnv64a(q))
	if len(cands) == 0 {
		return nil
	}
	out := make([]int, 0, len(cands))
	for _, r32 := range cands {
		r := int(r32)
		for _, a := range SplitArtists(c.Artist(r)) {
			if a == q {
				out = append(out, r)
				break
			}
		}
	}
	return out
}

// RowsByTag returns up to 3000 top row indexes for tag sorted descending by NPlaylists.
func (c *Catalog) RowsByTag(tag string) []int32 {
	if c == nil {
		return nil
	}
	return c.byTag[tag]
}

// TopRowsByLang returns up to 2000 top row indexes for lang sorted descending by NPlaylists.
func (c *Catalog) TopRowsByLang(lang string) []int32 {
	if c == nil {
		return nil
	}
	return c.topByLang[lang]
}

// MatchTitleRows finds all catalog row indexes matching title cleanly via exact normalized or base-key index.
func (c *Catalog) MatchTitleRows(title string) []int {
	if c == nil || title == "" {
		return nil
	}
	nt := NormalizeTitle(title)
	if nt == "" {
		return nil
	}
	bk := baseKey(nt)

	var seen map[int]struct{}
	var out []int
	addRow := func(r int) {
		if seen == nil {
			seen = make(map[int]struct{}, 8)
		}
		if _, dup := seen[r]; dup {
			return
		}
		seen[r] = struct{}{}
		out = append(out, r)
	}

	for _, r32 := range c.normIdx.lookup(fnv64a(nt)) {
		r := int(r32)
		if NormalizeTitle(c.Name(r)) == nt {
			addRow(r)
		}
	}
	if bk != "" {
		for _, r32 := range c.baseIdx.lookup(fnv64a(bk)) {
			r := int(r32)
			if baseKey(NormalizeTitle(c.Name(r))) == bk {
				addRow(r)
			}
		}
	}
	return out
}

// LookupTitleWithArtist resolves a normalized song title (with optional artist hint) to the highest-popularity row.
func (c *Catalog) LookupTitleWithArtist(titleNorm, artistHint string) (int, bool) {
	if c == nil || titleNorm == "" {
		return -1, false
	}
	hint := strings.TrimSpace(strings.ToLower(artistHint))

	normBest := -1
	normContainsBest := -1
	for _, r32 := range c.normIdx.lookup(fnv64a(titleNorm)) {
		r := int(r32)
		if NormalizeTitle(c.Name(r)) != titleNorm {
			continue
		}
		if normBest < 0 {
			normBest = r
		}
		if hint != "" {
			if c.PrimaryArtist(r) == hint {
				return r, true
			}
			if normContainsBest < 0 && strings.Contains(strings.ToLower(c.Artist(r)), hint) {
				normContainsBest = r
			}
		} else {
			return normBest, true
		}
	}
	if normContainsBest >= 0 {
		return normContainsBest, true
	}
	if normBest >= 0 {
		return normBest, true
	}

	bt := StripBaseTitle(titleNorm)
	bk := strings.ReplaceAll(bt, "·", "")
	if bk == "" {
		return -1, false
	}

	baseBest := -1
	baseContainsBest := -1
	for _, r32 := range c.baseIdx.lookup(fnv64a(bk)) {
		r := int(r32)
		rowBT := c.BaseTitle(r)
		if rowBT != bt && strings.ReplaceAll(rowBT, "·", "") != bk {
			continue
		}
		if baseBest < 0 {
			baseBest = r
		}
		if hint != "" {
			if c.PrimaryArtist(r) == hint {
				return r, true
			}
			if baseContainsBest < 0 && strings.Contains(strings.ToLower(c.Artist(r)), hint) {
				baseContainsBest = r
			}
		} else if rowBT == bt {
			return r, true
		}
	}
	if baseContainsBest >= 0 {
		return baseContainsBest, true
	}
	if baseBest >= 0 {
		return baseBest, true
	}
	return -1, false
}

// ResolveSong attempts to match a single free-form song query ("Title - Artist", "Artist《Title》", "Title Artist", or "Title") to a row index.
func (c *Catalog) ResolveSong(rawQuery string, allowSubstringFallback bool) (int, bool) {
	if c == nil {
		return -1, false
	}
	raw := strings.TrimSpace(strings.ReplaceAll(rawQuery, "\u00a0", " "))
	if raw == "" {
		return -1, false
	}

	if pos := strings.LastIndex(raw, " - "); pos > 0 {
		titlePart := NormalizeTitle(raw[:pos])
		artistPart := strings.TrimSpace(strings.ToLower(raw[pos+3:]))
		if titlePart != "" && artistPart != "" {
			if ci, ok := c.LookupTitleWithArtist(titlePart, artistPart); ok {
				return ci, true
			}
		}
	}

	nt := NormalizeTitle(raw)
	if ci, ok := c.LookupTitleWithArtist(nt, ""); ok {
		return ci, true
	}

	if m := quotedTitleRe.FindStringSubmatch(raw); len(m) == 2 {
		inner := NormalizeTitle(m[1])
		if ci, ok := c.LookupTitleWithArtist(inner, ""); ok {
			return ci, true
		}
		outside := NormalizeTitle(strings.TrimSpace(quotedTitleRe.ReplaceAllString(raw, " ")))
		if len([]rune(outside)) >= 2 {
			if ci, ok := c.LookupTitleWithArtist(outside, ""); ok {
				return ci, true
			}
		}
	}

	bt := StripBaseTitle(nt)
	if spPos := strings.LastIndexByte(bt, ' '); spPos > 0 {
		head := strings.TrimSpace(bt[:spPos])
		tail := strings.TrimSpace(bt[spPos+1:])
		if head != "" && tail != "" && (hasNonASCII(head) || hasNonASCII(tail)) && len([]rune(head)) >= 2 {
			if ci, ok := c.LookupTitleWithArtist(head, tail); ok {
				return ci, true
			}
		}
	}

	if allowSubstringFallback && len([]rune(bt)) >= 2 && len([]rune(bt)) <= 20 && !strings.Contains(bt, " ") {
		bestIdx := -1
		bestPop := -1
		nSongs := len(c.songs)
		for i := 0; i < nSongs; i++ {
			if strings.Contains(NormalizeTitle(c.Name(i)), bt) {
				if npl := c.NPlaylists(i); npl > bestPop {
					bestPop = npl
					bestIdx = i
				}
			}
		}
		if bestIdx >= 0 {
			return bestIdx, true
		}
	}

	return -1, false
}

func (c *Catalog) resolveSongs(inputs []string, allowSub bool) []int {
	if c == nil {
		return nil
	}
	seen := make(map[int]struct{}, len(inputs))
	rows := make([]int, 0, len(inputs))
	for _, raw := range inputs {
		if idx, ok := c.ResolveSong(raw, allowSub); ok {
			if _, dup := seen[idx]; !dup {
				seen[idx] = struct{}{}
				rows = append(rows, idx)
			}
		}
	}
	return rows
}

// ResolveFavorites maps a list of favorite song strings to deduplicated catalog row indexes.
func (c *Catalog) ResolveFavorites(inputs []string) []int {
	return c.resolveSongs(inputs, len(inputs) <= 20)
}

// ResolveSongsExact maps song strings to deduplicated catalog row indexes without substring fallback scanning.
func (c *Catalog) ResolveSongsExact(inputs []string) []int {
	return c.resolveSongs(inputs, false)
}

// CollectSeenTitles extracts normalized and base title variants from free-form song strings for leak-free filtering.
func CollectSeenTitles(inputs []string, seen map[string]struct{}) {
	for _, fav := range inputs {
		raw := strings.TrimSpace(strings.ReplaceAll(fav, "\u00a0", " "))
		if raw == "" {
			continue
		}
		if pos := strings.LastIndex(raw, " - "); pos > 0 {
			nt := NormalizeTitle(raw[:pos])
			if nt != "" {
				seen[nt] = struct{}{}
				seen[strings.ReplaceAll(nt, "·", "")] = struct{}{}
				bt := StripBaseTitle(nt)
				seen[bt] = struct{}{}
				seen[strings.ReplaceAll(bt, "·", "")] = struct{}{}
			}
		}
		nt := NormalizeTitle(raw)
		if nt != "" {
			seen[nt] = struct{}{}
			seen[strings.ReplaceAll(nt, "·", "")] = struct{}{}
			bt := StripBaseTitle(nt)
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
			inner := NormalizeTitle(m[1])
			if inner != "" {
				seen[inner] = struct{}{}
				seen[StripBaseTitle(inner)] = struct{}{}
			}
		}
	}
}

// Search performs ranked substring search over song titles and artists, prioritizing higher popularity.
func (c *Catalog) Search(query string, limit int) []int {
	if c == nil {
		return nil
	}
	if limit <= 0 {
		limit = 20
	}
	q := NormalizeTitle(query)
	if q == "" {
		return nil
	}

	type hit struct {
		idx   int
		score int
	}
	var hits []hit
	nSongs := len(c.songs)
	for i := 0; i < nSongs; i++ {
		if c.IsFanfic(i) {
			continue
		}
		nt := NormalizeTitle(c.Name(i))
		art := c.Artist(i)
		artLower := strings.ToLower(strings.ReplaceAll(art, "\u00a0", " "))

		matchTitle := strings.Contains(nt, q)
		matchArt := strings.Contains(artLower, q)
		if !matchTitle && !matchArt {
			continue
		}

		npl := c.NPlaylists(i)
		sc := 0
		if nt == q || (matchTitle && StripBaseTitle(nt) == q) {
			sc = 10000 + npl
		} else if matchArt && ExtractPrimaryArtist(art) == q {
			sc = 6000 + npl
		} else if strings.HasPrefix(nt, q) {
			sc = 4000 + npl
		} else {
			sc = 1000 + npl
		}
		hits = append(hits, hit{idx: i, score: sc})
	}
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].score != hits[j].score {
			return hits[i].score > hits[j].score
		}
		return hits[i].idx < hits[j].idx
	})
	if len(hits) > limit {
		hits = hits[:limit]
	}
	out := make([]int, len(hits))
	for i, h := range hits {
		out[i] = h.idx
	}
	return out
}
