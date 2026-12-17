package catalog

import (
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func f32ToF16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x7FFFFF
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant = (mant | 0x800000) >> uint(1-exp)
		return sign | uint16((mant+0x1000)>>13)
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}

func writeFixture(t *testing.T, dir string, dtype uint32, dim int, songs []Song, vecs [][]float32) (string, string) {
	t.Helper()
	catPath := filepath.Join(dir, "cat.json.gz")
	cf, err := os.Create(catPath)
	if err != nil {
		t.Fatal(err)
	}
	gz := gzip.NewWriter(cf)
	if err := json.NewEncoder(gz).Encode(songs); err != nil {
		t.Fatal(err)
	}
	_ = gz.Close()
	_ = cf.Close()

	idxName := "idx_fp16.bin"
	if dtype == DTypeInt8 {
		idxName = "idx_int8.bin"
	}
	idxPath := filepath.Join(dir, idxName)
	f, err := os.Create(idxPath)
	if err != nil {
		t.Fatal(err)
	}
	var hdr [24]byte
	copy(hdr[:8], maudMagic)
	binary.LittleEndian.PutUint32(hdr[8:12], 1)
	binary.LittleEndian.PutUint32(hdr[12:16], uint32(len(songs)))
	binary.LittleEndian.PutUint32(hdr[16:20], uint32(dim))
	binary.LittleEndian.PutUint32(hdr[20:24], dtype)
	_, _ = f.Write(hdr[:])

	if dtype == DTypeFP16 {
		buf := make([]byte, len(songs)*dim*2)
		for r, v := range vecs {
			for j := 0; j < dim; j++ {
				binary.LittleEndian.PutUint16(buf[(r*dim+j)*2:], f32ToF16Bits(v[j]))
			}
		}
		_, _ = f.Write(buf)
	} else {
		scales := make([]byte, len(songs)*4)
		q := make([]byte, len(songs)*dim)
		for r, v := range vecs {
			var maxAbs float32
			for _, x := range v {
				if ax := float32(math.Abs(float64(x))); ax > maxAbs {
					maxAbs = ax
				}
			}
			sc := maxAbs / 127.0
			if maxAbs == 0 {
				sc = 0
			} else if sc < 1e-8 {
				sc = 1e-8
			}
			binary.LittleEndian.PutUint32(scales[r*4:], math.Float32bits(sc))
			for j := 0; j < dim; j++ {
				if sc == 0 {
					q[r*dim+j] = 0
					continue
				}
				val := math.Round(float64(v[j] / sc))
				if val > 127 {
					val = 127
				} else if val < -127 {
					val = -127
				}
				q[r*dim+j] = byte(int8(val))
			}
		}
		_, _ = f.Write(scales)
		_, _ = f.Write(q)
	}
	_ = f.Close()
	return catPath, idxPath
}

func basis(dim, a, b int, w float32) []float32 {
	v := make([]float32, dim)
	v[a] = 1.0
	if b >= 0 {
		v[b] = w
	}
	NormalizeInPlace(v)
	return v
}

func TestInt8VsFP16ParityAndZeroRow(t *testing.T) {
	dir := t.TempDir()
	dim := 16
	songs := []Song{
		{ID: 1, Name: "晴天", Artist: "周杰伦", Language: "zh", NPlaylists: 50, TopTags: []string{"华语", "流行"}},
		{ID: 2, Name: "西厢寻他 (DJ阿远版)", Artist: "伯爵Johnny", Language: "zh", NPlaylists: 20, TopTags: []string{"古风"}},
		{ID: 3, Name: "七里香", Artist: "周杰伦", Language: "zh", NPlaylists: 45, TopTags: []string{"华语", "怀旧"}},
		{ID: 4, Name: "无向量曲目", Artist: "未知", Language: "zh", NPlaylists: 1},
	}
	vecs := [][]float32{
		basis(dim, 0, 1, 0.35),
		basis(dim, 2, 3, 0.4),
		basis(dim, 0, 2, 0.25),
		make([]float32, dim), // zero row
	}

	catPath, fp16Path := writeFixture(t, dir, DTypeFP16, dim, songs, vecs)
	_, int8Path := writeFixture(t, dir, DTypeInt8, dim, songs, vecs)

	cat, err := LoadCatalog(catPath)
	if err != nil {
		t.Fatal(err)
	}
	idxFP16, err := LoadVectorIndex(fp16Path, len(songs))
	if err != nil {
		t.Fatal(err)
	}
	idxInt8, err := LoadVectorIndex(int8Path, len(songs))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = idxInt8.Close() }()

	if !idxInt8.IsStreamingInt8() {
		t.Fatalf("expected idxInt8.IsStreamingInt8() == true")
	}
	if idxInt8.HasRow(3) || idxFP16.HasRow(3) {
		t.Fatalf("expected zero row to have HasRow=false")
	}
	if !idxInt8.HasRow(0) || !idxFP16.HasRow(0) {
		t.Fatalf("expected row 0 to have HasRow=true")
	}

	q := basis(dim, 0, 1, 0.30)
	chunk, err := idxInt8.ReadInt8Chunk(0, 3, nil)
	if err != nil || len(chunk) != 3*dim {
		t.Fatalf("ReadInt8Chunk failed: len=%d err=%v", len(chunk), err)
	}
	for r := 0; r < 3; r++ {
		d1 := idxFP16.DotRow(r, q)
		d2 := idxInt8.DotRow(r, q)
		d3 := DotInt8Bytes(chunk[r*dim:(r+1)*dim], idxInt8.Scales[r], q)
		if math.Abs(float64(d1-d2)) >= 0.02 || math.Abs(float64(d2-d3)) > 1e-6 {
			t.Fatalf("row %d dot parity drift: fp16=%f int8=%f stream=%f", r, d1, d2, d3)
		}
	}

	// Pairwise cosine similarity check
	pairFP := idxFP16.DotPair(0, 2)
	pairI8 := idxInt8.DotPair(0, 2)
	if math.Abs(float64(pairFP-pairI8)) >= 0.02 {
		t.Fatalf("pairwise dot parity drift: fp16=%f int8=%f", pairFP, pairI8)
	}

	// Fanfic DJ detection, fuzzy resolution, inverted lookups, and search
	if !cat.IsFanfic(1) {
		t.Fatalf("expected DJ variant %q to be flagged IsFanfic", cat.Name(1))
	}
	if cat.IsFanfic(0) {
		t.Fatalf("unexpected fanfic flag on %q", cat.Name(0))
	}
	if artRows := cat.RowsByArtist("周杰伦"); len(artRows) != 2 || artRows[0] != 0 || artRows[1] != 2 {
		t.Fatalf("unexpected RowsByArtist(周杰伦): %v", artRows)
	}
	if titleRows := cat.MatchTitleRows("晴天"); len(titleRows) != 1 || titleRows[0] != 0 {
		t.Fatalf("unexpected MatchTitleRows(晴天): %v", titleRows)
	}

	rows := cat.ResolveFavorites([]string{"周杰伦《晴天》", "七里香 - 周杰伦"})
	if len(rows) != 2 || rows[0] != 0 || rows[1] != 2 {
		t.Fatalf("unexpected resolve rows: %v", rows)
	}

	hits := cat.Search("周杰伦", 5)
	if len(hits) != 2 {
		t.Fatalf("expected 2 non-fanfic Jay Chou search hits, got %v", hits)
	}

	// Artist splitting consistency & dot/kmeans bounds safety
	if got := SplitArtists("周杰伦/费玉清, 歌手甲、歌手乙; AC/DC"); len(got) != 5 || got[0] != "周杰伦" || got[1] != "费玉清" || got[4] != "ac/dc" {
		t.Fatalf("unexpected SplitArtists: %v", got)
	}
	if got := ExtractPrimaryArtist("周杰伦/费玉清"); got != "周杰伦" {
		t.Fatalf("unexpected ExtractPrimaryArtist: %q", got)
	}
	// Longer query vector than dim must clamp safely without panicking
	longerQ := make([]float32, dim+16)
	longerQ[0] = 1.0
	_ = idxInt8.DotRow(0, longerQ)
	// WeightedSphericalKMeans with iters <= 0 must not return zero weights
	ctrs, wts := WeightedSphericalKMeans([][]float32{q, q, q}, []float32{1, 1, 1}, dim, 2, 0)
	if len(ctrs) != 2 || wts[0]+wts[1] <= 0 {
		t.Fatalf("unexpected WeightedSphericalKMeans(iters=0): ctrs=%d wts=%v", len(ctrs), wts)
	}
}
