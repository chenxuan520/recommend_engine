package catalog

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sync"
)

const maudMagic = "MAUD01\x00\x00"

const (
	DTypeFP16 uint32 = 1
	DTypeInt8 uint32 = 2
)

// VectorIndex holds metadata and vectors for a 256D embedding matrix.
// DTypeInt8 indexes stream vectors on demand from disk via lock-free ReadAt (pread),
// keeping only per-row float32 scales and a 1-bit HasRow bitset in RAM (~1.4 MiB per 344k index).
type VectorIndex struct {
	Path       string
	NumSongs   int
	Dim        int
	DType      uint32
	Scales     []float32 // per-row pre-normalized scale when DType == DTypeInt8
	FVecs      []float32 // populated in-memory when DType == DTypeFP16
	hasVecBits []uint64  // 1 bit per row: false for zero-norm / uncovered rows
	file       *os.File  // kept open read-only for DTypeInt8 pread streaming
	dataOffset int64     // byte offset where Int8 matrix rows begin
}

var (
	indexCacheMu sync.Mutex
	indexCache   = make(map[string]*VectorIndex)
)

// LoadVectorIndexCached loads a MAUD01 index once per file path and shares it read-only across callers.
func LoadVectorIndexCached(indexPath string, expectedSongs int) (*VectorIndex, error) {
	key := filepath.Clean(indexPath)
	indexCacheMu.Lock()
	defer indexCacheMu.Unlock()

	if idx, ok := indexCache[key]; ok {
		if expectedSongs > 0 && idx.NumSongs != expectedSongs {
			return nil, fmt.Errorf("index %s has %d songs, expected %d", indexPath, idx.NumSongs, expectedSongs)
		}
		return idx, nil
	}
	idx, err := LoadVectorIndex(indexPath, expectedSongs)
	if err != nil {
		return nil, err
	}
	indexCache[key] = idx
	return idx, nil
}

// LoadVectorIndex opens a MAUD01 binary index. DTypeInt8 files are scanned once in 4096-row chunks
// to bake L2 norms into Scales, then streamed on demand via ReadAt without storing Int8 arrays on the Go heap.
func LoadVectorIndex(indexPath string, expectedSongs int) (*VectorIndex, error) {
	f, err := os.Open(indexPath)
	if err != nil {
		return nil, fmt.Errorf("open vector index %s: %w", indexPath, err)
	}
	keepOpen := false
	defer func() {
		if !keepOpen {
			_ = f.Close()
		}
	}()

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
	if expectedSongs > 0 && numSongs != expectedSongs {
		return nil, fmt.Errorf("index %s length mismatch: has %d songs, catalog has %d", indexPath, numSongs, expectedSongs)
	}

	idx := &VectorIndex{
		Path:       filepath.Clean(indexPath),
		NumSongs:   numSongs,
		Dim:        dim,
		DType:      dtype,
		hasVecBits: make([]uint64, (numSongs+63)/64),
	}

	switch dtype {
	case DTypeFP16:
		raw := make([]byte, numSongs*dim*2)
		if _, err := io.ReadFull(f, raw); err != nil {
			return nil, fmt.Errorf("read fp16 body: %w", err)
		}
		vecs := make([]float32, numSongs*dim)
		for i := 0; i < numSongs*dim; i++ {
			bits := binary.LittleEndian.Uint16(raw[i*2 : i*2+2])
			vecs[i] = float16ToFloat32(bits)
		}
		for r := 0; r < numSongs; r++ {
			row := vecs[r*dim : (r+1)*dim]
			if NormalizeInPlace(row) {
				idx.setHasRow(r)
			}
		}
		idx.FVecs = vecs

	case DTypeInt8:
		dataOffset := int64(24) + int64(numSongs)*4
		expectedSize := dataOffset + int64(numSongs)*int64(dim)
		st, err := f.Stat()
		if err != nil {
			return nil, fmt.Errorf("stat int8 index %s: %w", indexPath, err)
		}
		if st.Size() < expectedSize {
			return nil, fmt.Errorf("truncated int8 index %s: size=%d expected>=%d", indexPath, st.Size(), expectedSize)
		}

		scaleBytes := make([]byte, numSongs*4)
		if _, err := io.ReadFull(f, scaleBytes); err != nil {
			return nil, fmt.Errorf("read int8 scales: %w", err)
		}
		scales := make([]float32, numSongs)

		const chunkRows = 4096
		chunkBuf := make([]byte, chunkRows*dim)
		for start := 0; start < numSongs; start += chunkRows {
			rows := numSongs - start
			if rows > chunkRows {
				rows = chunkRows
			}
			nBytes := rows * dim
			if _, err := io.ReadFull(f, chunkBuf[:nBytes]); err != nil {
				return nil, fmt.Errorf("read int8 vectors at row %d: %w", start, err)
			}
			for local := 0; local < rows; local++ {
				r := start + local
				sc := math.Float32frombits(binary.LittleEndian.Uint32(scaleBytes[r*4 : r*4+4]))
				off := local * dim
				var sumSq float64
				for j := 0; j < dim; j++ {
					q := int8(chunkBuf[off+j])
					if q != 0 {
						fq := float64(q)
						sumSq += fq * fq
					}
				}
				// Pre-bake inverse L2 norm into row scale so DotInt8Bytes / DotRow yields cosine similarity directly.
				if sc > 1e-7 && sumSq > 1e-12 {
					norm := math.Sqrt(sumSq) * float64(sc)
					scales[r] = float32(float64(sc) / norm)
					idx.setHasRow(r)
				} else {
					scales[r] = 0
				}
			}
		}
		idx.Scales = scales
		idx.file = f
		idx.dataOffset = dataOffset
		keepOpen = true

	default:
		return nil, fmt.Errorf("unsupported MAUD01 dtype: %d", dtype)
	}

	return idx, nil
}

func (idx *VectorIndex) setHasRow(row int) {
	if row >= 0 && row < idx.NumSongs {
		idx.hasVecBits[row>>6] |= uint64(1) << uint(row&63)
	}
}

// HasRow reports whether row has a non-zero embedding vector in this index.
func (idx *VectorIndex) HasRow(row int) bool {
	if idx == nil || row < 0 || row >= idx.NumSongs {
		return false
	}
	return (idx.hasVecBits[row>>6] & (uint64(1) << uint(row&63))) != 0
}

// Close closes the underlying file handle for streaming DTypeInt8 indexes.
func (idx *VectorIndex) Close() error {
	if idx != nil && idx.file != nil {
		f := idx.file
		idx.file = nil
		return f.Close()
	}
	return nil
}

// IsStreamingInt8 reports whether this index streams Int8 vectors from disk via ReadAt.
func (idx *VectorIndex) IsStreamingInt8() bool {
	return idx != nil && idx.DType == DTypeInt8 && idx.file != nil
}

// ReadInt8Chunk reads contiguous quantized rows [lo, hi) from disk into buf using lock-free pread.
func (idx *VectorIndex) ReadInt8Chunk(lo, hi int, buf []byte) ([]byte, error) {
	if idx == nil || idx.file == nil {
		return nil, fmt.Errorf("streaming index file not open")
	}
	if lo < 0 || hi > idx.NumSongs || lo >= hi {
		return nil, fmt.Errorf("invalid chunk range [%d, %d) for numSongs=%d", lo, hi, idx.NumSongs)
	}
	nBytes := (hi - lo) * idx.Dim
	if cap(buf) < nBytes {
		buf = make([]byte, nBytes)
	} else {
		buf = buf[:nBytes]
	}
	off := idx.dataOffset + int64(lo)*int64(idx.Dim)
	if _, err := idx.file.ReadAt(buf, off); err != nil {
		return nil, err
	}
	return buf, nil
}

func (idx *VectorIndex) readRowBytes(row int, dst []byte) ([]byte, bool) {
	if idx.file == nil {
		return nil, false
	}
	if cap(dst) < idx.Dim {
		dst = make([]byte, idx.Dim)
	} else {
		dst = dst[:idx.Dim]
	}
	off := idx.dataOffset + int64(row)*int64(idx.Dim)
	if _, err := idx.file.ReadAt(dst, off); err != nil {
		return nil, false
	}
	return dst, true
}

// DotInt8Bytes computes scale * dot(int8(qRow), query) with 8-way unrolling and zero heap allocations.
func DotInt8Bytes(qRow []byte, scale float32, query []float32) float32 {
	if scale == 0 {
		return 0
	}
	var s float32
	n := len(qRow)
	if len(query) < n {
		n = len(query)
	}
	i := 0
	for ; i+7 < n; i += 8 {
		s += float32(int8(qRow[i]))*query[i] +
			float32(int8(qRow[i+1]))*query[i+1] +
			float32(int8(qRow[i+2]))*query[i+2] +
			float32(int8(qRow[i+3]))*query[i+3] +
			float32(int8(qRow[i+4]))*query[i+4] +
			float32(int8(qRow[i+5]))*query[i+5] +
			float32(int8(qRow[i+6]))*query[i+6] +
			float32(int8(qRow[i+7]))*query[i+7]
	}
	for ; i < n; i++ {
		s += float32(int8(qRow[i])) * query[i]
	}
	return scale * s
}

// DotRow returns the cosine similarity between row r and an L2-normalized query vector.
func (idx *VectorIndex) DotRow(row int, query []float32) float32 {
	if !idx.HasRow(row) {
		return 0
	}
	dim := idx.Dim
	if idx.DType == DTypeFP16 {
		base := row * dim
		return DotFloat32(idx.FVecs[base:base+dim], query)
	}
	sc := idx.Scales[row]
	if sc == 0 {
		return 0
	}
	var stackBuf [256]byte
	raw, ok := idx.readRowBytes(row, stackBuf[:])
	if !ok {
		return 0
	}
	return DotInt8Bytes(raw, sc, query)
}

// CopyVector materializes row r into dst (allocating if dst is too small) as an L2-normalized float32 slice.
func (idx *VectorIndex) CopyVector(row int, dst []float32) ([]float32, bool) {
	if !idx.HasRow(row) {
		return dst, false
	}
	dim := idx.Dim
	if cap(dst) < dim {
		dst = make([]float32, dim)
	} else {
		dst = dst[:dim]
	}
	if idx.DType == DTypeFP16 {
		base := row * dim
		copy(dst, idx.FVecs[base:base+dim])
		return dst, true
	}
	sc := idx.Scales[row]
	if sc == 0 {
		return dst, false
	}
	var stackBuf [256]byte
	raw, ok := idx.readRowBytes(row, stackBuf[:])
	if !ok {
		return dst, false
	}
	for j := 0; j < dim; j++ {
		dst[j] = float32(int8(raw[j])) * sc
	}
	return dst, NormalizeInPlace(dst)
}

// DotPair returns the cosine similarity between two rows in the index.
func (idx *VectorIndex) DotPair(rowA, rowB int) float32 {
	if !idx.HasRow(rowA) || !idx.HasRow(rowB) {
		return 0
	}
	dim := idx.Dim
	if idx.DType == DTypeFP16 {
		baseA := rowA * dim
		baseB := rowB * dim
		return DotFloat32(idx.FVecs[baseA:baseA+dim], idx.FVecs[baseB:baseB+dim])
	}
	sc := idx.Scales[rowA] * idx.Scales[rowB]
	if sc == 0 {
		return 0
	}
	var stackA, stackB [256]byte
	ra, okA := idx.readRowBytes(rowA, stackA[:])
	if !okA {
		return 0
	}
	rb, okB := idx.readRowBytes(rowB, stackB[:])
	if !okB {
		return 0
	}
	var acc int32
	i := 0
	for ; i+7 < dim; i += 8 {
		acc += int32(int8(ra[i]))*int32(int8(rb[i])) +
			int32(int8(ra[i+1]))*int32(int8(rb[i+1])) +
			int32(int8(ra[i+2]))*int32(int8(rb[i+2])) +
			int32(int8(ra[i+3]))*int32(int8(rb[i+3])) +
			int32(int8(ra[i+4]))*int32(int8(rb[i+4])) +
			int32(int8(ra[i+5]))*int32(int8(rb[i+5])) +
			int32(int8(ra[i+6]))*int32(int8(rb[i+6])) +
			int32(int8(ra[i+7]))*int32(int8(rb[i+7]))
	}
	for ; i < dim; i++ {
		acc += int32(int8(ra[i])) * int32(int8(rb[i]))
	}
	return float32(acc) * sc
}

// DotFloat32 computes the inner product of two equal-length float32 vectors with 8-way unrolling.
func DotFloat32(a, b []float32) float32 {
	var s float32
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	i := 0
	for ; i+7 < n; i += 8 {
		s += a[i]*b[i] + a[i+1]*b[i+1] + a[i+2]*b[i+2] + a[i+3]*b[i+3] +
			a[i+4]*b[i+4] + a[i+5]*b[i+5] + a[i+6]*b[i+6] + a[i+7]*b[i+7]
	}
	for ; i < n; i++ {
		s += a[i] * b[i]
	}
	return s
}

// NormalizeInPlace L2-normalizes v in place and returns false if its norm is near zero.
func NormalizeInPlace(v []float32) bool {
	var sumSq float64
	for _, x := range v {
		sumSq += float64(x) * float64(x)
	}
	if sumSq <= 1e-12 {
		return false
	}
	inv := float32(1.0 / math.Sqrt(sumSq))
	for i := range v {
		v[i] *= inv
	}
	return true
}

func float16ToFloat32(bits uint16) float32 {
	sign := uint32(bits&0x8000) << 16
	exp := (bits >> 10) & 0x1F
	mant := bits & 0x03FF
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		expVal := int32(-14)
		for (mant & 0x0400) == 0 {
			mant <<= 1
			expVal--
		}
		mant &= 0x03FF
		newExp := uint32(expVal + 127)
		return math.Float32frombits(sign | (newExp << 23) | (uint32(mant) << 13))
	case 31:
		return math.Float32frombits(sign | 0x7F800000 | (uint32(mant) << 13))
	default:
		newExp := uint32(exp-15+127) << 23
		return math.Float32frombits(sign | newExp | (uint32(mant) << 13))
	}
}

// WeightedSphericalKMeans partitions normalized seed vectors into up to k spherical clusters using weighted updates.
func WeightedSphericalKMeans(seedVecs [][]float32, weights []float32, dim, k, iters int) ([][]float32, []float32) {
	n := len(seedVecs)
	if n == 0 || k <= 0 {
		return nil, nil
	}
	if iters <= 0 {
		iters = 1
	}
	if n <= k {
		out := make([][]float32, n)
		cw := make([]float32, n)
		for i, v := range seedVecs {
			cp := make([]float32, dim)
			copy(cp, v)
			out[i] = cp
			if i < len(weights) && weights[i] > 0 {
				cw[i] = weights[i]
			} else {
				cw[i] = 1.0
			}
		}
		return out, cw
	}

	centers := make([][]float32, 0, k)
	first := make([]float32, dim)
	copy(first, seedVecs[0])
	centers = append(centers, first)

	// Deterministic farthest-first K-Means++ initialization
	for c := 1; c < k; c++ {
		bestIdx := 0
		smallestMaxSim := float32(math.MaxFloat32)
		for i, sv := range seedVecs {
			maxSim := float32(-math.MaxFloat32)
			for _, ctr := range centers {
				if d := DotFloat32(sv, ctr); d > maxSim {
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

	assign := make([]int, n)
	cWeights := make([]float32, k)
	for it := 0; it < iters; it++ {
		for i, sv := range seedVecs {
			bestC := 0
			bestSim := float32(-math.MaxFloat32)
			for c, ctr := range centers {
				if d := DotFloat32(sv, ctr); d > bestSim {
					bestSim = d
					bestC = c
				}
			}
			assign[i] = bestC
		}

		sums := make([][]float32, k)
		for c := 0; c < k; c++ {
			sums[c] = make([]float32, dim)
			cWeights[c] = 0
		}
		for i, sv := range seedVecs {
			c := assign[i]
			w := float32(1.0)
			if i < len(weights) && weights[i] > 0 {
				w = weights[i]
			}
			cWeights[c] += w
			for j := 0; j < dim; j++ {
				sums[c][j] += sv[j] * w
			}
		}
		for c := 0; c < k; c++ {
			if cWeights[c] > 0 && NormalizeInPlace(sums[c]) {
				centers[c] = sums[c]
			}
		}
	}
	return centers, cWeights
}
