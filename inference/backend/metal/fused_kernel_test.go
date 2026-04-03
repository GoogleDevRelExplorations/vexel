//go:build metal && darwin && cgo

package metal

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"testing"
	"vexel/inference/tensor"
)

func cpuRMSNorm(x, weight []float32, eps float32) []float32 {
	n := len(x)
	out := make([]float32, n)
	var sumSq float32
	for _, v := range x {
		sumSq += v * v
	}
	rms := float32(1.0 / math.Sqrt(float64(sumSq/float32(n)+eps)))
	for i := range x {
		out[i] = x[i] * rms * weight[i]
	}
	return out
}

func cpuMatVecQ4_0(a []float32, b []byte, m, n, k int) []float32 {
	// a: [k], b: [n, k] (Q4_0)
	out := make([]float32, n)
	blockSize := 32
	bytesPerBlock := 18

	for i := 0; i < n; i++ {
		var sum float32
		bRow := b[i*(k/blockSize*bytesPerBlock):]
		for blk := 0; blk < k/blockSize; blk++ {
			blockPtr := bRow[blk*bytesPerBlock:]
			scaleVal := binary.LittleEndian.Uint16(blockPtr[0:2])
			scale := q4_f16_to_f32_cpu(scaleVal)

            // Q4_0 Layout: 
            // 16 bytes of nibbles. 
            // byte[j] low nibble = w[j], high nibble = w[j+16]
			for j := 0; j < 16; j++ {
				byteVal := blockPtr[2+j]
                
                // Low nibble -> w[j]
				valLow := scale * (float32(byteVal & 0x0F) - 8.0)
				sum += a[blk*blockSize+j] * valLow

                // High nibble -> w[j+16]
				valHigh := scale * (float32(byteVal >> 4) - 8.0)
				sum += a[blk*blockSize+j+16] * valHigh
			}
		}
		out[i] = sum
	}
	return out
}

// Re-implement q4_f16_to_f32 for test (or make public in q4_kernel_test.go?)
// Copying simple version for self-containment
func q4_f16_to_f32_cpu(h uint16) float32 {
	sign := (h >> 15) & 0x1
	exp := (h >> 10) & 0x1f
	mant := h & 0x3ff
	if exp == 0 {
		return 0 // Subnormal not handled for simplicity in scale
	}
	return float32(math.Pow(2, float64(exp)-15)) * (1.0 + float32(mant)/1024.0) * float32(1-2*int(sign))
}

func TestFusedRMSNormMatMulQ4_0(t *testing.T) {
	backend, err := NewBackend(0)
	if err != nil {
		t.Skipf("Metal backend not available: %v", err)
	}
	defer backend.Close()

	// Dimensions
	m, n, k := 1, 128, 256 // Small for test
	eps := float32(1e-5)

	// Random Input
	x := make([]float32, k)
	for i := range x {
		x[i] = (rand.Float32() - 0.5) * 2
	}

	// RMSNorm Weights
	normWeight := make([]float32, k)
	for i := range normWeight {
		normWeight[i] = rand.Float32() + 0.5
	}

	// Q4_0 Weights (randomly generated)
	// We need to quantize them properly or just generate random Q4 blocks
	// Generating random Q4 blocks is easier and sufficient for MatMul check
	numBlocks := k / 32
	q4Bytes := n * numBlocks * 18
	weightsQ4 := make([]byte, q4Bytes)
	rand.Read(weightsQ4)
	// Ensure scales are valid (positive, non-zero/subnormal for simplicity)
	for i := 0; i < len(weightsQ4); i += 18 {
		// Set scale to 1.0 (0x3C00) to keep math simple, or random
		binary.LittleEndian.PutUint16(weightsQ4[i:], 0x3C00) 
	}

	// Reference Computation
	// 1. RMSNorm
	xNorm := cpuRMSNorm(x, normWeight, eps)
	// 2. MatVec
	expected := cpuMatVecQ4_0(xNorm, weightsQ4, m, n, k)

	// GPU Buffers
	xBuf := backend.Alloc(k * 4)
	wNormBuf := backend.Alloc(k * 4)
	wMatBuf := backend.Alloc(q4Bytes)
	outBuf := backend.Alloc(n * 4)
	defer backend.Free(xBuf)
	defer backend.Free(wNormBuf)
	defer backend.Free(wMatBuf)
	defer backend.Free(outBuf)

	backend.ToDevice(xBuf, float32ToBytes(x))
	backend.ToDevice(wNormBuf, float32ToBytes(normWeight))
	backend.ToDevice(wMatBuf, weightsQ4)

	// Run Fused Kernel
	// Need to add this method to Backend first, but for now we fail compilation if not present
	// This confirms test-first methodology :)
	// We assume interface: MatMulQ4_0_FusedRMSNorm(x, normWeight, wMat, out, m, n, k, eps)
	if fused, ok := interface{}(backend).(interface {
		MatMulQ4_0_FusedRMSNorm(x, normWeight, wMat, out tensor.DevicePtr, m, n, k int, eps float32)
	}); ok {
		fused.MatMulQ4_0_FusedRMSNorm(xBuf, wNormBuf, wMatBuf, outBuf, m, n, k, eps)
	} else {
		t.Fatalf("Backend does not implement MatMulQ4_0_FusedRMSNorm")
	}
	
	backend.Sync()

	// Verify
	outBytes := make([]byte, n*4)
	backend.ToHost(outBytes, outBuf)
	out := bytesToFloat32(outBytes)

	maxDiff := float32(0)
	for i := range expected {
		diff := float32(math.Abs(float64(out[i] - expected[i])))
		if diff > maxDiff {
			maxDiff = diff
		}
	}

	t.Logf("Max Diff: %f", maxDiff)
	if maxDiff > 1e-2 {
		t.Fatalf("Mismatch too large")
	}
}

// TestFusedRMSNormQKV_F16 tests the fused RMSNorm + Q/K/V projection kernel (3→1 dispatch).
// Verifies that a single fused dispatch produces the same FP16 outputs as 3 separate
// FusedRMSNormF16 dispatches at all LLaMA 2 7B dimensions.
func TestFusedRMSNormQKV_F16(t *testing.T) {
	b, err := NewBackend(0)
	if err != nil {
		t.Skipf("Metal backend not available: %v", err)
	}
	defer b.Close()

	if b.matvecQ4FusedRMSNormQKVF16Pipeline == nil {
		t.Skip("Fused QKV F16 pipeline not available")
	}
	if b.matvecQ4FusedRMSNormF16Pipeline == nil {
		t.Skip("FusedRMSNormF16 pipeline not available (needed for reference)")
	}

	configs := []struct {
		name  string
		qDim  int // Q output dimension
		kvDim int // K, V output dimension
		k     int // hidden dimension
	}{
		// Small for debugging
		{"small_128_128_256", 128, 128, 256},
		// LLaMA 2 7B: 32 Q heads, 32 KV heads (MHA), headDim=128
		{"llama2_7b", 4096, 4096, 4096},
		// LLaMA 2 7B GQA variant (e.g. 70B has 8 KV heads)
		{"llama2_gqa", 4096, 1024, 4096},
	}

	eps := float32(1e-5)
	rng := rand.New(rand.NewSource(42))

	for _, cfg := range configs {
		t.Run(cfg.name, func(t *testing.T) {
			k := cfg.k
			qDim := cfg.qDim
			kvDim := cfg.kvDim

			// Random input x [1, K]
			x := make([]float32, k)
			for i := range x {
				x[i] = (rng.Float32() - 0.5) * 2
			}

			// RMSNorm weights [K]
			normWeight := make([]float32, k)
			for i := range normWeight {
				normWeight[i] = rng.Float32() + 0.5
			}

			// Q4_0 weight matrices
			numBlocksPerRow := k / 32
			bytesPerRow := numBlocksPerRow * 18

			wqBytes := make([]byte, qDim*bytesPerRow)
			wkBytes := make([]byte, kvDim*bytesPerRow)
			wvBytes := make([]byte, kvDim*bytesPerRow)
			rng.Read(wqBytes)
			rng.Read(wkBytes)
			rng.Read(wvBytes)

			// Ensure valid scales (1.0 = 0x3C00)
			for _, w := range [][]byte{wqBytes, wkBytes, wvBytes} {
				for i := 0; i < len(w); i += 18 {
					binary.LittleEndian.PutUint16(w[i:], 0x3C00)
				}
			}

			// Allocate GPU buffers
			xBuf := b.Alloc(k * 4)
			normBuf := b.Alloc(k * 4)
			wqBuf := b.Alloc(len(wqBytes))
			wkBuf := b.Alloc(len(wkBytes))
			wvBuf := b.Alloc(len(wvBytes))
			// FP16 output buffers (2 bytes per element)
			outQFused := b.Alloc(qDim * 2)
			outKFused := b.Alloc(kvDim * 2)
			outVFused := b.Alloc(kvDim * 2)
			outQRef := b.Alloc(qDim * 2)
			outKRef := b.Alloc(kvDim * 2)
			outVRef := b.Alloc(kvDim * 2)
			defer b.Free(xBuf)
			defer b.Free(normBuf)
			defer b.Free(wqBuf)
			defer b.Free(wkBuf)
			defer b.Free(wvBuf)
			defer b.Free(outQFused)
			defer b.Free(outKFused)
			defer b.Free(outVFused)
			defer b.Free(outQRef)
			defer b.Free(outKRef)
			defer b.Free(outVRef)

			b.ToDevice(xBuf, float32ToBytes(x))
			b.ToDevice(normBuf, float32ToBytes(normWeight))
			b.ToDevice(wqBuf, wqBytes)
			b.ToDevice(wkBuf, wkBytes)
			b.ToDevice(wvBuf, wvBytes)

			// Run fused QKV kernel (single dispatch)
			b.MatMulQ4_0_FusedRMSNormQKV_F16(xBuf, normBuf, wqBuf, wkBuf, wvBuf,
				outQFused, outKFused, outVFused, qDim, kvDim, k, eps)
			b.Sync()

			// Run 3 separate FusedRMSNormF16 as reference
			b.MatMulQ4_0_FusedRMSNormF16(xBuf, normBuf, wqBuf, outQRef, 1, qDim, k, eps)
			b.MatMulQ4_0_FusedRMSNormF16(xBuf, normBuf, wkBuf, outKRef, 1, kvDim, k, eps)
			b.MatMulQ4_0_FusedRMSNormF16(xBuf, normBuf, wvBuf, outVRef, 1, kvDim, k, eps)
			b.Sync()

			// Compare fused vs reference for each projection
			checkF16Match := func(name string, fusedBuf, refBuf tensor.DevicePtr, dim int) {
				fusedBytes := make([]byte, dim*2)
				refBytes := make([]byte, dim*2)
				b.ToHost(fusedBytes, fusedBuf)
				b.ToHost(refBytes, refBuf)

				maxDiff := 0.0
				maxDiffIdx := 0
				for i := 0; i < dim; i++ {
					fusedVal := float16ToFloat32CPU(binary.LittleEndian.Uint16(fusedBytes[i*2 : i*2+2]))
					refVal := float16ToFloat32CPU(binary.LittleEndian.Uint16(refBytes[i*2 : i*2+2]))
					diff := math.Abs(float64(fusedVal - refVal))
					if diff > maxDiff {
						maxDiff = diff
						maxDiffIdx = i
					}
				}

				t.Logf("  %s: max_diff=%.6f at idx=%d (dim=%d)", name, maxDiff, maxDiffIdx, dim)
				if maxDiff > 1e-3 {
					fusedVal := float16ToFloat32CPU(binary.LittleEndian.Uint16(fusedBytes[maxDiffIdx*2 : maxDiffIdx*2+2]))
					refVal := float16ToFloat32CPU(binary.LittleEndian.Uint16(refBytes[maxDiffIdx*2 : maxDiffIdx*2+2]))
					t.Fatalf("  %s: fused vs ref mismatch: diff=%.6f at idx=%d (fused=%.6f, ref=%.6f)",
						name, maxDiff, maxDiffIdx, fusedVal, refVal)
				}
			}

			checkF16Match("Q", outQFused, outQRef, qDim)
			checkF16Match("K", outKFused, outKRef, kvDim)
			checkF16Match("V", outVFused, outVRef, kvDim)
		})
	}
}

// TestFusedRMSNormQKV_F16_vsCPU tests the fused QKV kernel against CPU reference.
func TestFusedRMSNormQKV_F16_vsCPU(t *testing.T) {
	b, err := NewBackend(0)
	if err != nil {
		t.Skipf("Metal backend not available: %v", err)
	}
	defer b.Close()

	if b.matvecQ4FusedRMSNormQKVF16Pipeline == nil {
		t.Skip("Fused QKV F16 pipeline not available")
	}

	// LLaMA 2 7B dimensions
	k := 4096
	qDim := 4096
	kvDim := 4096
	eps := float32(1e-5)
	rng := rand.New(rand.NewSource(99))

	// Random input
	x := make([]float32, k)
	for i := range x {
		x[i] = (rng.Float32() - 0.5) * 2
	}

	normWeight := make([]float32, k)
	for i := range normWeight {
		normWeight[i] = rng.Float32() + 0.5
	}

	numBlocksPerRow := k / 32
	bytesPerRow := numBlocksPerRow * 18

	wqBytes := make([]byte, qDim*bytesPerRow)
	wkBytes := make([]byte, kvDim*bytesPerRow)
	wvBytes := make([]byte, kvDim*bytesPerRow)
	rng.Read(wqBytes)
	rng.Read(wkBytes)
	rng.Read(wvBytes)
	for _, w := range [][]byte{wqBytes, wkBytes, wvBytes} {
		for i := 0; i < len(w); i += 18 {
			binary.LittleEndian.PutUint16(w[i:], 0x3C00)
		}
	}

	// CPU reference: RMSNorm then MatVec
	xNorm := cpuRMSNorm(x, normWeight, eps)
	expectedQ := cpuMatVecQ4_0(xNorm, wqBytes, 1, qDim, k)
	expectedK := cpuMatVecQ4_0(xNorm, wkBytes, 1, kvDim, k)
	expectedV := cpuMatVecQ4_0(xNorm, wvBytes, 1, kvDim, k)

	// GPU
	xBuf := b.Alloc(k * 4)
	normBuf := b.Alloc(k * 4)
	wqBuf := b.Alloc(len(wqBytes))
	wkBuf := b.Alloc(len(wkBytes))
	wvBuf := b.Alloc(len(wvBytes))
	outQBuf := b.Alloc(qDim * 2)
	outKBuf := b.Alloc(kvDim * 2)
	outVBuf := b.Alloc(kvDim * 2)
	defer b.Free(xBuf)
	defer b.Free(normBuf)
	defer b.Free(wqBuf)
	defer b.Free(wkBuf)
	defer b.Free(wvBuf)
	defer b.Free(outQBuf)
	defer b.Free(outKBuf)
	defer b.Free(outVBuf)

	b.ToDevice(xBuf, float32ToBytes(x))
	b.ToDevice(normBuf, float32ToBytes(normWeight))
	b.ToDevice(wqBuf, wqBytes)
	b.ToDevice(wkBuf, wkBytes)
	b.ToDevice(wvBuf, wvBytes)

	b.MatMulQ4_0_FusedRMSNormQKV_F16(xBuf, normBuf, wqBuf, wkBuf, wvBuf,
		outQBuf, outKBuf, outVBuf, qDim, kvDim, k, eps)
	b.Sync()

	checkVsCPU := func(name string, buf tensor.DevicePtr, expected []float32, dim int) {
		bytes := make([]byte, dim*2)
		b.ToHost(bytes, buf)

		maxDiff := 0.0
		maxDiffIdx := 0
		for i := 0; i < dim; i++ {
			gpuVal := float64(float16ToFloat32CPU(binary.LittleEndian.Uint16(bytes[i*2 : i*2+2])))
			cpuVal := float64(expected[i])
			diff := math.Abs(gpuVal - cpuVal)
			if diff > maxDiff {
				maxDiff = diff
				maxDiffIdx = i
			}
		}

		// FP16 output quantization: at value ~1000, step size is 1.0, so absolute error can be 0.5+.
		// Use relative tolerance: allow 0.1% relative error or 0.5 absolute (FP16 quantization).
		tol := math.Max(0.5, 0.001*math.Abs(float64(expected[maxDiffIdx])))
		t.Logf("  %s vs CPU: max_diff=%.6f at idx=%d (tol=%.3f)", name, maxDiff, maxDiffIdx, tol)
		if maxDiff > tol {
			gpuVal := float16ToFloat32CPU(binary.LittleEndian.Uint16(bytes[maxDiffIdx*2 : maxDiffIdx*2+2]))
			t.Fatalf("  %s: GPU vs CPU mismatch: diff=%.6f at idx=%d (gpu=%.6f, cpu=%.6f, tol=%.3f)",
				name, maxDiff, maxDiffIdx, gpuVal, expected[maxDiffIdx], tol)
		}
	}

	checkVsCPU("Q", outQBuf, expectedQ, qDim)
	checkVsCPU("K", outKBuf, expectedK, kvDim)
	checkVsCPU("V", outVBuf, expectedV, kvDim)
	_ = fmt.Sprintf("") // use fmt
}

// TestMatVecQ4_0_Add verifies the fused W2+Add2 kernel: out += A @ B^T.
// Compares against separate MatMulQ4_0 (out = A @ B^T) + element-wise Add.
func TestMatVecQ4_0_Add(t *testing.T) {
	b, err := NewBackend(0)
	if err != nil {
		t.Skipf("Metal backend not available: %v", err)
	}
	defer b.Close()

	configs := []struct {
		name string
		n, k int
	}{
		{"small", 128, 128},
		{"LLaMA_W2", 4096, 11008},   // W2: [hiddenSize, intermediateSize]
		{"LLaMA_Wo", 4096, 4096},    // Wo: [hiddenSize, hiddenSize]
	}

	rng := rand.New(rand.NewSource(42))
	for _, cfg := range configs {
		t.Run(cfg.name, func(t *testing.T) {
			n, k := cfg.n, cfg.k

			// Generate random FP32 activation vector [k]
			aData := make([]float32, k)
			for i := range aData {
				aData[i] = rng.Float32()*2 - 1
			}

			// Generate random Q4_0 weight matrix [n, k]
			blockSize := 32
			bytesPerBlock := 18
			blocksPerRow := k / blockSize
			bData := make([]byte, n*blocksPerRow*bytesPerBlock)
			for i := range bData {
				bData[i] = byte(rng.Intn(256))
			}

			// Generate random initial output (the "residual" x that gets added to)
			residualData := make([]float32, n)
			for i := range residualData {
				residualData[i] = rng.Float32()*2 - 1
			}

			// Upload to GPU
			aPtr := b.Alloc(k * 4)
			bPtr := b.Alloc(len(bData))
			outSeparatePtr := b.Alloc(n * 4)  // for separate path
			outFusedPtr := b.Alloc(n * 4)     // for fused path
			defer b.Free(aPtr)
			defer b.Free(bPtr)
			defer b.Free(outSeparatePtr)
			defer b.Free(outFusedPtr)

			b.ToDevice(aPtr, float32SliceToBytes(aData))
			b.ToDevice(bPtr, bData)

			// === Separate path: out = A @ B^T, then out = residual + out ===
			// First: MatMulQ4_0 to get matmul result
			b.MatMulQ4_0(aPtr, bPtr, outSeparatePtr, 1, n, k)
			b.Sync()

			// Read matmul result
			matmulResult := make([]byte, n*4)
			b.ToHost(matmulResult, outSeparatePtr)

			// Now write residual to outSeparatePtr, then add matmul result
			b.ToDevice(outSeparatePtr, float32SliceToBytes(residualData))
			// Read back the matmul-only result for adding
			matmulFloats := make([]float32, n)
			for i := 0; i < n; i++ {
				matmulFloats[i] = math.Float32frombits(binary.LittleEndian.Uint32(matmulResult[i*4:]))
			}
			// Compute expected: residual + matmul
			expectedData := make([]float32, n)
			for i := 0; i < n; i++ {
				expectedData[i] = residualData[i] + matmulFloats[i]
			}

			// === Fused path: out = residual; out += A @ B^T ===
			b.ToDevice(outFusedPtr, float32SliceToBytes(residualData))
			b.MatMulQ4_0_Add(aPtr, bPtr, outFusedPtr, n, k)
			b.Sync()

			// Read fused result
			fusedResult := make([]byte, n*4)
			b.ToHost(fusedResult, outFusedPtr)

			// Compare
			var maxDiff float32
			maxDiffIdx := 0
			for i := 0; i < n; i++ {
				fusedVal := math.Float32frombits(binary.LittleEndian.Uint32(fusedResult[i*4:]))
				diff := float32(math.Abs(float64(fusedVal - expectedData[i])))
				if diff > maxDiff {
					maxDiff = diff
					maxDiffIdx = i
				}
			}

			t.Logf("  N=%d K=%d: max_diff=%.6f at idx=%d", n, k, maxDiff, maxDiffIdx)
			if maxDiff > 0.001 {
				fusedVal := math.Float32frombits(binary.LittleEndian.Uint32(fusedResult[maxDiffIdx*4:]))
				t.Fatalf("  Fused vs separate mismatch: diff=%.6f at idx=%d (fused=%.6f, expected=%.6f)",
					maxDiff, maxDiffIdx, fusedVal, expectedData[maxDiffIdx])
			}
		})
	}
}

// TestRoPEScatterKVF16 verifies the fused RoPE+Scatter kernel against separate dispatches.
// Compares: fused RoPE_Scatter(Q, K, V) vs separate RoPE(Q, K) + ScatterKV(K, V).
func TestRoPEScatterKVF16(t *testing.T) {
	b, err := NewBackend(0)
	if err != nil {
		t.Skipf("Metal backend not available: %v", err)
	}
	defer b.Close()

	configs := []struct {
		name                      string
		numQHeads, numKVHeads     int
		headDim, ropeDim          int
		startPos, maxSeqLen       int
		theta                     float32
	}{
		{"small", 4, 4, 64, 64, 5, 128, 10000.0},
		{"llama2_7b", 32, 32, 128, 128, 10, 2048, 10000.0},
		{"llama2_gqa", 32, 8, 128, 128, 42, 2048, 10000.0},
	}

	rng := rand.New(rand.NewSource(42))

	for _, cfg := range configs {
		t.Run(cfg.name, func(t *testing.T) {
			qSize := cfg.numQHeads * cfg.headDim
			kvSize := cfg.numKVHeads * cfg.headDim
			cacheSize := cfg.numKVHeads * cfg.maxSeqLen * cfg.headDim

			// Generate random FP16 Q, K, V data
			qData := make([]byte, qSize*2)
			kData := make([]byte, kvSize*2)
			vData := make([]byte, kvSize*2)
			for i := 0; i < qSize; i++ {
				v := rng.Float32()*2 - 1
				binary.LittleEndian.PutUint16(qData[i*2:], float32ToFloat16CPU(v))
			}
			for i := 0; i < kvSize; i++ {
				v := rng.Float32()*2 - 1
				binary.LittleEndian.PutUint16(kData[i*2:], float32ToFloat16CPU(v))
			}
			for i := 0; i < kvSize; i++ {
				v := rng.Float32()*2 - 1
				binary.LittleEndian.PutUint16(vData[i*2:], float32ToFloat16CPU(v))
			}

			// Allocate GPU buffers
			qSepPtr := b.Alloc(qSize * 2)
			kSepPtr := b.Alloc(kvSize * 2)
			vSepPtr := b.Alloc(kvSize * 2)
			dstKSepPtr := b.Alloc(cacheSize * 2)
			dstVSepPtr := b.Alloc(cacheSize * 2)
			qFusedPtr := b.Alloc(qSize * 2)
			kFusedPtr := b.Alloc(kvSize * 2)
			vFusedPtr := b.Alloc(kvSize * 2)
			dstKFusedPtr := b.Alloc(cacheSize * 2)
			dstVFusedPtr := b.Alloc(cacheSize * 2)

			defer b.Free(qSepPtr)
			defer b.Free(kSepPtr)
			defer b.Free(vSepPtr)
			defer b.Free(dstKSepPtr)
			defer b.Free(dstVSepPtr)
			defer b.Free(qFusedPtr)
			defer b.Free(kFusedPtr)
			defer b.Free(vFusedPtr)
			defer b.Free(dstKFusedPtr)
			defer b.Free(dstVFusedPtr)

			// Zero cache buffers
			zeros := make([]byte, cacheSize*2)
			b.ToDevice(dstKSepPtr, zeros)
			b.ToDevice(dstVSepPtr, zeros)
			b.ToDevice(dstKFusedPtr, zeros)
			b.ToDevice(dstVFusedPtr, zeros)

			// Upload same data to both paths
			b.ToDevice(qSepPtr, qData)
			b.ToDevice(kSepPtr, kData)
			b.ToDevice(vSepPtr, vData)
			b.ToDevice(qFusedPtr, qData)
			b.ToDevice(kFusedPtr, kData)
			b.ToDevice(vFusedPtr, vData)

			// === Separate path: RoPE(Q, K) + ScatterKV(K, V) ===
			b.RoPEF16(qSepPtr, kSepPtr, cfg.headDim, cfg.numQHeads, cfg.numKVHeads,
				1, cfg.startPos, cfg.ropeDim, cfg.theta, false)
			b.ScatterKVF16Fused(kSepPtr, dstKSepPtr, vSepPtr, dstVSepPtr,
				1, cfg.numKVHeads, cfg.headDim, cfg.maxSeqLen, cfg.startPos)
			b.Sync()

			// === Fused path: RoPEScatterKVF16 ===
			b.RoPEScatterKVF16(qFusedPtr, kFusedPtr, dstKFusedPtr, vFusedPtr, dstVFusedPtr,
				cfg.numQHeads, cfg.numKVHeads, cfg.headDim,
				cfg.startPos, cfg.ropeDim, cfg.theta,
				cfg.maxSeqLen, cfg.startPos)
			b.Sync()

			// Compare Q outputs (RoPE applied in-place)
			qSepOut := make([]byte, qSize*2)
			qFusedOut := make([]byte, qSize*2)
			b.ToHost(qSepOut, qSepPtr)
			b.ToHost(qFusedOut, qFusedPtr)

			var maxDiff float64
			maxDiffIdx := 0
			for i := 0; i < qSize; i++ {
				sepVal := float64(float16ToFloat32CPU(binary.LittleEndian.Uint16(qSepOut[i*2:])))
				fusedVal := float64(float16ToFloat32CPU(binary.LittleEndian.Uint16(qFusedOut[i*2:])))
				diff := math.Abs(sepVal - fusedVal)
				if diff > maxDiff {
					maxDiff = diff
					maxDiffIdx = i
				}
			}
			t.Logf("  Q: max_diff=%.6f at idx=%d (dim=%d)", maxDiff, maxDiffIdx, qSize)
			if maxDiff > 0.001 {
				t.Fatalf("  Q mismatch: diff=%.6f at idx=%d", maxDiff, maxDiffIdx)
			}

			// Compare K cache outputs
			dstKSepOut := make([]byte, cacheSize*2)
			dstKFusedOut := make([]byte, cacheSize*2)
			b.ToHost(dstKSepOut, dstKSepPtr)
			b.ToHost(dstKFusedOut, dstKFusedPtr)

			maxDiff = 0
			maxDiffIdx = 0
			for i := 0; i < cacheSize; i++ {
				sepVal := float64(float16ToFloat32CPU(binary.LittleEndian.Uint16(dstKSepOut[i*2:])))
				fusedVal := float64(float16ToFloat32CPU(binary.LittleEndian.Uint16(dstKFusedOut[i*2:])))
				diff := math.Abs(sepVal - fusedVal)
				if diff > maxDiff {
					maxDiff = diff
					maxDiffIdx = i
				}
			}
			t.Logf("  K cache: max_diff=%.6f at idx=%d (size=%d)", maxDiff, maxDiffIdx, cacheSize)
			if maxDiff > 0.001 {
				t.Fatalf("  K cache mismatch: diff=%.6f at idx=%d", maxDiff, maxDiffIdx)
			}

			// Compare V cache outputs
			dstVSepOut := make([]byte, cacheSize*2)
			dstVFusedOut := make([]byte, cacheSize*2)
			b.ToHost(dstVSepOut, dstVSepPtr)
			b.ToHost(dstVFusedOut, dstVFusedPtr)

			maxDiff = 0
			maxDiffIdx = 0
			for i := 0; i < cacheSize; i++ {
				sepVal := float64(float16ToFloat32CPU(binary.LittleEndian.Uint16(dstVSepOut[i*2:])))
				fusedVal := float64(float16ToFloat32CPU(binary.LittleEndian.Uint16(dstVFusedOut[i*2:])))
				diff := math.Abs(sepVal - fusedVal)
				if diff > maxDiff {
					maxDiff = diff
					maxDiffIdx = i
				}
			}
			t.Logf("  V cache: max_diff=%.6f at idx=%d (size=%d)", maxDiff, maxDiffIdx, cacheSize)
			if maxDiff > 0.001 {
				t.Fatalf("  V cache mismatch: diff=%.6f at idx=%d", maxDiff, maxDiffIdx)
			}
		})
	}
}

// TestMatVecQ4_0_Fused_Offsets verifies offset-aware dispatch for fused kernels.
// Required for correctness when sub-allocating activations from a scratch buffer.
func TestMatVecQ4_0_Fused_Offsets(t *testing.T) {
	b, err := NewBackend(0)
	if err != nil {
		t.Skipf("Metal backend not available: %v", err)
	}
	defer b.Close()

	n, k := 128, 128
	rng := rand.New(rand.NewSource(42))
	offset := 1024 // test with 1KB offset

	// 1. Test MatMulQ4_0_Add (out += A @ B^T)
	t.Run("Add", func(t *testing.T) {
		aData := make([]float32, k)
		for i := range aData {
			aData[i] = rng.Float32()*2 - 1
		}
		residualData := make([]float32, n)
		for i := range residualData {
			residualData[i] = rng.Float32()*2 - 1
		}
		// Weight matrix with valid scales
		bData := make([]byte, n*(k/32)*18)
		for i := 0; i < n*(k/32); i++ {
			bData[i*18+0], bData[i*18+1] = 0x00, 0x3C // scale = 1.0
			for j := 2; j < 18; j++ {
				bData[i*18+j] = byte(rng.Intn(256))
			}
		}

		aPtrBase := b.Alloc(k*4 + offset)
		bPtr := b.Alloc(len(bData))
		outPtrBase := b.Alloc(n*4 + offset)
		defer b.Free(aPtrBase)
		defer b.Free(bPtr)
		defer b.Free(outPtrBase)

		aPtr := tensor.NewDevicePtrWithOffset(tensor.Metal, aPtrBase.BaseAddr(), offset)
		outPtr := tensor.NewDevicePtrWithOffset(tensor.Metal, outPtrBase.BaseAddr(), offset)

		b.ToDevice(aPtr, float32SliceToBytes(aData))
		b.ToDevice(bPtr, bData)
		b.ToDevice(outPtr, float32SliceToBytes(residualData))

		b.MatMulQ4_0_Add(aPtr, bPtr, outPtr, n, k)
		b.Sync()

		result := make([]float32, n)
		resultBytes := make([]byte, n*4)
		b.ToHost(resultBytes, outPtr)
		for i := 0; i < n; i++ {
			result[i] = math.Float32frombits(binary.LittleEndian.Uint32(resultBytes[i*4:]))
		}

		// Reference path
		refMatMulPtr := b.Alloc(n * 4)
		defer b.Free(refMatMulPtr)
		b.MatMulQ4_0(aPtr, bPtr, refMatMulPtr, 1, n, k)
		b.Sync()
		refMatMulBytes := make([]byte, n*4)
		b.ToHost(refMatMulBytes, refMatMulPtr)
		refMatMul := bytesToFloat32Slice(refMatMulBytes)

		for i := 0; i < n; i++ {
			expected := residualData[i] + refMatMul[i]
			if math.Abs(float64(result[i]-expected)) > 1e-5 {
				t.Fatalf("Add offset mismatch at idx %d: expected %f, got %f", i, expected, result[i])
			}
		}
	})

	// 2. Test MatMulQ4_0_F16In (A is FP16, out = A @ B^T)
	t.Run("F16In", func(t *testing.T) {
		aDataF32 := make([]float32, k)
		for i := range aDataF32 {
			aDataF32[i] = rng.Float32()*2 - 1
		}
		aDataF16 := make([]byte, k*2)
		for i, f := range aDataF32 {
			h := float32ToUint16(f)
			binary.LittleEndian.PutUint16(aDataF16[i*2:], h)
		}
		bData := make([]byte, n*(k/32)*18)
		for i := 0; i < n*(k/32); i++ {
			bData[i*18+0], bData[i*18+1] = 0x00, 0x3C // scale = 1.0
			for j := 2; j < 18; j++ {
				bData[i*18+j] = byte(rng.Intn(256))
			}
		}

		// Alloc with offset
		aPtrBase := b.Alloc(k*2 + offset)
		bPtr := b.Alloc(len(bData))
		outPtrBase := b.Alloc(n*4 + offset)
		defer b.Free(aPtrBase)
		defer b.Free(bPtr)
		defer b.Free(outPtrBase)

		aPtr := tensor.NewDevicePtrWithOffset(tensor.Metal, aPtrBase.BaseAddr(), offset)
		outPtr := tensor.NewDevicePtrWithOffset(tensor.Metal, outPtrBase.BaseAddr(), offset)

		b.ToDevice(aPtr, aDataF16)
		b.ToDevice(bPtr, bData)

		b.MatMulQ4_0_F16In(aPtr, bPtr, outPtr, n, k)
		b.Sync()

		resultBytes := make([]byte, n*4)
		b.ToHost(resultBytes, outPtr)
		result := bytesToFloat32Slice(resultBytes)

		// Reference path: use MatMulQ4_0_F16In at offset 0
		aPtrRef := b.Alloc(k * 2)
		outPtrRef := b.Alloc(n * 4)
		defer b.Free(aPtrRef)
		defer b.Free(outPtrRef)
		
		b.ToDevice(aPtrRef, aDataF16)
		b.MatMulQ4_0_F16In(aPtrRef, bPtr, outPtrRef, n, k)
		b.Sync()
		
		refBytes := make([]byte, n*4)
		b.ToHost(refBytes, outPtrRef)
		ref := bytesToFloat32Slice(refBytes)

		for i := 0; i < n; i++ {
			if result[i] != ref[i] {
				t.Fatalf("F16In offset mismatch at idx %d: expected %f, got %f", i, ref[i], result[i])
			}
		}
	})

	// 3. Test ScatterKVF32ToF16 with offsets
	t.Run("ScatterKVF32ToF16", func(t *testing.T) {
		newTokens, numKVHeads, headDim := 1, 32, 128
		maxSeqLen, seqPos := 2048, 10
		totalElements := newTokens * numKVHeads * headDim
		
		srcData := make([]float32, totalElements)
		for i := range srcData {
			srcData[i] = rng.Float32()
		}
		
		srcPtrBase := b.Alloc(totalElements*4 + offset)
		dstPtr := b.Alloc(numKVHeads * maxSeqLen * headDim * 2) // F16 dst
		defer b.Free(srcPtrBase)
		defer b.Free(dstPtr)
		
		srcPtr := tensor.NewDevicePtrWithOffset(tensor.Metal, srcPtrBase.BaseAddr(), offset)
		b.ToDevice(srcPtr, float32SliceToBytes(srcData))
		
		b.ScatterKVF32ToF16(srcPtr, dstPtr, newTokens, numKVHeads, headDim, maxSeqLen, seqPos)
		b.Sync()
		
		// Verify result at seqPos
		resultBytes := make([]byte, numKVHeads * maxSeqLen * headDim * 2)
		b.ToHost(resultBytes, dstPtr)
		
		for h := 0; h < numKVHeads; h++ {
			for d := 0; d < headDim; d++ {
				srcIdx := h * headDim + d
				dstIdx := (h * maxSeqLen + seqPos) * headDim + d
				
				expected := srcData[srcIdx]
				actualH := binary.LittleEndian.Uint16(resultBytes[dstIdx*2:])
				actual := float16ToFloat32(actualH)
				
				if math.Abs(float64(actual-expected)) > 1e-3 {
					t.Fatalf("Scatter offset mismatch at head %d, dim %d: expected %f, got %f", h, d, expected, actual)
				}
			}
		}
	})
}

// Simple float16 (uint16) to float32 conversion for testing
func float16ToFloat32(h uint16) float32 {
	s := uint32((h & 0x8000) << 16)
	e := int32((h & 0x7C00) >> 10)
	m := uint32(h & 0x03FF)

	if e == 0 {
		if m == 0 {
			return math.Float32frombits(s)
		}
		// Denormal
		for (m & 0x0400) == 0 {
			m <<= 1
			e--
		}
		e++
		m &= 0x03FF
	} else if e == 31 {
		if m == 0 {
			return math.Float32frombits(s | 0x7F800000)
		}
		return math.Float32frombits(s | 0x7F800000 | (m << 13))
	}

	e = e - 15 + 127
	return math.Float32frombits(s | uint32(e<<23) | (m << 13))
}

func float32ToUint16(f float32) uint16 {
	bits := math.Float32bits(f)
	s := uint16((bits >> 16) & 0x8000)
	e := int16((bits >> 23) & 0xFF) - 127 + 15
	m := uint16((bits >> 13) & 0x03FF)
	if e <= 0 {
		return s
	} else if e >= 31 {
		return s | 0x7C00
	}
	return s | (uint16(e) << 10) | m
}


// float32ToFloat16CPU converts f32 to f16 (truncation, not rounding) for test data generation.
func float32ToFloat16CPU(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := (bits >> 31) & 1
	exp := int((bits>>23)&0xFF) - 127
	mant := bits & 0x7FFFFF

	if exp > 15 {
		return uint16(sign<<15 | 0x7C00)
	}
	if exp < -14 {
		return uint16(sign << 15)
	}
	return uint16(sign<<15 | uint32(exp+15)<<10 | (mant >> 13))
}

// float16ToFloat32CPU is defined in q4_kernel_test.go
