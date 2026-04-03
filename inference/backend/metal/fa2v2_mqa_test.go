package metal

import (
	"math"
	"testing"
	"vexel/inference/tensor"
)

func TestFA2V2_MQA_Correctness(t *testing.T) {
	backend, err := NewBackend(0)
	if err != nil {
		t.Skipf("Metal backend not available: %v", err)
	}
	defer backend.Close()

	// MQA Config: 32 Q heads, 4 KV heads (headsPerKV = 8)
	seqLen := 64
	numQHeads := 32
	numKVHeads := 4
	headDim := 128
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	qSize := seqLen * numQHeads * headDim
	kvSize := seqLen * numKVHeads * headDim

	q := make([]float32, qSize)
	k := make([]float32, kvSize)
	v := make([]float32, kvSize)

	// Fill with deterministic values
	for i := range q {
		q[i] = float32((i*7+3)%17-8) * 0.1
	}
	for i := range k {
		k[i] = float32((i*11+5)%19-9) * 0.08
	}
	for i := range v {
		v[i] = float32((i*13+7)%23-11) * 0.05
	}

	// Allocate one large buffer and use offsets to simulate sub-allocations
	// This mirrors how the scratch allocator works in the runtime.
	totalBytes := (qSize + 2*kvSize + 2*qSize) * 4 + 2048 // extra for alignment
	baseBuf := backend.Alloc(totalBytes)
	defer backend.Free(baseBuf)

	// Use 256-byte alignment as the scratch allocator does
	align := func(off int) int {
		return (off + 255) & ^255
	}

	qOff := align(0)
	kOff := align(qOff + qSize*4)
	vOff := align(kOff + kvSize*4)
	outV1Off := align(vOff + kvSize*4)
	outV2Off := align(outV1Off + qSize*4)

	qBuf := tensor.DevicePtrOffset(baseBuf, uintptr(qOff))
	kBuf := tensor.DevicePtrOffset(baseBuf, uintptr(kOff))
	vBuf := tensor.DevicePtrOffset(baseBuf, uintptr(vOff))
	outV1 := tensor.DevicePtrOffset(baseBuf, uintptr(outV1Off))
	outV2 := tensor.DevicePtrOffset(baseBuf, uintptr(outV2Off))

	backend.ToDevice(qBuf, float32ToBytes(q))
	backend.ToDevice(kBuf, float32ToBytes(k))
	backend.ToDevice(vBuf, float32ToBytes(v))

	// Run FA2 v1 (Reference)
	backend.SDPAPrefillFA2V1(qBuf, kBuf, vBuf, outV1, seqLen, numQHeads, numKVHeads, headDim, scale)
	backend.Sync()

	// Run FA2 v2
	backend.SDPAPrefillFA2V2(qBuf, kBuf, vBuf, outV2, seqLen, numQHeads, numKVHeads, headDim, scale)
	backend.Sync()

	v1Bytes := make([]byte, qSize*4)
	v2Bytes := make([]byte, qSize*4)
	backend.ToHost(v1Bytes, outV1)
	backend.ToHost(v2Bytes, outV2)
	v1Out := bytesToFloat32(v1Bytes)
	v2Out := bytesToFloat32(v2Bytes)

	// Check if all heads in v2Out match v1Out
	for h := 0; h < numQHeads; h++ {
		var maxDiff float64
		var maxVal float32
		for p := 0; p < seqLen; p++ {
			for d := 0; d < headDim; d++ {
				idx := (p*numQHeads*headDim) + (h*headDim) + d
				if math.Abs(float64(v1Out[idx])) > float64(maxVal) {
					maxVal = v1Out[idx]
				}
				diff := math.Abs(float64(v1Out[idx] - v2Out[idx]))
				if diff > maxDiff {
					maxDiff = diff
				}
			}
		}
		if math.Abs(float64(maxVal)) < 1e-5 {
			t.Errorf("Head %d: Reference output is zero, test is invalid", h)
		}
		if maxDiff > 1e-3 {
			t.Errorf("Head %d: FAIL: max diff %e exceeds 1e-3", h, maxDiff)
		}
	}
}
