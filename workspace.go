// Copyright 2026 James Grant
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package treeboost

import (
	"math"
	"math/rand"
	"runtime"
	"sync"
)

type nodeRange struct {
	start int
	end   int
}

// splitScratch holds fixed-size (~8.25 KB), O(1) buffers for feature split evaluation.
// It contains no O(N) slices so parallel workers never allocate or zero per-sample buffers.
type splitScratch struct {
	Hist FeatureHistogram

	// LevelScore and LevelHasSplit accumulate, per candidate bin boundary, the level-wide
	// regularized negative gain (summed across all active nodes of a symmetric tree level) and
	// whether at least one node is actually divided by that boundary. They are fixed-size
	// so symmetric level evaluation never allocates.
	LevelScore    [256]float64
	LevelHasSplit [256]bool
}

var splitScratchPool = sync.Pool{
	New: func() any {
		return &splitScratch{}
	},
}

func acquireSplitScratch() *splitScratch {
	return splitScratchPool.Get().(*splitScratch)
}

func releaseSplitScratch(s *splitScratch) {
	if s != nil {
		splitScratchPool.Put(s)
	}
}

// TrainWorkspace holds reusable slice buffers to eliminate heap allocations during tree construction.
type TrainWorkspace struct {
	SampleIdxs []int
	PermBuf    []int
	// Deprecated: unused; retained for exported struct compatibility.
	SplitBuf []float64
	Ranges   []nodeRange
	splitScratch
	QuantileScratch []int
	TreeFeatureIdxs []int
	NodeFeatureIdxs []int
}

// minSamplesForIntraTreeParallel is the minimum dataset size for which per-split feature
// evaluation is fanned out across goroutines. Below this size the cost of goroutine creation
// and workspace pool traffic exceeds the histogram work, so features are evaluated
// sequentially on the caller's workspace (leaving cores to outer model-level parallelism).
const minSamplesForIntraTreeParallel = 4096

var trainWorkspacePool = sync.Pool{
	New: func() interface{} {
		return &TrainWorkspace{
			SampleIdxs:      make([]int, 0, 4096),
			PermBuf:         make([]int, 0, 256),
			Ranges:          make([]nodeRange, 0, 256),
			QuantileScratch: make([]int, 0, 4096),
			TreeFeatureIdxs: make([]int, 0, 256),
			NodeFeatureIdxs: make([]int, 0, 256),
		}
	},
}

func acquireWorkspace(nSamples, nFeatures int) *TrainWorkspace {
	ws := trainWorkspacePool.Get().(*TrainWorkspace)
	if cap(ws.SampleIdxs) < nSamples {
		ws.SampleIdxs = make([]int, nSamples)
	} else {
		ws.SampleIdxs = ws.SampleIdxs[:nSamples]
	}
	for i := 0; i < nSamples; i++ {
		ws.SampleIdxs[i] = i
	}
	if cap(ws.PermBuf) < nFeatures {
		ws.PermBuf = make([]int, nFeatures)
	} else {
		ws.PermBuf = ws.PermBuf[:nFeatures]
	}
	for i := 0; i < nFeatures; i++ {
		ws.PermBuf[i] = i
	}
	if cap(ws.QuantileScratch) < nSamples {
		ws.QuantileScratch = make([]int, 0, nSamples)
	} else {
		ws.QuantileScratch = ws.QuantileScratch[:0]
	}
	if cap(ws.TreeFeatureIdxs) < nFeatures {
		ws.TreeFeatureIdxs = make([]int, nFeatures)
	} else {
		ws.TreeFeatureIdxs = ws.TreeFeatureIdxs[:nFeatures]
	}
	if cap(ws.NodeFeatureIdxs) < nFeatures {
		ws.NodeFeatureIdxs = make([]int, nFeatures)
	} else {
		ws.NodeFeatureIdxs = ws.NodeFeatureIdxs[:nFeatures]
	}
	return ws
}

func releaseWorkspace(ws *TrainWorkspace) {
	if ws == nil {
		return
	}
	trainWorkspacePool.Put(ws)
}

// evaluateFeaturesParallel sweeps evalFeatures sequentially when below the parallel threshold,
// delegating to evaluateFeaturesParallelFanout only when intra-tree parallelism is worthwhile.
// Keeping the goroutine fan-out inside a //go:noinline helper prevents Go's flow-insensitive
// escape analysis from heap-allocating sequential-path arguments or closures.
func evaluateFeaturesParallel[C any, R any](
	nSamples int,
	evalFeatures []int,
	seqScratch *splitScratch,
	ctx C,
	initVal R,
	eval func(ctx C, feature int, scratch *splitScratch) R,
	isBetter func(cand, cur R) bool,
) R {
	numFeatures := len(evalFeatures)
	concurrency := runtime.GOMAXPROCS(0)
	if nSamples < minSamplesForIntraTreeParallel || numFeatures < 8 || concurrency <= 1 {
		best := initVal
		for _, f := range evalFeatures {
			cand := eval(ctx, f, seqScratch)
			if isBetter(cand, best) {
				best = cand
			}
		}
		return best
	}
	return evaluateFeaturesParallelFanout(evalFeatures, seqScratch, ctx, initVal, eval, isBetter, concurrency)
}

//go:noinline
func evaluateFeaturesParallelFanout[C any, R any](
	evalFeatures []int,
	seqScratch *splitScratch,
	ctx C,
	initVal R,
	eval func(ctx C, feature int, scratch *splitScratch) R,
	isBetter func(cand, cur R) bool,
	concurrency int,
) R {
	numFeatures := len(evalFeatures)
	numWorkers := concurrency
	if numWorkers > numFeatures {
		numWorkers = numFeatures
	}
	chunkSize := (numFeatures + numWorkers - 1) / numWorkers
	activeWorkers := (numFeatures + chunkSize - 1) / chunkSize
	results := make([]R, activeWorkers)

	var wg sync.WaitGroup
	// Define worker closure once outside the loop to avoid per-worker closure allocations.
	workerFn := func(workerID, startIdx, endIdx int) {
		defer wg.Done()
		scratch := acquireSplitScratch()
		defer releaseSplitScratch(scratch)

		workerBest := initVal
		for idx := startIdx; idx < endIdx; idx++ {
			cand := eval(ctx, evalFeatures[idx], scratch)
			if isBetter(cand, workerBest) {
				workerBest = cand
			}
		}
		results[workerID] = workerBest
	}

	// Run chunk 0 on caller using seqScratch; spawn activeWorkers-1 workers for chunks 1..activeWorkers-1.
	for w := 1; w < activeWorkers; w++ {
		fStart := w * chunkSize
		fEnd := fStart + chunkSize
		if fEnd > numFeatures {
			fEnd = numFeatures
		}
		wg.Add(1)
		go workerFn(w, fStart, fEnd)
	}

	best0 := initVal
	for idx := 0; idx < chunkSize; idx++ {
		cand := eval(ctx, evalFeatures[idx], seqScratch)
		if isBetter(cand, best0) {
			best0 = cand
		}
	}
	results[0] = best0
	wg.Wait()

	best := results[0]
	for w := 1; w < activeWorkers; w++ {
		if isBetter(results[w], best) {
			best = results[w]
		}
	}
	return best
}

// sampleFeatures selects a subset of features from source without heap allocations.
// If ratio >= 1.0 or source has length <= 1, all source features are copied to dest.
// Otherwise, exactly ceil(ratio * len(source)) unique features are selected using Fisher-Yates shuffle.
func sampleFeatures(source []int, ratio float64, dest []int, permBuf []int, rng *rand.Rand) []int {
	n := len(source)
	if n == 0 {
		return dest[:0]
	}
	if ratio >= 1.0 || ratio <= 0.0 {
		if cap(dest) < n {
			dest = make([]int, n)
		} else {
			dest = dest[:n]
		}
		copy(dest, source)
		return dest
	}
	k := int(math.Ceil(ratio * float64(n)))
	if k < 1 {
		k = 1
	}
	if k > n {
		k = n
	}
	if cap(permBuf) < n {
		permBuf = make([]int, n)
	} else {
		permBuf = permBuf[:n]
	}
	copy(permBuf, source)

	// Partial Fisher-Yates shuffle of permBuf up to k elements
	for i := 0; i < k; i++ {
		j := i + rng.Intn(n-i)
		permBuf[i], permBuf[j] = permBuf[j], permBuf[i]
	}
	if cap(dest) < k {
		dest = make([]int, k)
	} else {
		dest = dest[:k]
	}
	copy(dest, permBuf[:k])
	return dest
}

// partitionSamplesInPlace partitions sampleIdxs[start:end] in-place around splitVal for feature f.
// Elements with feature < splitVal are placed in sampleIdxs[start:mid],
// and elements with feature >= splitVal in sampleIdxs[mid:end].
// Returns mid.
func partitionSamplesInPlace(sampleIdxs []int, start, end int, featureValues []float64, fOffset int, splitVal float64) int {
	i := start
	j := end - 1
	for i <= j {
		for i <= j {
			v := featureValues[fOffset+sampleIdxs[i]]
			if !math.IsNaN(v) && v < splitVal {
				i++
			} else {
				break
			}
		}
		for i <= j {
			v := featureValues[fOffset+sampleIdxs[j]]
			if math.IsNaN(v) || v >= splitVal {
				j--
			} else {
				break
			}
		}
		if i < j {
			sampleIdxs[i], sampleIdxs[j] = sampleIdxs[j], sampleIdxs[i]
			i++
			j--
		}
	}
	return i
}

func computeWeightedError(Y []float64, W []float64, indices []int) (float64, float64, float64) {
	if len(indices) == 0 {
		return 0.0, 0.0, 0.0
	}
	sumW, sumWY := computeWeightedSum(W, Y, indices)
	if sumW <= 1e-9 {
		return 0.0, 0.0, 0.0
	}
	mean := sumWY / sumW
	var errorSq float64
	for _, idx := range indices {
		diff := Y[idx] - mean
		errorSq += W[idx] * diff * diff
	}
	return errorSq, mean, sumW
}
