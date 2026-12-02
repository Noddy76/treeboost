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
	"fmt"
	"math"
	"sort"
)

// BinnedDataset represents a tabular dataset whose continuous features are quantized
// into discrete 8-bit bin IDs (0..maxBins-1) for fast histogram-based GBDT tree building.
type BinnedDataset struct {
	NumSamples    int
	NumFeatures   int
	MaxBins       int
	Bins          []uint8     // Size (NumFeatures * NumSamples)
	BinBoundaries [][]float64 // Bin upper bound thresholds per feature [NumFeatures][]float64
	BinCounts     []int       // Actual number of bins created per feature [NumFeatures]int
}

// FeatureHistogram holds accumulated count, weight, and weighted target sums across 256 discrete bins.
type FeatureHistogram struct {
	Count [256]int
	SumW  [256]float64
	SumWY [256]float64
}

// Reset zeroes out histogram accumulators.
func (h *FeatureHistogram) Reset() {
	for b := 0; b < 256; b++ {
		h.Count[b] = 0
		h.SumW[b] = 0.0
		h.SumWY[b] = 0.0
	}
}

// histogramMidpoint computes the overflow-safe arithmetic midpoint of two finite adjacent bin boundaries.
// Shared identically across QuantizeDataset, FindBestHistogramSplit*, and evaluateSymmetricFeatureSplitsBinned
// so quantized bin membership matches continuous split routing bit-for-bit across all IEEE-754 floats.
func histogramMidpoint(a, b float64) float64 {
	return a*0.5 + b*0.5
}

// QuantizeDataset builds a BinnedDataset from a ColumnarDataset using equal-frequency quantile binning.
func QuantizeDataset(data ColumnarDataset, maxBins int) BinnedDataset {
	if maxBins <= 0 || maxBins > 256 {
		maxBins = 256
	}
	if data.NumSamples == 0 || data.NumFeatures == 0 {
		return BinnedDataset{
			NumSamples:  data.NumSamples,
			NumFeatures: data.NumFeatures,
			MaxBins:     maxBins,
		}
	}

	nSamples := data.NumSamples
	nFeatures := data.NumFeatures
	bins := make([]uint8, nFeatures*nSamples)
	binBoundaries := make([][]float64, nFeatures)
	binCounts := make([]int, nFeatures)

	scratch := make([]float64, nSamples)
	var mids [256]float64

	for f := 0; f < nFeatures; f++ {
		fOffset := f * nSamples
		finiteVals := scratch[:0]
		for i := 0; i < nSamples; i++ {
			v := data.Features[fOffset+i]
			if !math.IsNaN(v) && !math.IsInf(v, 0) {
				if v == 0 {
					v = 0.0
				}
				finiteVals = append(finiteVals, v)
			}
		}

		finiteCount := len(finiteVals)
		var boundaries []float64
		if finiteCount == 0 {
			boundaries = []float64{0.0}
		} else {
			sort.Float64s(finiteVals)
			if finiteVals[0] == finiteVals[finiteCount-1] {
				boundaries = []float64{finiteVals[0]}
			} else {
				distinct := 1
				prev := finiteVals[0]
				for i := 1; i < finiteCount; i++ {
					if finiteVals[i] > prev {
						distinct++
						prev = finiteVals[i]
						if distinct > maxBins {
							break
						}
					}
				}

				if distinct <= maxBins {
					boundaries = make([]float64, 0, distinct)
					boundaries = append(boundaries, finiteVals[0])
					prev = finiteVals[0]
					for i := 1; i < finiteCount; i++ {
						if finiteVals[i] > prev {
							boundaries = append(boundaries, finiteVals[i])
							prev = finiteVals[i]
						}
					}
				} else {
					boundaries = make([]float64, 0, maxBins)
					step := float64(finiteCount) / float64(maxBins)
					for b := 0; b < maxBins; b++ {
						idx := int((float64(b) + 0.5) * step)
						if idx >= finiteCount {
							idx = finiteCount - 1
						}
						val := finiteVals[idx]
						if len(boundaries) == 0 || val > boundaries[len(boundaries)-1] {
							boundaries = append(boundaries, val)
						}
					}

					// Massive-tie safeguard: if all centered quantile probes landed inside a single
					// tie mass c, capture adjacent distinct finite values (< c and/or > c) without
					// exceeding maxBins.
					if len(boundaries) == 1 && maxBins >= 2 {
						c := boundaries[0]
						if finiteVals[0] < c {
							firstC := sort.SearchFloat64s(finiteVals, c)
							if firstC > 0 {
								boundaries = []float64{finiteVals[firstC-1], c}
							}
						}
						if len(boundaries) < maxBins && finiteVals[finiteCount-1] > c {
							afterC := sort.Search(finiteCount, func(i int) bool {
								return finiteVals[i] > c
							})
							if afterC < finiteCount {
								boundaries = append(boundaries, finiteVals[afterC])
							}
						}
					}
				}
			}
		}

		numBins := len(boundaries)
		binCounts[f] = numBins
		binBoundaries[f] = boundaries

		if numBins <= 1 {
			continue
		}

		numMids := numBins - 1
		for b := 0; b < numMids; b++ {
			mids[b] = histogramMidpoint(boundaries[b], boundaries[b+1])
		}

		for i := 0; i < nSamples; i++ {
			val := data.Features[fOffset+i]
			if math.IsInf(val, -1) {
				bins[fOffset+i] = 0
				continue
			}
			if math.IsNaN(val) || math.IsInf(val, 1) {
				bins[fOffset+i] = uint8(numMids)
				continue
			}
			lo, hi := 0, numMids
			for lo < hi {
				mid := int(uint(lo+hi) >> 1)
				if val < mids[mid] {
					hi = mid
				} else {
					lo = mid + 1
				}
			}
			bins[fOffset+i] = uint8(lo)
		}
	}

	return BinnedDataset{
		NumSamples:    nSamples,
		NumFeatures:   nFeatures,
		MaxBins:       maxBins,
		Bins:          bins,
		BinBoundaries: binBoundaries,
		BinCounts:     binCounts,
	}
}

// BuildHistogram accumulates sample weights and targets into a FeatureHistogram.
func BuildHistogram(bins []uint8, fOffset int, weights []float64, targets []float64, indices []int, hist *FeatureHistogram) {
	hist.Reset()
	for _, idx := range indices {
		b := bins[fOffset+idx]
		w := weights[idx]
		hist.Count[b]++
		hist.SumW[b] += w
		hist.SumWY[b] += w * targets[idx]
	}
}

// BuildHistogramSlice accumulates sample weights and targets over sampleIdxs[start:end] without slice allocations.
func BuildHistogramSlice(bins []uint8, fOffset int, weights []float64, targets []float64, sampleIdxs []int, start, end int, hist *FeatureHistogram) {
	hist.Reset()
	for i := start; i < end; i++ {
		idx := sampleIdxs[i]
		b := bins[fOffset+idx]
		w := weights[idx]
		hist.Count[b]++
		hist.SumW[b] += w
		hist.SumWY[b] += w * targets[idx]
	}
}

// validateHistogramLambda fails fast on negative, NaN, or infinite L2 regularization.
func validateHistogramLambda(lambda float64) {
	if lambda < 0.0 || math.IsNaN(lambda) || math.IsInf(lambda, 0) {
		panic(fmt.Sprintf("treeboost: invalid histogram L2 lambda %v; must be finite and >= 0", lambda))
	}
}

// FindBestHistogramSplit scans accumulated feature histogram bins to find the split threshold
// minimizing variance (maximizing gain). It is equivalent to FindBestHistogramSplitReg with lambda = 0.
func FindBestHistogramSplit(hist *FeatureHistogram, boundaries []float64, totalW, totalWY float64) (float64, float64, bool) {
	return FindBestHistogramSplitReg(hist, boundaries, totalW, totalWY, 0.0)
}

// FindBestHistogramSplitReg scans accumulated feature histogram bins to find the split threshold
// minimizing the L2-regularized negative gain
//
//	-(leftWY^2/(leftW+lambda) + rightWY^2/(rightW+lambda)).
//
// It panics if lambda is negative, NaN, or infinite.
func FindBestHistogramSplitReg(hist *FeatureHistogram, boundaries []float64, totalW, totalWY, lambda float64) (float64, float64, bool) {
	validateHistogramLambda(lambda)
	numBins := len(boundaries)
	if numBins <= 1 || hist == nil {
		return 0.0, math.MaxFloat64, false
	}
	if numBins > len(hist.SumW) {
		numBins = len(hist.SumW)
	}

	var histTotalW, histTotalWY float64
	for b := 0; b < numBins; b++ {
		histTotalW += hist.SumW[b]
		histTotalWY += hist.SumWY[b]
	}

	actualTotalW := totalW
	actualTotalWY := totalWY
	if histTotalW > 1e-9 {
		actualTotalW = histTotalW
		actualTotalWY = histTotalWY
	}
	if actualTotalW <= 1e-9 || math.IsNaN(actualTotalW) || math.IsInf(actualTotalW, 0) {
		return 0.0, math.MaxFloat64, false
	}

	var leftW, leftWY float64
	bestScore := math.MaxFloat64
	bestSplitVal := 0.0
	found := false

	for b := 0; b < numBins-1; b++ {
		leftW += hist.SumW[b]
		leftWY += hist.SumWY[b]

		rightW := actualTotalW - leftW
		if rightW < 0.0 || math.IsNaN(rightW) || math.IsInf(rightW, 0) {
			rightW = 0.0
		}
		rightWY := actualTotalWY - leftWY

		if leftW <= 1e-9 || rightW <= 1e-9 || math.IsNaN(leftW) || math.IsInf(leftW, 0) {
			continue
		}

		score := -((leftWY * leftWY / (leftW + lambda)) + (rightWY * rightWY / (rightW + lambda)))
		if math.IsNaN(score) || math.IsInf(score, 0) {
			continue
		}

		if score < bestScore {
			splitCandidate := histogramMidpoint(boundaries[b], boundaries[b+1])
			if math.IsNaN(splitCandidate) || math.IsInf(splitCandidate, 0) {
				continue
			}
			bestScore = score
			bestSplitVal = splitCandidate
			found = true
		}
	}

	return bestSplitVal, bestScore, found
}

// FindBestHistogramSplitWithCounts evaluates the optimal split threshold and partition metrics directly from histogram bins.
// It is equivalent to FindBestHistogramSplitWithCountsReg with lambda = 0.
func FindBestHistogramSplitWithCounts(hist *FeatureHistogram, boundaries []float64, totalW, totalWY float64, totalCount int, minChildSamples int) (splitVal float64, score float64, leftW float64, leftWY float64, rightW float64, rightWY float64, found bool) {
	return FindBestHistogramSplitWithCountsReg(hist, boundaries, totalW, totalWY, totalCount, minChildSamples, 0.0)
}

// FindBestHistogramSplitWithCountsReg evaluates the optimal split threshold and partition metrics directly from
// histogram bins using the L2-regularized negative gain
//
//	-(leftWY^2/(leftW+lambda) + rightWY^2/(rightW+lambda)).
//
// It panics if lambda is negative, NaN, or infinite.
func FindBestHistogramSplitWithCountsReg(hist *FeatureHistogram, boundaries []float64, totalW, totalWY float64, totalCount int, minChildSamples int, lambda float64) (splitVal float64, score float64, leftW float64, leftWY float64, rightW float64, rightWY float64, found bool) {
	validateHistogramLambda(lambda)
	numBins := len(boundaries)
	if numBins <= 1 || hist == nil {
		return 0.0, math.MaxFloat64, 0, 0, 0, 0, false
	}
	if numBins > len(hist.SumW) {
		numBins = len(hist.SumW)
	}
	if minChildSamples < 1 {
		minChildSamples = 1
	}

	var histTotalW, histTotalWY float64
	var histTotalCount int
	for b := 0; b < numBins; b++ {
		histTotalW += hist.SumW[b]
		histTotalWY += hist.SumWY[b]
		histTotalCount += hist.Count[b]
	}

	actualTotalW := totalW
	actualTotalWY := totalWY
	actualTotalCount := totalCount
	if histTotalW > 1e-9 {
		actualTotalW = histTotalW
		actualTotalWY = histTotalWY
	}
	if histTotalCount > 0 {
		actualTotalCount = histTotalCount
	}
	if actualTotalW <= 1e-9 || actualTotalCount < 2*minChildSamples || math.IsNaN(actualTotalW) || math.IsInf(actualTotalW, 0) {
		return 0.0, math.MaxFloat64, 0, 0, 0, 0, false
	}

	var curLeftW, curLeftWY float64
	var curLeftCount int
	bestScore := math.MaxFloat64
	bestSplitVal := 0.0
	var bestLeftW, bestLeftWY, bestRightW, bestRightWY float64

	for b := 0; b < numBins-1; b++ {
		curLeftCount += hist.Count[b]
		curRightCount := actualTotalCount - curLeftCount
		curLeftW += hist.SumW[b]
		curLeftWY += hist.SumWY[b]

		if curLeftCount < minChildSamples || curRightCount < minChildSamples {
			continue
		}

		curRightW := actualTotalW - curLeftW
		if curRightW < 0.0 || math.IsNaN(curRightW) || math.IsInf(curRightW, 0) {
			curRightW = 0.0
		}
		curRightWY := actualTotalWY - curLeftWY

		if curLeftW <= 1e-9 || curRightW <= 1e-9 || math.IsNaN(curLeftW) || math.IsInf(curLeftW, 0) {
			continue
		}

		scoreVal := -((curLeftWY * curLeftWY / (curLeftW + lambda)) + (curRightWY * curRightWY / (curRightW + lambda)))
		if math.IsNaN(scoreVal) || math.IsInf(scoreVal, 0) {
			continue
		}

		if scoreVal < bestScore {
			splitCandidate := histogramMidpoint(boundaries[b], boundaries[b+1])
			if math.IsNaN(splitCandidate) || math.IsInf(splitCandidate, 0) {
				continue
			}
			bestScore = scoreVal
			bestSplitVal = splitCandidate
			bestLeftW = curLeftW
			bestLeftWY = curLeftWY
			bestRightW = curRightW
			bestRightWY = curRightWY
			found = true
		}
	}

	return bestSplitVal, bestScore, bestLeftW, bestLeftWY, bestRightW, bestRightWY, found
}
