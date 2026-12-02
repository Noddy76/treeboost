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
	"testing"
)

func TestHistogramSplit_ZeroUnderflowWeights(t *testing.T) {
	boundaries := []float64{0.0, 10.0, 20.0, 30.0}
	var hist FeatureHistogram

	// Bins with tiny or zero weights
	hist.Count[0] = 10
	hist.SumW[0] = 1e-12
	hist.SumWY[0] = 5e-11

	hist.Count[1] = 10
	hist.SumW[1] = 1e-12
	hist.SumWY[1] = 5e-11

	// Total weight near zero
	totalW := 2e-12
	totalWY := 1e-10

	_, _, ok := FindBestHistogramSplit(&hist, boundaries, totalW, totalWY)
	if ok {
		t.Errorf("expected no split when totalW is near zero underflow, got ok=true")
	}

	_, _, leftW, _, rightW, _, okC := FindBestHistogramSplitWithCounts(&hist, boundaries, totalW, totalWY, 20, 5)
	if okC {
		t.Errorf("expected no split for degenerate weights, got okC=true")
	}
	if leftW < 0.0 || rightW < 0.0 {
		t.Errorf("child weights must not be negative: leftW=%f, rightW=%f", leftW, rightW)
	}
}

func TestHistogramSplit_Over256Bins(t *testing.T) {
	boundaries := make([]float64, 300)
	for i := range boundaries {
		boundaries[i] = float64(i)
	}
	var hist FeatureHistogram
	for i := 0; i < 256; i++ {
		hist.Count[i] = 1
		hist.SumW[i] = 1.0
		hist.SumWY[i] = float64(i)
	}
	_, _, ok := FindBestHistogramSplit(&hist, boundaries, 256.0, 1000.0)
	if !ok {
		t.Errorf("expected split found")
	}
	_, _, _, _, _, _, okC := FindBestHistogramSplitWithCounts(&hist, boundaries, 256.0, 1000.0, 256, 1)
	if !okC {
		t.Errorf("expected split found with counts")
	}
}

func TestHistogramSplit_NonFiniteBoundaries(t *testing.T) {
	boundaries := []float64{math.Inf(1), math.Inf(1)}
	var hist FeatureHistogram
	hist.Count[0] = 10
	hist.SumW[0] = 5.0
	hist.SumWY[0] = 10.0
	hist.Count[1] = 10
	hist.SumW[1] = 5.0
	hist.SumWY[1] = 20.0
	splitVal, _, ok := FindBestHistogramSplit(&hist, boundaries, 10.0, 30.0)
	if ok {
		if math.IsInf(splitVal, 0) || math.IsNaN(splitVal) {
			t.Errorf("FindBestHistogramSplit accepted non-finite splitVal: %f", splitVal)
		}
	}
}

func TestHistogramSplit_ExtremeFiniteBoundariesMidpoint(t *testing.T) {
	// 1.5e308 and 1.7e308 are finite, but sum 3.2e308 exceeds MaxFloat64 (~1.79e308).
	// Midpoint 1.6e308 is finite and must be accepted without overflowing to +Inf.
	boundaries := []float64{1.5e308, 1.7e308}
	var hist FeatureHistogram
	hist.Count[0] = 10
	hist.SumW[0] = 5.0
	hist.SumWY[0] = 10.0
	hist.Count[1] = 10
	hist.SumW[1] = 5.0
	hist.SumWY[1] = 20.0

	splitVal, _, ok := FindBestHistogramSplit(&hist, boundaries, 10.0, 30.0)
	if !ok {
		t.Fatalf("expected FindBestHistogramSplit to find split for extreme finite boundaries")
	}
	if math.IsNaN(splitVal) || math.IsInf(splitVal, 0) {
		t.Fatalf("splitVal is non-finite: %f", splitVal)
	}
	expected := 1.6e308
	if math.Abs((splitVal-expected)/expected) > 1e-12 {
		t.Errorf("expected midpoint ~%e, got %e", expected, splitVal)
	}

	splitValC, _, _, _, _, _, okC := FindBestHistogramSplitWithCounts(&hist, boundaries, 10.0, 30.0, 20, 1)
	if !okC {
		t.Fatalf("expected FindBestHistogramSplitWithCounts to find split for extreme finite boundaries")
	}
	if math.IsNaN(splitValC) || math.IsInf(splitValC, 0) {
		t.Fatalf("splitValC is non-finite: %f", splitValC)
	}
	if math.Abs((splitValC-expected)/expected) > 1e-12 {
		t.Errorf("expected midpoint with counts ~%e, got %e", expected, splitValC)
	}
}

func TestHistogramSplit_WeightDiscrepancyNonNegativeRightWeight(t *testing.T) {
	boundaries := []float64{0.0, 10.0, 20.0}
	var hist FeatureHistogram

	// Simulate parent leaf.sumW (10.0) being less than actual child histogram bin sums (15.0)
	hist.Count[0] = 10
	hist.SumW[0] = 12.0
	hist.SumWY[0] = 24.0

	hist.Count[1] = 5
	hist.SumW[1] = 3.0
	hist.SumWY[1] = 6.0

	totalW := 10.0 // Mismatched smaller totalW from parent
	totalWY := 20.0

	// FindBestHistogramSplitWithCounts reconciles totalW from hist and clamps rightW to >= 0
	splitVal, _, leftW, leftWY, rightW, rightWY, ok := FindBestHistogramSplitWithCounts(&hist, boundaries, totalW, totalWY, 15, 1)
	if !ok {
		t.Fatalf("expected valid split, got ok=false")
	}
	if rightW < 0.0 {
		t.Errorf("rightW must never be negative, got %f", rightW)
	}
	if leftW <= 0.0 {
		t.Errorf("leftW must be positive, got %f", leftW)
	}
	if math.IsNaN(splitVal) || math.IsInf(splitVal, 0) {
		t.Errorf("splitVal is non-finite: %f", splitVal)
	}
	if math.IsNaN(leftWY) || math.IsNaN(rightWY) {
		t.Errorf("weighted target sums must be finite: leftWY=%f, rightWY=%f", leftWY, rightWY)
	}
}

// FuzzFindBestHistogramSplit fuzzes histogram split evaluation.
func FuzzFindBestHistogramSplit(f *testing.F) {
	// Seed 1: standard 3-bin histogram
	f.Add(float64(10.0), float64(20.0), float64(100.0), float64(5.0), float64(5.0), float64(50.0), 10, 1)
	// Seed 2: near-zero total weight
	f.Add(float64(0.0), float64(1.0), float64(1e-10), float64(1e-10), float64(1e-10), float64(1e-9), 5, 2)
	// Seed 3: negative totalWY and unequal bin weights
	f.Add(float64(-5.0), float64(5.0), float64(50.0), float64(-150.0), float64(25.0), float64(-75.0), 30, 5)

	f.Fuzz(func(t *testing.T, b0, b1, totalW, totalWY, w0, wy0 float64, count0, minSamples int) {
		var hist FeatureHistogram
		c := count0 % 100
		if c < 0 {
			c = -c
		}
		hist.Count[0] = c
		if !math.IsNaN(w0) && !math.IsInf(w0, 0) && w0 >= 0 {
			hist.SumW[0] = w0
		}
		if !math.IsNaN(wy0) && !math.IsInf(wy0, 0) {
			hist.SumWY[0] = wy0
		}

		// Also populate bin 1
		hist.Count[1] = c + 1
		hist.SumW[1] = 1.0
		hist.SumWY[1] = 2.0

		// Generate boundaries slice with varying lengths (from 2 up to 300)
		numBins := (count0 % 300)
		if numBins < 0 {
			numBins = -numBins
		}
		if numBins < 2 {
			numBins = 2
		}
		boundaries := make([]float64, numBins)
		boundaries[0] = b0
		step := math.Abs(b1-b0) + 1.0
		if math.IsNaN(step) || math.IsInf(step, 0) {
			step = 1.0
		}
		for i := 1; i < numBins; i++ {
			boundaries[i] = b0 + float64(i)*step
		}

		splitVal, score, ok := FindBestHistogramSplit(&hist, boundaries, totalW, totalWY)
		if ok {
			if math.IsNaN(splitVal) || math.IsInf(splitVal, 0) {
				t.Fatalf("FindBestHistogramSplit produced non-finite splitVal: %f", splitVal)
			}
			if math.IsNaN(score) || math.IsInf(score, 0) {
				t.Fatalf("FindBestHistogramSplit produced non-finite score: %f", score)
			}
		}

		sVal, sScore, leftW, leftWY, rightW, rightWY, okC := FindBestHistogramSplitWithCounts(
			&hist, boundaries, totalW, totalWY, c*2, minSamples)
		if okC {
			if math.IsNaN(sVal) || math.IsInf(sVal, 0) {
				t.Fatalf("FindBestHistogramSplitWithCounts produced non-finite splitVal: %f", sVal)
			}
			if math.IsNaN(sScore) || math.IsInf(sScore, 0) {
				t.Fatalf("FindBestHistogramSplitWithCounts produced non-finite score: %f", sScore)
			}
			if leftW < 0.0 || rightW < 0.0 {
				t.Fatalf("negative child weight: leftW=%f, rightW=%f", leftW, rightW)
			}
			if math.IsNaN(leftWY) || math.IsNaN(rightWY) {
				t.Fatalf("non-finite child WY: leftWY=%f, rightWY=%f", leftWY, rightWY)
			}
		}
	})
}

// FuzzHistogramPartitionParity tests the end-to-end parity between quantized histogram binning
// and continuous in-place partitioning under discrete, bounded, and degenerate features.
func FuzzHistogramPartitionParity(f *testing.F) {
	f.Add(float64(0.0), float64(1.0), float64(10.0), float64(50.0), float64(1.0), 42)
	f.Add(float64(-1.0), float64(1.0), float64(-100.0), float64(100.0), float64(1e-10), 17)
	f.Add(float64(5.0), float64(5.0), float64(68.38), float64(68.38), float64(100.0), 99)
	f.Add(float64(0.0), float64(6.0), float64(0.0), float64(1000.0), float64(1e-5), 7)
	f.Add(float64(1.0), math.Nextafter(1.0, 2.0), float64(10.0), float64(50.0), float64(1.0), 3)
	f.Add(float64(1.5e308), float64(1.7e308), float64(1.0), float64(2.0), float64(1.0), 5)

	f.Fuzz(func(t *testing.T, f0, f1, y0, y1, weightScale float64, patternSeed int) {
		if math.IsNaN(f0) || math.IsNaN(f1) || math.IsNaN(y0) || math.IsNaN(y1) || math.IsNaN(weightScale) {
			return
		}
		if math.IsInf(f0, 0) || math.IsInf(f1, 0) || math.IsInf(y0, 0) || math.IsInf(y1, 0) || math.IsInf(weightScale, 0) {
			return
		}

		const nSamples = 32
		const nFeatures = 2
		features := make([]float64, nFeatures*nSamples)
		targets := make([]float64, nSamples)
		weights := make([]float64, nSamples)

		wBase := math.Abs(weightScale)
		if wBase <= 0.0 || math.IsNaN(wBase) {
			wBase = 1.0
		}

		for i := 0; i < nSamples; i++ {
			// Create discrete/repeated pattern on feature 0 to challenge histogram boundaries
			mod := (i + patternSeed) % 4
			if mod < 0 {
				mod += 4
			}
			switch mod {
			case 0:
				features[i] = f0
			case 1:
				features[i] = f1
			case 2:
				features[i] = f0*0.5 + f1*0.5
			default:
				features[i] = f0 + float64(i)*0.1
			}

			// Feature 1 is continuous
			features[nSamples+i] = float64(i) * 1.5

			// Targets
			if i%2 == 0 {
				targets[i] = y0
			} else {
				targets[i] = y1
			}

			// Weights
			weights[i] = wBase * (float64(i%3) + 0.1)
		}

		cd := ColumnarDataset{
			NumSamples:  nSamples,
			NumFeatures: nFeatures,
			Features:    features,
			Targets:     targets,
			Weights:     weights,
		}

		// 1. Direct check: Histogram slice vs In-place partition for both maxBins=256 and maxBins=8.
		for _, maxBins := range []int{256, 8} {
			cd.Binned = QuantizeDataset(cd, maxBins)
			var hist FeatureHistogram
			sampleIdxs := make([]int, nSamples)
			for i := range sampleIdxs {
				sampleIdxs[i] = i
			}

			BuildHistogramSlice(cd.Binned.Bins, 0, cd.Weights, cd.Targets, sampleIdxs, 0, nSamples, &hist)
			splitVal, score, leftW, leftWY, rightW, rightWY, ok := FindBestHistogramSplitWithCounts(
				&hist, cd.Binned.BinBoundaries[0], 0, 0, nSamples, 2)

			if ok {
				if math.IsNaN(splitVal) || math.IsInf(splitVal, 0) {
					t.Fatalf("maxBins=%d: splitVal is non-finite: %f", maxBins, splitVal)
				}
				if math.IsNaN(score) || math.IsInf(score, 0) {
					t.Fatalf("maxBins=%d: score is non-finite: %f", maxBins, score)
				}
				if leftW < 0.0 || rightW < 0.0 {
					t.Fatalf("maxBins=%d: negative child weight: leftW=%f, rightW=%f", maxBins, leftW, rightW)
				}
				if math.IsNaN(leftWY) || math.IsNaN(rightWY) {
					t.Fatalf("maxBins=%d: non-finite weighted sum: leftWY=%f, rightWY=%f", maxBins, leftWY, rightWY)
				}

				// Locate splitBin matching splitVal and compute exact histogram left count.
				bounds := cd.Binned.BinBoundaries[0]
				splitBin := -1
				for b := 0; b < len(bounds)-1; b++ {
					if bounds[b]*0.5+bounds[b+1]*0.5 == splitVal {
						splitBin = b
						break
					}
				}
				if splitBin < 0 {
					t.Fatalf("maxBins=%d: splitVal %v not equal to any adjacent boundary midpoint", maxBins, splitVal)
				}
				histLeftCount := 0
				for b := 0; b <= splitBin; b++ {
					histLeftCount += hist.Count[b]
				}

				// Verify in-place partitioning matches histogram count exactly and honors minChildSamples=2.
				mid := partitionSamplesInPlace(sampleIdxs, 0, nSamples, cd.Features, 0, splitVal)
				if mid != histLeftCount {
					t.Fatalf("maxBins=%d: partition parity mismatch: mid=%d != histLeftCount=%d (splitVal=%v, splitBin=%d)",
						maxBins, mid, histLeftCount, splitVal, splitBin)
				}
				if mid < 2 || nSamples-mid < 2 {
					t.Fatalf("maxBins=%d: partition violated minChildSamples=2: left=%d, right=%d",
						maxBins, mid, nSamples-mid)
				}
			}
		}

		cd.Binned = QuantizeDataset(cd, 256)

		// 2. Full Leafwise GBDT tree training on this challenging dataset
		const maxLeafBound = 500.0
		lgbParams := LightGBMParams{
			MaxDepth:        4,
			MaxLeaves:       8,
			MinChildSamples: 2,
			Estimators:      4,
			LearningRate:    0.1,
			L2LeafReg:       1.0,
			MaxLeafValue:    maxLeafBound,
		}

		trees, baseVal := TrainLeafwiseGBDTColumnar(cd, lgbParams)
		if math.IsNaN(baseVal) || math.IsInf(baseVal, 0) {
			t.Fatalf("TrainLeafwiseGBDTColumnar baseVal non-finite: %f", baseVal)
		}
		if math.Abs(baseVal) > maxLeafBound {
			t.Fatalf("TrainLeafwiseGBDTColumnar baseVal %f exceeds bound %f", baseVal, maxLeafBound)
		}

		for treeIdx, tree := range trees {
			for nodeIdx, node := range tree.Nodes {
				// Invariant A: No corrupted split node (must have both left and right children)
				if node.SplitFeature != -1 {
					if node.LeftChild < 0 || node.RightChild < 0 {
						t.Fatalf("tree %d node %d is corrupted: SplitFeature=%d but Left=%d, Right=%d",
							treeIdx, nodeIdx, node.SplitFeature, node.LeftChild, node.RightChild)
					}
				}
				// Invariant B: Leaf values must be finite and bounded
				if node.SplitFeature == -1 {
					if math.IsNaN(node.LeafValue) || math.IsInf(node.LeafValue, 0) {
						t.Fatalf("tree %d node %d has non-finite leaf value: %f", treeIdx, nodeIdx, node.LeafValue)
					}
					if math.Abs(node.LeafValue) > maxLeafBound {
						t.Fatalf("tree %d node %d leaf value %f exceeds bound %f",
							treeIdx, nodeIdx, node.LeafValue, maxLeafBound)
					}
				}
			}
		}

		// Invariant C: Evaluating tree produces finite predictions
		for i := 0; i < nSamples; i++ {
			pred := baseVal
			for _, tree := range trees {
				pred += lgbParams.LearningRate * EvaluateTreeColumnar(tree.Nodes, cd, i)
			}
			if math.IsNaN(pred) || math.IsInf(pred, 0) {
				t.Fatalf("prediction on sample %d is non-finite: %f", i, pred)
			}
		}
	})
}

// FuzzQuantizeDataset_SpecialFloats tests dataset quantization with non-finite and extreme float features.
func FuzzQuantizeDataset_SpecialFloats(f *testing.F) {
	f.Add(float64(0.0), float64(100.0), 16, 256)
	f.Add(float64(-1e5), float64(1e5), 8, 32)
	f.Add(float64(1.0), float64(1.0), 32, 64)
	f.Add(float64(1e308), float64(-1e308), 20, 128)

	f.Fuzz(func(t *testing.T, valA, valB float64, nSamples, maxBins int) {
		if nSamples < 2 {
			nSamples = 2
		}
		if nSamples > 64 {
			nSamples = 64
		}
		if maxBins < 2 {
			maxBins = 2
		}
		if maxBins > 256 {
			maxBins = 256
		}

		features := make([]float64, nSamples*2)
		for i := 0; i < nSamples; i++ {
			switch i % 5 {
			case 0:
				features[i] = valA
			case 1:
				features[i] = valB
			case 2:
				features[i] = math.NaN()
			case 3:
				features[i] = math.Inf(1)
			case 4:
				features[i] = math.Inf(-1)
			}
			features[nSamples+i] = float64(i)
		}

		cd := ColumnarDataset{
			NumSamples:  nSamples,
			NumFeatures: 2,
			Features:    features,
		}

		binned := QuantizeDataset(cd, maxBins)
		if binned.NumSamples != nSamples || binned.NumFeatures != 2 {
			t.Fatalf("unexpected dimensions: %d x %d", binned.NumSamples, binned.NumFeatures)
		}

		for fIdx := 0; fIdx < 2; fIdx++ {
			boundaries := binned.BinBoundaries[fIdx]
			if len(boundaries) < 1 {
				t.Fatalf("feature %d has empty boundaries", fIdx)
			}
			// Boundaries must be monotonic and finite
			for b := 0; b < len(boundaries); b++ {
				if math.IsNaN(boundaries[b]) || math.IsInf(boundaries[b], 0) {
					t.Fatalf("feature %d boundary %d is non-finite: %f", fIdx, b, boundaries[b])
				}
				if b > 0 && boundaries[b] <= boundaries[b-1] {
					t.Fatalf("feature %d boundaries non-monotonic: b[%d]=%f <= b[%d]=%f",
						fIdx, b, boundaries[b], b-1, boundaries[b-1])
				}
			}

			// Bins must be within [0, len(boundaries)-1]
			fOffset := fIdx * nSamples
			for i := 0; i < nSamples; i++ {
				binIdx := int(binned.Bins[fOffset+i])
				if binIdx < 0 || binIdx >= len(boundaries) {
					t.Fatalf("feature %d sample %d bin %d out of bounds [0, %d)",
						fIdx, i, binIdx, len(boundaries))
				}
			}
		}
	})
}

// FuzzQuantizeDataset_HistogramBinning fuzzes arbitrary continuous matrices (NaNs, Infs, extreme scales)
// through histogram quantization and downstream split search.
func FuzzQuantizeDataset_HistogramBinning(f *testing.F) {
	f.Add(float64(1.0), float64(2.0), float64(3.0), float64(4.0), 32)
	f.Add(float64(-1e300), float64(1e300), float64(0.0), float64(1e-15), 256)
	f.Add(math.NaN(), math.Inf(1), math.Inf(-1), float64(42.0), 64)
	f.Add(float64(0.0), float64(0.0), float64(0.0), float64(0.0), 10)

	f.Fuzz(func(t *testing.T, v1, v2, v3, v4 float64, maxBins int) {
		const nSamples = 16
		const nFeatures = 3

		if maxBins <= 0 || maxBins > 256 {
			maxBins = 256
		}

		features := make([]float64, nSamples*nFeatures)
		for f := 0; f < nFeatures; f++ {
			fOffset := f * nSamples
			for i := 0; i < nSamples; i++ {
				switch (f + i) % 4 {
				case 0:
					features[fOffset+i] = v1
				case 1:
					features[fOffset+i] = v2
				case 2:
					features[fOffset+i] = v3
				case 3:
					features[fOffset+i] = v4
				}
			}
		}

		targets := make([]float64, nSamples)
		weights := make([]float64, nSamples)
		sampleIdxs := make([]int, nSamples)
		for i := 0; i < nSamples; i++ {
			targets[i] = float64(i * 2)
			weights[i] = 1.0 + float64(i%3)
			sampleIdxs[i] = i
		}

		cd := ColumnarDataset{
			NumSamples:  nSamples,
			NumFeatures: nFeatures,
			Features:    features,
			Targets:     targets,
			Weights:     weights,
		}

		binned := QuantizeDataset(cd, maxBins)
		if binned.NumSamples != nSamples || binned.NumFeatures != nFeatures {
			t.Fatalf("quantized dataset dimensions mismatch")
		}

		var hist FeatureHistogram
		for feat := 0; feat < nFeatures; feat++ {
			fOffset := feat * nSamples
			BuildHistogramSlice(binned.Bins, fOffset, cd.Weights, cd.Targets, sampleIdxs, 0, nSamples, &hist)
			splitVal, score, ok := FindBestHistogramSplit(&hist, binned.BinBoundaries[feat], 20.0, 40.0)
			if ok {
				if math.IsNaN(splitVal) || math.IsInf(splitVal, 0) {
					t.Fatalf("non-finite splitVal: %f", splitVal)
				}
				if math.IsNaN(score) || math.IsInf(score, 0) {
					t.Fatalf("non-finite score: %f", score)
				}
			}
		}
	})
}

func lambdaTestHistogram() (*FeatureHistogram, []float64, float64, float64) {
	boundaries := []float64{0.0, 10.0, 20.0, 30.0}
	weights := []float64{1, 50, 50, 50}
	wys := []float64{10, 5, -5, -50}
	hist := &FeatureHistogram{}
	var totalW, totalWY float64
	for b := range weights {
		hist.Count[b] = int(weights[b])
		hist.SumW[b] = weights[b]
		hist.SumWY[b] = wys[b]
		totalW += weights[b]
		totalWY += wys[b]
	}
	return hist, boundaries, totalW, totalWY
}

func TestHistogramSplitReg_LambdaZeroMatchesLegacy(t *testing.T) {
	hist, boundaries, totalW, totalWY := lambdaTestHistogram()

	wantVal, wantScore, wantOK := FindBestHistogramSplit(hist, boundaries, totalW, totalWY)
	gotVal, gotScore, gotOK := FindBestHistogramSplitReg(hist, boundaries, totalW, totalWY, 0.0)
	if gotVal != wantVal || gotScore != wantScore || gotOK != wantOK {
		t.Fatalf("Reg(lambda=0) = (%v,%v,%v); legacy = (%v,%v,%v)", gotVal, gotScore, gotOK, wantVal, wantScore, wantOK)
	}

	w1 := FindBestHistogramSplitWithCounts
	w2 := FindBestHistogramSplitWithCountsReg
	v1, s1, lw1, lwy1, rw1, rwy1, ok1 := w1(hist, boundaries, totalW, totalWY, 151, 1)
	v2, s2, lw2, lwy2, rw2, rwy2, ok2 := w2(hist, boundaries, totalW, totalWY, 151, 1, 0.0)
	if v1 != v2 || s1 != s2 || lw1 != lw2 || lwy1 != lwy2 || rw1 != rw2 || rwy1 != rwy2 || ok1 != ok2 {
		t.Fatalf("WithCountsReg(lambda=0) diverges from legacy wrapper")
	}
}

func TestHistogramSplitReg_LambdaSuppressesLowWeightOutlierBin(t *testing.T) {
	hist, boundaries, totalW, totalWY := lambdaTestHistogram()

	// Unregularized: the single-sample outlier bin (W=1, mean 10) wins at boundary 0 (split 5.0).
	val, _, ok := FindBestHistogramSplitReg(hist, boundaries, totalW, totalWY, 0.0)
	if !ok || val != 5.0 {
		t.Fatalf("lambda=0: got split %v (ok=%v), want 5.0", val, ok)
	}

	// Regularized: the outlier's contribution is shrunk and the well-supported split at boundary 2 wins.
	val, score, ok := FindBestHistogramSplitReg(hist, boundaries, totalW, totalWY, 5.0)
	if !ok || val != 25.0 {
		t.Fatalf("lambda=5: got split %v (ok=%v), want 25.0", val, ok)
	}
	leftWY, leftW := 10.0, 101.0 // bins 0..2: WY = 10+5-5, W = 1+50+50
	rightWY, rightW := -50.0, 50.0
	want := -((leftWY*leftWY)/(leftW+5.0) + (rightWY*rightWY)/(rightW+5.0))
	if math.Abs(score-want) > 1e-9 {
		t.Fatalf("lambda=5 score = %v, want %v", score, want)
	}

	cVal, _, lw, lwy, rw, rwy, cOK := FindBestHistogramSplitWithCountsReg(hist, boundaries, totalW, totalWY, 151, 1, 5.0)
	if !cOK || cVal != 25.0 || lw != 101 || lwy != 10 || rw != 50 || rwy != -50 {
		t.Fatalf("WithCountsReg lambda=5 = (%v, lw=%v, lwy=%v, rw=%v, rwy=%v, ok=%v)", cVal, lw, lwy, rw, rwy, cOK)
	}
}

func TestHistogramSplitReg_InvalidLambdaPanics(t *testing.T) {
	hist, boundaries, totalW, totalWY := lambdaTestHistogram()
	for _, lambda := range []float64{-1.0, math.NaN(), math.Inf(1)} {
		for name, fn := range map[string]func(){
			"Reg": func() { FindBestHistogramSplitReg(hist, boundaries, totalW, totalWY, lambda) },
			"WithCountsReg": func() {
				FindBestHistogramSplitWithCountsReg(hist, boundaries, totalW, totalWY, 151, 1, lambda)
			},
		} {
			func() {
				defer func() {
					if recover() == nil {
						t.Errorf("%s(lambda=%v) did not panic", name, lambda)
					}
				}()
				fn()
			}()
		}
	}
}

func TestHistogramPartitionParity_ContinuousAndSpecialFloats(t *testing.T) {
	checkParity := func(t *testing.T, name string, features []float64, maxBins int, minChildSamples int) BinnedDataset {
		t.Helper()
		n := len(features)
		targets := make([]float64, n)
		weights := make([]float64, n)
		for i := 0; i < n; i++ {
			targets[i] = float64(i%17) - 8.0
			weights[i] = 1.0 + float64(i%5)*0.25
		}
		cd := ColumnarDataset{
			NumSamples:  n,
			NumFeatures: 1,
			Features:    features,
			Targets:     targets,
			Weights:     weights,
		}
		binned := QuantizeDataset(cd, maxBins)
		bounds := binned.BinBoundaries[0]
		if len(bounds) < 1 || len(bounds) > maxBins {
			t.Fatalf("%s: len(bounds)=%d out of [1, %d]", name, len(bounds), maxBins)
		}
		if binned.BinCounts[0] != len(bounds) {
			t.Fatalf("%s: BinCounts[0]=%d != len(bounds)=%d", name, binned.BinCounts[0], len(bounds))
		}
		for b := 0; b < len(bounds); b++ {
			if math.IsNaN(bounds[b]) || math.IsInf(bounds[b], 0) {
				t.Fatalf("%s: non-finite boundary[%d]=%v", name, b, bounds[b])
			}
			if b > 0 && bounds[b] <= bounds[b-1] {
				t.Fatalf("%s: non-strictly-increasing boundaries[%d]=%v <= [%d]=%v", name, b, bounds[b], b-1, bounds[b-1])
			}
		}

		sampleIdxs := make([]int, n)
		for i := range sampleIdxs {
			sampleIdxs[i] = i
		}
		var hist FeatureHistogram
		BuildHistogramSlice(binned.Bins, 0, weights, targets, sampleIdxs, 0, n, &hist)

		// Verify exact bijection and partition parity at EVERY bin boundary b.
		var cumCount int
		var cumW, cumWY float64
		for b := 0; b < len(bounds)-1; b++ {
			cumCount += hist.Count[b]
			cumW += hist.SumW[b]
			cumWY += hist.SumWY[b]
			splitVal := bounds[b]*0.5 + bounds[b+1]*0.5
			if math.IsNaN(splitVal) || math.IsInf(splitVal, 0) {
				t.Fatalf("%s: non-finite midpoint at b=%d: %v", name, b, splitVal)
			}

			for i := 0; i < n; i++ {
				x := features[i]
				inLeftBin := int(binned.Bins[i]) <= b
				inLeftRoute := !math.IsNaN(x) && x < splitVal
				if inLeftBin != inLeftRoute {
					t.Fatalf("%s: bijection violation at b=%d sample=%d x=%v: bin=%d (<=%d is %v) vs x<%v is %v",
						name, b, i, x, binned.Bins[i], b, inLeftBin, splitVal, inLeftRoute)
				}
			}

			for i := range sampleIdxs {
				sampleIdxs[i] = i
			}
			mid := partitionSamplesInPlace(sampleIdxs, 0, n, features, 0, splitVal)
			if mid != cumCount {
				t.Fatalf("%s: b=%d partition mid=%d != hist cumCount=%d (splitVal=%v)", name, b, mid, cumCount, splitVal)
			}
			var partW, partWY float64
			for i := 0; i < mid; i++ {
				idx := sampleIdxs[i]
				partW += weights[idx]
				partWY += weights[idx] * targets[idx]
			}
			if math.Abs(partW-cumW) > 1e-9*math.Max(1.0, math.Abs(cumW)) {
				t.Fatalf("%s: b=%d leftW mismatch: partition=%v vs hist=%v", name, b, partW, cumW)
			}
			if math.Abs(partWY-cumWY) > 1e-9*math.Max(1.0, math.Abs(cumWY)) {
				t.Fatalf("%s: b=%d leftWY mismatch: partition=%v vs hist=%v", name, b, partWY, cumWY)
			}
		}

		// Verify FindBestHistogramSplitWithCountsReg matches partitionSamplesInPlace exactly.
		splitVal, _, leftW, leftWY, rightW, rightWY, ok := FindBestHistogramSplitWithCountsReg(&hist, bounds, 0, 0, n, minChildSamples, 1.0)
		if ok {
			for i := range sampleIdxs {
				sampleIdxs[i] = i
			}
			mid := partitionSamplesInPlace(sampleIdxs, 0, n, features, 0, splitVal)
			if mid < minChildSamples || n-mid < minChildSamples {
				t.Fatalf("%s: best split violated minChildSamples=%d: left=%d right=%d", name, minChildSamples, mid, n-mid)
			}
			var partLW, partLWY, partRW, partRWY float64
			for i := 0; i < mid; i++ {
				idx := sampleIdxs[i]
				partLW += weights[idx]
				partLWY += weights[idx] * targets[idx]
			}
			for i := mid; i < n; i++ {
				idx := sampleIdxs[i]
				partRW += weights[idx]
				partRWY += weights[idx] * targets[idx]
			}
			if math.Abs(partLW-leftW) > 1e-9*math.Max(1.0, math.Abs(leftW)) ||
				math.Abs(partRW-rightW) > 1e-9*math.Max(1.0, math.Abs(rightW)) ||
				math.Abs(partLWY-leftWY) > 1e-9*math.Max(1.0, math.Abs(leftWY)) ||
				math.Abs(partRWY-rightWY) > 1e-9*math.Max(1.0, math.Abs(rightWY)) {
				t.Fatalf("%s: best split stats mismatch: part=(%v,%v,%v,%v) vs hist=(%v,%v,%v,%v)",
					name, partLW, partLWY, partRW, partRWY, leftW, leftWY, rightW, rightWY)
			}
		}
		return binned
	}

	// 1. Continuous N=1000 across maxBins=256, 16, 2
	cont := make([]float64, 1000)
	for i := range cont {
		cont[i] = float64(i)*0.37 - 185.0
	}
	checkParity(t, "continuous_1000_256", cont, 256, 5)
	checkParity(t, "continuous_1000_16", cont, 16, 5)
	checkParity(t, "continuous_1000_2", cont, 2, 5)

	// 2. Extreme finite boundaries & opposite signs
	extreme := make([]float64, 40)
	for i := range extreme {
		if i < 20 {
			extreme[i] = 1.5e308
		} else {
			extreme[i] = 1.7e308
		}
	}
	checkParity(t, "extreme_1.5e308_1.7e308", extreme, 256, 2)

	oppExtreme := make([]float64, 40)
	for i := range oppExtreme {
		if i < 20 {
			oppExtreme[i] = -1e308
		} else {
			oppExtreme[i] = 1e308
		}
	}
	checkParity(t, "extreme_neg1e308_pos1e308", oppExtreme, 256, 2)

	maxAdj := make([]float64, 40)
	for i := range maxAdj {
		if i < 20 {
			maxAdj[i] = math.Nextafter(math.MaxFloat64, 0)
		} else {
			maxAdj[i] = math.MaxFloat64
		}
	}
	checkParity(t, "maxfloat_1ulp_adj", maxAdj, 256, 2)

	// 3. 1-ULP adjacent normal floats and subnormals + negative zero
	ulp1 := make([]float64, 60)
	v0 := 1.0
	v1 := math.Nextafter(v0, 2.0)
	v2 := math.Nextafter(v1, 2.0)
	for i := range ulp1 {
		switch i % 3 {
		case 0:
			ulp1[i] = v0
		case 1:
			ulp1[i] = v1
		default:
			ulp1[i] = v2
		}
	}
	checkParity(t, "1ulp_adjacent_normals", ulp1, 256, 2)

	subnorm := make([]float64, 60)
	negZero := math.Copysign(0.0, -1.0)
	for i := range subnorm {
		switch i % 4 {
		case 0:
			subnorm[i] = -math.SmallestNonzeroFloat64
		case 1:
			subnorm[i] = negZero
		case 2:
			subnorm[i] = 0.0
		default:
			subnorm[i] = math.SmallestNonzeroFloat64
		}
	}
	checkParity(t, "subnormals_and_negzero", subnorm, 256, 2)

	// 4. Special floats (NaN, +Inf, -Inf, -0.0) mixed with continuous values
	special := make([]float64, 200)
	for i := range special {
		switch i % 10 {
		case 0:
			special[i] = math.NaN()
		case 1:
			special[i] = math.Inf(1)
		case 2:
			special[i] = math.Inf(-1)
		case 3:
			special[i] = negZero
		default:
			special[i] = float64(i) * 0.5
		}
	}
	checkParity(t, "mixed_special_floats_16", special, 16, 2)
	checkParity(t, "mixed_special_floats_256", special, 256, 2)

	// 5. All-NaN/Inf feature
	allSpecial := []float64{math.NaN(), math.Inf(1), math.Inf(-1), math.NaN(), math.Inf(1), math.Inf(-1)}
	binnedAllSpecial := checkParity(t, "all_nan_inf", allSpecial, 256, 1)
	if len(binnedAllSpecial.BinBoundaries[0]) != 1 || binnedAllSpecial.BinBoundaries[0][0] != 0.0 {
		t.Fatalf("all-NaN/Inf feature: expected boundaries [0.0], got %v", binnedAllSpecial.BinBoundaries[0])
	}

	// 6. Massive-tie safeguard with maxBins=2
	massiveTiesRight := make([]float64, 1000)
	for i := 900; i < 1000; i++ {
		massiveTiesRight[i] = float64(i - 899)
	}
	binnedTiesRight := checkParity(t, "massive_ties_right_maxBins2", massiveTiesRight, 2, 2)
	if len(binnedTiesRight.BinBoundaries[0]) != 2 {
		t.Fatalf("massive ties (maxBins=2) collapsed to %d bin(s): %v", len(binnedTiesRight.BinBoundaries[0]), binnedTiesRight.BinBoundaries[0])
	}

	massiveTiesBoth := make([]float64, 1000)
	for i := 0; i < 50; i++ {
		massiveTiesBoth[i] = float64(i - 50)
	}
	for i := 950; i < 1000; i++ {
		massiveTiesBoth[i] = float64(i - 949)
	}
	binnedTiesBoth := checkParity(t, "massive_ties_both_maxBins2", massiveTiesBoth, 2, 2)
	if len(binnedTiesBoth.BinBoundaries[0]) != 2 {
		t.Fatalf("massive ties both sides (maxBins=2) expected 2 bins, got %d: %v", len(binnedTiesBoth.BinBoundaries[0]), binnedTiesBoth.BinBoundaries[0])
	}

	// 7. agilecast critical contract: bimodal 495x1.0 + 5x1e6 -> exact [1.0, 1e6]
	bimodal := make([]float64, 500)
	for i := 0; i < 495; i++ {
		bimodal[i] = 1.0
	}
	for i := 495; i < 500; i++ {
		bimodal[i] = 1e6
	}
	binnedBimodal := checkParity(t, "agilecast_bimodal", bimodal, 256, 2)
	gotBounds := binnedBimodal.BinBoundaries[0]
	if len(gotBounds) != 2 || gotBounds[0] != 1.0 || gotBounds[1] != 1e6 {
		t.Fatalf("agilecast bimodal contract failed: expected [1.0, 1e6], got %v", gotBounds)
	}
}
