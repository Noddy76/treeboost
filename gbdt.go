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
)

// DefaultMaxLeafValue defines the default ceiling on individual tree leaf predictions (1e4).
const DefaultMaxLeafValue = 1e4

func resolveMaxLeafValue(val float64) float64 {
	if val <= 0.0 || math.IsNaN(val) || math.IsInf(val, 0) {
		return DefaultMaxLeafValue
	}
	return val
}

func clampLeafValue(val float64, maxLeaf float64) float64 {
	if maxLeaf <= 0.0 || math.IsNaN(maxLeaf) || math.IsInf(maxLeaf, 0) {
		maxLeaf = DefaultMaxLeafValue
	}
	if math.IsNaN(val) {
		return 0.0
	}
	if math.IsInf(val, 1) || val > maxLeaf {
		return maxLeaf
	}
	if math.IsInf(val, -1) || val < -maxLeaf {
		return -maxLeaf
	}
	return val
}

// validateColsampleErr ensures colsample ratios are strictly valid numbers in [0.0, 1.0].
func validateColsampleErr(name string, val float64) error {
	if math.IsNaN(val) || math.IsInf(val, 0) || val < 0.0 || val > 1.0 {
		return fmt.Errorf("treeboost: invalid %s %v; must be finite and in [0.0, 1.0]", name, val)
	}
	return nil
}

// validateColsample ensures colsample ratios are strictly valid numbers in [0.0, 1.0].
func validateColsample(name string, val float64) {
	if err := validateColsampleErr(name, val); err != nil {
		panic(err.Error())
	}
}

// resolveColsample returns 1.0 if val is 0.0 (or default), validating bounds.
func resolveColsample(name string, val float64) float64 {
	validateColsample(name, val)
	if val <= 0.0 {
		return 1.0
	}
	return val
}

// validateEarlyStoppingErr ensures patience is non-negative.
func validateEarlyStoppingErr(patience int) error {
	if patience < 0 {
		return fmt.Errorf("treeboost: invalid early stopping patience %d; must be >= 0", patience)
	}
	return nil
}

// validateEarlyStopping ensures patience is non-negative.
func validateEarlyStopping(patience int) {
	if err := validateEarlyStoppingErr(patience); err != nil {
		panic(err.Error())
	}
}

// validateEnsembleWeightErr ensures an ensemble component weight is finite and non-negative.
// Zero weights (including all-zero weight ensembles) are permitted.
func validateEnsembleWeightErr(name string, w float64) error {
	if math.IsNaN(w) || math.IsInf(w, 0) || w < 0.0 {
		return fmt.Errorf("treeboost: invalid %s %v; must be finite and >= 0", name, w)
	}
	return nil
}

// validateLearningRateErr ensures a GBDT learning rate is finite and non-negative.
// A zero learning rate is permitted.
func validateLearningRateErr(name string, lr float64) error {
	if math.IsNaN(lr) || math.IsInf(lr, 0) || lr < 0.0 {
		return fmt.Errorf("treeboost: invalid %s %v; must be finite and >= 0", name, lr)
	}
	return nil
}

// validateLearningRate ensures a GBDT learning rate is finite and non-negative.
func validateLearningRate(name string, lr float64) {
	if err := validateLearningRateErr(name, lr); err != nil {
		panic(err.Error())
	}
}

// resolveValidationColumnar prepares a validation ColumnarDataset from either params.ValidationData or params.ValidationX/Y/W.
func resolveValidationColumnar(data ColumnarDataset, valData ColumnarDataset, valX []FeatureVector, valY []float64, valW []float64) ColumnarDataset {
	if valData.NumSamples > 0 && len(valData.Targets) == valData.NumSamples {
		if len(valData.Weights) == 0 {
			weights := make([]float64, valData.NumSamples)
			for i := range weights {
				weights[i] = 1.0
			}
			valData.Weights = weights
		}
		return valData
	}
	if len(valX) > 0 && len(valY) == len(valX) {
		vd := ToColumnar(valX, valY, valW)
		if len(vd.Weights) == 0 && vd.NumSamples > 0 {
			weights := make([]float64, vd.NumSamples)
			for i := range weights {
				weights[i] = 1.0
			}
			vd.Weights = weights
		}
		return vd
	}
	return ColumnarDataset{NumSamples: 0}
}

// computeValidationLoss evaluates either Pinball loss or MSE over validation predictions.
func computeValidationLoss(valData ColumnarDataset, preds []float64, isPinball bool, quantile float64) float64 {
	n := valData.NumSamples
	if n == 0 || len(preds) != n {
		return 0.0
	}
	if isPinball {
		return PinballLoss(valData.Targets, preds, valData.Weights, quantile)
	}
	var totalW, sse float64
	for i := 0; i < n; i++ {
		w := 1.0
		if len(valData.Weights) > i {
			w = valData.Weights[i]
		}
		diff := valData.Targets[i] - preds[i]
		sse += w * diff * diff
		totalW += w
	}
	if totalW <= 1e-9 {
		return 0.0
	}
	return sse / totalW
}

// hasPopulatedBinned reports whether any field of b is populated.
func hasPopulatedBinned(b BinnedDataset) bool {
	return b.NumSamples != 0 || b.NumFeatures != 0 || b.MaxBins != 0 ||
		len(b.Bins) > 0 || len(b.BinBoundaries) > 0 || len(b.BinCounts) > 0
}

// validateColumnarDatasetErr checks structural dimensions, slice lengths, integer overflow,
// and (when validateBinned is true or any Binned field is populated) pre-binned matrix shape.
func validateColumnarDatasetErr(data ColumnarDataset, validateBinned bool) error {
	if data.NumSamples < 0 {
		return fmt.Errorf("treeboost: invalid NumSamples %d; must be >= 0", data.NumSamples)
	}
	if data.NumFeatures < 0 {
		return fmt.Errorf("treeboost: invalid NumFeatures %d; must be >= 0", data.NumFeatures)
	}
	n := data.NumSamples
	f := data.NumFeatures
	if n > 0 && f > 0 && f > math.MaxInt/n {
		return fmt.Errorf("treeboost: feature matrix dimensions overflow int: NumSamples=%d, NumFeatures=%d", n, f)
	}
	if len(data.Targets) != n {
		return fmt.Errorf("treeboost: length mismatch: len(Targets)=%d != NumSamples=%d", len(data.Targets), n)
	}
	if len(data.Weights) > 0 && len(data.Weights) != n {
		return fmt.Errorf("treeboost: length mismatch: len(Weights)=%d != NumSamples=%d", len(data.Weights), n)
	}
	expectedElems := n * f
	if len(data.Features) != expectedElems {
		return fmt.Errorf("treeboost: length mismatch: len(Features)=%d != NumSamples*NumFeatures=%d", len(data.Features), expectedElems)
	}
	if n > 0 && f > 0 && (hasPopulatedBinned(data.Binned) || validateBinned) {
		b := data.Binned
		if b.NumSamples != n || b.NumFeatures != f || len(b.Bins) != expectedElems || len(b.BinBoundaries) != f {
			return fmt.Errorf("treeboost: pre-binned dataset shape (%d samples x %d features, bins=%d, boundaries=%d) does not match columnar dataset (%d x %d)",
				b.NumSamples, b.NumFeatures, len(b.Bins), len(b.BinBoundaries), n, f)
		}
		if len(b.BinCounts) > 0 && len(b.BinCounts) != f {
			return fmt.Errorf("treeboost: pre-binned BinCounts length %d != NumFeatures %d", len(b.BinCounts), f)
		}
	}
	return nil
}

// prepareColumnarDataset validates data, fills unit weights if empty, and quantizes unbinned
// datasets when needBinned is true. Passed by value so the caller's struct is never mutated.
func prepareColumnarDataset(data ColumnarDataset, needBinned bool) ColumnarDataset {
	if err := validateColumnarDatasetErr(data, false); err != nil {
		panic(err.Error())
	}
	n := data.NumSamples
	if n == 0 {
		return data
	}
	if len(data.Weights) == 0 {
		weights := make([]float64, n)
		for i := range weights {
			weights[i] = 1.0
		}
		data.Weights = weights
	}
	if needBinned && data.NumFeatures > 0 && !hasPopulatedBinned(data.Binned) {
		data.Binned = QuantizeDataset(data, 256)
	}
	return data
}
