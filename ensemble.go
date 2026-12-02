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
	"time"
)

// EnsembleConfig specifies individual algorithm parameters and weighted contribution ratios.
type EnsembleConfig struct {
	MaxLeafValue          float64          `json:"max_leaf_value,omitempty"`
	CatBoostWeight        float64          `json:"catboost_weight"`
	LightGBMWeight        float64          `json:"lightgbm_weight"`
	ExtraTreesWeight      float64          `json:"extratrees_weight"`
	LossFunction          string           `json:"loss_function,omitempty"`
	Quantile              float64          `json:"quantile,omitempty"`
	ColsampleByTree       float64          `json:"colsample_bytree,omitempty"`
	ColsampleByNode       float64          `json:"colsample_bynode,omitempty"`
	EarlyStoppingPatience int              `json:"early_stopping_patience,omitempty"`
	ValidationData        ColumnarDataset  `json:"-"`
	ValidationX           []FeatureVector  `json:"-"`
	ValidationY           []float64        `json:"-"`
	ValidationW           []float64        `json:"-"`
	CatBoost              CatBoostParams   `json:"catboost"`
	LightGBM              LightGBMParams   `json:"lightgbm"`
	ExtraTrees            ExtraTreesParams `json:"extratrees"`
}

// DefaultEnsembleConfig returns a balanced, standard default configuration combining
// Symmetric GBDT, Leaf-wise GBDT, and ExtraTrees into an equal-weight ensemble.
func DefaultEnsembleConfig() EnsembleConfig {
	return EnsembleConfig{
		MaxLeafValue:     DefaultMaxLeafValue,
		CatBoostWeight:   1.0 / 3.0,
		LightGBMWeight:   1.0 / 3.0,
		ExtraTreesWeight: 1.0 / 3.0,
		CatBoost: CatBoostParams{
			Depth:        6,
			Iterations:   500,
			LearningRate: 0.05,
			L2LeafReg:    3.0,
		},
		LightGBM: LightGBMParams{
			MaxDepth:        5,
			MaxLeaves:       31,
			MinChildSamples: 20,
			Estimators:      500,
			LearningRate:    0.05,
			L2LeafReg:       1.0,
		},
		ExtraTrees: ExtraTreesParams{
			Estimators:     700,
			MinSamplesLeaf: 4,
			MaxFeatures:    1.0,
		},
	}
}

// DefaultQuantileEnsembleConfig returns an ensemble configuration optimized for quantile regression,
// setting CatBoostWeight: 0.5, LightGBMWeight: 0.5, ExtraTreesWeight: 0.0, and ExtraTrees.Estimators: 0.
func DefaultQuantileEnsembleConfig(quantile float64) EnsembleConfig {
	validateQuantileParams(LossPinball, quantile)
	cfg := DefaultEnsembleConfig()
	cfg.LossFunction = LossPinball
	cfg.Quantile = quantile
	cfg.CatBoostWeight = 0.5
	cfg.LightGBMWeight = 0.5
	cfg.ExtraTreesWeight = 0.0
	cfg.CatBoost.LossFunction = LossPinball
	cfg.CatBoost.Quantile = quantile
	cfg.LightGBM.LossFunction = LossPinball
	cfg.LightGBM.Quantile = quantile
	cfg.ExtraTrees.LossFunction = LossPinball
	cfg.ExtraTrees.Quantile = quantile
	cfg.ExtraTrees.Estimators = 0
	return cfg
}

// ScaleTreeLeavesInPlace scales tree leaf values in place without allocating a new slice.
func ScaleTreeLeavesInPlace(tree *Tree, factor float64) {
	for i := range tree.Nodes {
		if tree.Nodes[i].SplitFeature == -1 {
			tree.Nodes[i].LeafValue *= factor
		}
	}
}

// validateEnsembleConfigForFeaturesErr validates ensemble loss functions, weights, learning rates,
// early stopping patience, feature subsampling settings, and top-level/nested validation inputs.
// When expectedFeatures >= 0, populated validation datasets must match expectedFeatures.
func validateEnsembleConfigForFeaturesErr(config EnsembleConfig, expectedFeatures int) error {
	if err := validateLossFunctionErr(config.LossFunction, config.Quantile); err != nil {
		return err
	}
	if err := validateLossFunctionErr(config.CatBoost.LossFunction, config.CatBoost.Quantile); err != nil {
		return err
	}
	if err := validateLossFunctionErr(config.LightGBM.LossFunction, config.LightGBM.Quantile); err != nil {
		return err
	}
	if err := validateLossFunctionErr(config.ExtraTrees.LossFunction, config.ExtraTrees.Quantile); err != nil {
		return err
	}
	if err := validateEnsembleWeightErr("catboost_weight", config.CatBoostWeight); err != nil {
		return err
	}
	if err := validateEnsembleWeightErr("lightgbm_weight", config.LightGBMWeight); err != nil {
		return err
	}
	if err := validateEnsembleWeightErr("extratrees_weight", config.ExtraTreesWeight); err != nil {
		return err
	}
	if err := validateLearningRateErr("catboost learning_rate", config.CatBoost.LearningRate); err != nil {
		return err
	}
	if err := validateLearningRateErr("lightgbm learning_rate", config.LightGBM.LearningRate); err != nil {
		return err
	}
	if err := validateEarlyStoppingErr(config.EarlyStoppingPatience); err != nil {
		return err
	}
	if err := validateEarlyStoppingErr(config.CatBoost.EarlyStoppingPatience); err != nil {
		return err
	}
	if err := validateEarlyStoppingErr(config.LightGBM.EarlyStoppingPatience); err != nil {
		return err
	}
	if err := validateColsampleErr("colsample_bytree", config.ColsampleByTree); err != nil {
		return err
	}
	if err := validateColsampleErr("colsample_bynode", config.ColsampleByNode); err != nil {
		return err
	}
	if err := validateColsampleErr("colsample_bytree", config.CatBoost.ColsampleByTree); err != nil {
		return err
	}
	if err := validateColsampleErr("colsample_bynode", config.CatBoost.ColsampleByNode); err != nil {
		return err
	}
	if err := validateColsampleErr("colsample_bytree", config.LightGBM.ColsampleByTree); err != nil {
		return err
	}
	if err := validateColsampleErr("colsample_bynode", config.LightGBM.ColsampleByNode); err != nil {
		return err
	}
	if err := validateValidationInputsErr(config.ValidationData, config.ValidationX, config.ValidationY, config.ValidationW, expectedFeatures); err != nil {
		return err
	}
	if err := validateValidationInputsErr(config.CatBoost.ValidationData, config.CatBoost.ValidationX, config.CatBoost.ValidationY, config.CatBoost.ValidationW, expectedFeatures); err != nil {
		return err
	}
	if err := validateValidationInputsErr(config.LightGBM.ValidationData, config.LightGBM.ValidationX, config.LightGBM.ValidationY, config.LightGBM.ValidationW, expectedFeatures); err != nil {
		return err
	}
	return nil
}

// validateEnsembleConfigErr validates ensemble loss functions, weights, learning rates,
// early stopping patience, feature subsampling settings, and validation inputs, returning a descriptive error if invalid.
func validateEnsembleConfigErr(config EnsembleConfig) error {
	return validateEnsembleConfigForFeaturesErr(config, -1)
}

// validateEnsembleConfig fails fast on invalid ensemble hyperparameters.
func validateEnsembleConfig(config EnsembleConfig) {
	if err := validateEnsembleConfigErr(config); err != nil {
		panic(err.Error())
	}
}

// normalizeEnsembleWeights zeroes weights for disabled components and normalizes active
// component weights to sum to 1.0 without overflowing or underflowing on extreme finite scales.
//
// ExtraTreesWeight is always zeroed when etEst <= 0 (ExtraTrees has no baseValue).
// When at least one component has estimators > 0, CatBoostWeight (cbIters <= 0) and
// LightGBMWeight (lgbEst <= 0) are also zeroed so disabled components do not dilute active
// predictions with a constant baseValue. If all three components have <= 0 estimators,
// CatBoostWeight and LightGBMWeight are preserved and normalized so constant baseValue models work.
// All-zero weight configurations return (0, 0, 0).
func normalizeEnsembleWeights(cbW, lgbW, etW float64, cbIters, lgbEst, etEst int) (float64, float64, float64) {
	if cbW == 0 {
		cbW = 0.0
	}
	if lgbW == 0 {
		lgbW = 0.0
	}
	if etW == 0 {
		etW = 0.0
	}

	if etEst <= 0 {
		etW = 0.0
	}
	if cbIters > 0 || lgbEst > 0 || etEst > 0 {
		if cbIters <= 0 {
			cbW = 0.0
		}
		if lgbEst <= 0 {
			lgbW = 0.0
		}
	}

	maxW := math.Max(cbW, math.Max(lgbW, etW))
	if maxW <= 0.0 {
		return 0.0, 0.0, 0.0
	}

	total := cbW + lgbW + etW
	if !math.IsInf(total, 0) && math.Abs(total-1.0) <= 1e-12 {
		return cbW, lgbW, etW
	}

	cbS, lgbS, etS := cbW/maxW, lgbW/maxW, etW/maxW
	sumS := cbS + lgbS + etS
	return cbS / sumS, lgbS / sumS, etS / sumS
}

// TrainEnsembleWithWeights trains a multi-algorithm tree ensemble on row-oriented feature vectors X.
// It converts X to a pre-binned ColumnarDataset once and delegates to TrainEnsembleColumnar.
func TrainEnsembleWithWeights(X []FeatureVector, Y []float64, W []float64, config EnsembleConfig) *Model {
	validateEnsembleConfig(config)

	if len(X) != len(Y) {
		panic(fmt.Sprintf("treeboost: length mismatch: len(X)=%d != len(Y)=%d", len(X), len(Y)))
	}
	if len(W) > 0 && len(W) != len(Y) {
		panic(fmt.Sprintf("treeboost: length mismatch: len(W)=%d != len(Y)=%d", len(W), len(Y)))
	}
	if len(W) == 0 && len(Y) > 0 {
		W = make([]float64, len(Y))
		for i := range W {
			W[i] = 1.0
		}
	}

	return TrainEnsembleColumnar(ToColumnar(X, Y, W), config)
}

func clampSubModelMaxLeaf(subMax, maxLeaf float64) float64 {
	if subMax <= 0.0 || subMax > maxLeaf || math.IsNaN(subMax) || math.IsInf(subMax, 0) {
		return maxLeaf
	}
	return subMax
}

func resolveEnsembleSubConfigs(config EnsembleConfig, sharedValData ColumnarDataset) (CatBoostParams, LightGBMParams, ExtraTreesParams, float64) {
	if config.LossFunction == LossPinball {
		if config.CatBoost.LossFunction == "" {
			config.CatBoost.LossFunction = LossPinball
			config.CatBoost.Quantile = config.Quantile
		}
		if config.LightGBM.LossFunction == "" {
			config.LightGBM.LossFunction = LossPinball
			config.LightGBM.Quantile = config.Quantile
		}
		if config.ExtraTrees.LossFunction == "" {
			config.ExtraTrees.LossFunction = LossPinball
			config.ExtraTrees.Quantile = config.Quantile
		}
	}
	cbParams := config.CatBoost
	lgbParams := config.LightGBM
	etParams := config.ExtraTrees

	// Propagate EnsembleConfig level colsample and early stopping parameters if not explicitly set on sub-models.
	// Only resolved unbinned sharedValData is propagated (never raw ValidationX/Y/W).
	if cbParams.ColsampleByTree <= 0.0 && config.ColsampleByTree > 0.0 {
		cbParams.ColsampleByTree = config.ColsampleByTree
	}
	if cbParams.ColsampleByNode <= 0.0 && config.ColsampleByNode > 0.0 {
		cbParams.ColsampleByNode = config.ColsampleByNode
	}
	if cbParams.EarlyStoppingPatience <= 0 && config.EarlyStoppingPatience > 0 {
		cbParams.EarlyStoppingPatience = config.EarlyStoppingPatience
	}
	if cbParams.ValidationData.NumSamples == 0 && len(cbParams.ValidationX) == 0 && sharedValData.NumSamples > 0 {
		cbParams.ValidationData = sharedValData
	}

	if lgbParams.ColsampleByTree <= 0.0 && config.ColsampleByTree > 0.0 {
		lgbParams.ColsampleByTree = config.ColsampleByTree
	}
	if lgbParams.ColsampleByNode <= 0.0 && config.ColsampleByNode > 0.0 {
		lgbParams.ColsampleByNode = config.ColsampleByNode
	}
	if lgbParams.EarlyStoppingPatience <= 0 && config.EarlyStoppingPatience > 0 {
		lgbParams.EarlyStoppingPatience = config.EarlyStoppingPatience
	}
	if lgbParams.ValidationData.NumSamples == 0 && len(lgbParams.ValidationX) == 0 && sharedValData.NumSamples > 0 {
		lgbParams.ValidationData = sharedValData
	}

	maxLeaf := resolveMaxLeafValue(config.MaxLeafValue)
	cbParams.MaxLeafValue = clampSubModelMaxLeaf(cbParams.MaxLeafValue, maxLeaf)
	lgbParams.MaxLeafValue = clampSubModelMaxLeaf(lgbParams.MaxLeafValue, maxLeaf)
	etParams.MaxLeafValue = clampSubModelMaxLeaf(etParams.MaxLeafValue, maxLeaf)

	return cbParams, lgbParams, etParams, maxLeaf
}

func scaleAndAppendTrees(dst, src []Tree, factor, maxLeaf float64) []Tree {
	for i := range src {
		ScaleTreeLeavesInPlace(&src[i], factor)
		for j := range src[i].Nodes {
			if src[i].Nodes[j].SplitFeature == -1 {
				src[i].Nodes[j].LeafValue = clampLeafValue(src[i].Nodes[j].LeafValue, maxLeaf)
			}
		}
		dst = append(dst, src[i])
	}
	return dst
}

// TrainEnsembleColumnar trains a multi-algorithm tree ensemble (CatBoost-style symmetric GBDT,
// LightGBM-style leaf-wise GBDT, and ExtraTrees) directly on a ColumnarDataset.
//
// If data.Binned.Bins is already populated the pre-binned uint8 matrix is reused as-is (it is only
// read, so callers may share one ColumnarDataset across concurrent trainings without re-sorting).
// Otherwise the dataset is quantized into 256 equal-frequency bins. Nil data.Weights default to 1.0.
// The caller's dataset is never mutated.
func TrainEnsembleColumnar(data ColumnarDataset, config EnsembleConfig) *Model {
	validateEnsembleConfig(config)
	data = prepareColumnarDataset(data, true)
	if data.NumSamples > 0 {
		if err := validateEnsembleConfigForFeaturesErr(config, data.NumFeatures); err != nil {
			panic(err.Error())
		}
	}

	sharedValData := resolveValidationColumnar(data, config.ValidationData, config.ValidationX, config.ValidationY, config.ValidationW)
	cbParams, lgbParams, etParams, maxLeaf := resolveEnsembleSubConfigs(config, sharedValData)

	cbW, lgbW, etW := normalizeEnsembleWeights(
		config.CatBoostWeight, config.LightGBMWeight, config.ExtraTreesWeight,
		cbParams.Iterations, lgbParams.Estimators, etParams.Estimators,
	)

	cbTrees, cbBase := TrainSymmetricGBDTColumnar(data, cbParams)
	lgbTrees, lgbBase := TrainLeafwiseGBDTColumnar(data, lgbParams)
	etTrees := TrainExtraTreesColumnar(data, etParams)

	combinedBase := clampLeafValue(cbW*cbBase+lgbW*lgbBase, maxLeaf)

	combinedTrees := make([]Tree, 0, len(cbTrees)+len(lgbTrees)+len(etTrees))
	combinedTrees = scaleAndAppendTrees(combinedTrees, cbTrees, cbW*cbParams.LearningRate, maxLeaf)
	combinedTrees = scaleAndAppendTrees(combinedTrees, lgbTrees, lgbW*lgbParams.LearningRate, maxLeaf)
	etScale := 0.0
	if len(etTrees) > 0 {
		etScale = etW / float64(len(etTrees))
	}
	combinedTrees = scaleAndAppendTrees(combinedTrees, etTrees, etScale, maxLeaf)

	model := &Model{
		TrainedAt:    time.Now().UTC(),
		BaseValue:    combinedBase,
		Trees:        combinedTrees,
		LearningRate: 1.0,
		LossFunction: config.LossFunction,
		Quantile:     config.Quantile,
	}
	model.computeMetricsColumnar(data)
	return model
}

// TrainEnsemble trains a multi-algorithm tree ensemble combining CatBoost, LightGBM, and ExtraTrees models.
func TrainEnsemble(X []FeatureVector, Y []float64, config EnsembleConfig) *Model {
	return TrainEnsembleWithWeights(X, Y, ComputeSampleWeights(Y), config)
}

// TrainQuantileEnsembleWithWeights trains a multi-algorithm quantile regression ensemble
// for target quantile using explicit sample weights W.
func TrainQuantileEnsembleWithWeights(X []FeatureVector, Y []float64, W []float64, quantile float64, config EnsembleConfig) *Model {
	validateQuantileParams(LossPinball, quantile)
	if len(X) != len(Y) {
		panic(fmt.Sprintf("treeboost: length mismatch: len(X)=%d != len(Y)=%d", len(X), len(Y)))
	}
	if len(W) > 0 && len(W) != len(Y) {
		panic(fmt.Sprintf("treeboost: length mismatch: len(W)=%d != len(Y)=%d", len(W), len(Y)))
	}
	return TrainQuantileEnsembleColumnar(ToColumnar(X, Y, W), quantile, config)
}

// TrainQuantileEnsembleColumnar trains a multi-algorithm quantile regression ensemble for target
// quantile directly on a ColumnarDataset. Pre-binned data is reused without re-sorting; see
// TrainEnsembleColumnar for the dataset contract.
func TrainQuantileEnsembleColumnar(data ColumnarDataset, quantile float64, config EnsembleConfig) *Model {
	validateQuantileParams(LossPinball, quantile)

	config.LossFunction = LossPinball
	config.Quantile = quantile
	config.CatBoost.LossFunction = LossPinball
	config.CatBoost.Quantile = quantile
	config.LightGBM.LossFunction = LossPinball
	config.LightGBM.Quantile = quantile
	config.ExtraTrees.LossFunction = LossPinball
	config.ExtraTrees.Quantile = quantile

	return TrainEnsembleColumnar(data, config)
}

// TrainQuantileEnsemble trains a multi-algorithm quantile regression ensemble
// for target quantile defaulting to uniform sample weights (w_i = 1.0).
func TrainQuantileEnsemble(X []FeatureVector, Y []float64, quantile float64, config EnsembleConfig) *Model {
	return TrainQuantileEnsembleWithWeights(X, Y, nil, quantile, config)
}
