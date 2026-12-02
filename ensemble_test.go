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
	"math/rand"
	"reflect"
	"runtime"
	"strings"
	"testing"
	"unsafe"
)

func TestLightGBM_L2LeafReg_DivergencePrevention(t *testing.T) {
	t.Parallel()
	// Construct a synthetic dataset (N = 500) with extreme outlier weights on negative plunges
	const nSamples = 500
	const nFeatures = 5

	rng := rand.New(rand.NewSource(42))
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)
	W := make([]float64, nSamples)

	for i := 0; i < nSamples; i++ {
		vals := make([]float64, nFeatures)
		for f := 0; f < nFeatures; f++ {
			vals[f] = rng.Float64()*10.0 - 5.0
		}
		X[i] = FeatureVector{Values: vals}

		// Periodic plunges with negative targets
		if i%15 == 0 {
			Y[i] = -50.0 - rng.Float64()*50.0 // extreme negative plunge
			W[i] = 10.0                       // 10x penalty weight
		} else {
			Y[i] = 20.0 + vals[0]*2.0 - vals[1]*1.5 + rng.NormFloat64()
			W[i] = 1.0
		}
	}

	// 1. Train with L2LeafReg = 1.0 (regularized)
	regParams := LightGBMParams{
		MaxDepth:        5,
		MaxLeaves:       31,
		MinChildSamples: 20,
		Estimators:      300,
		LearningRate:    0.05,
		L2LeafReg:       1.0,
	}
	regTrees, regBase := TrainLeafwiseGBDT(X, Y, W, regParams)

	// Assert that with L2LeafReg > 0, all leaf values remain strictly bounded
	for tIdx, tree := range regTrees {
		for _, node := range tree.Nodes {
			if node.SplitFeature == -1 {
				if math.IsNaN(node.LeafValue) || math.IsInf(node.LeafValue, 0) {
					t.Fatalf("tree %d node %d has non-finite leaf value: %f", tIdx, node.NodeID, node.LeafValue)
				}
				if math.Abs(node.LeafValue) > 1000.0 {
					t.Errorf("tree %d node %d leaf value exploded: %f", tIdx, node.NodeID, node.LeafValue)
				}
			}
		}
	}

	// Assert that predictions remain strictly bounded (|pred| < 1000.0)
	for i, fv := range X {
		pred := regBase
		for _, tree := range regTrees {
			pred += regParams.LearningRate * EvaluateTree(tree.Nodes, fv)
		}
		if math.IsNaN(pred) || math.IsInf(pred, 0) {
			t.Fatalf("regularized prediction %d is non-finite: %f", i, pred)
		}
		if math.Abs(pred) > 1000.0 {
			t.Errorf("regularized prediction %d exploded: %f", i, pred)
		}
	}

	// Also test with full ensemble config (DefaultEnsembleConfig)
	ensembleCfg := DefaultEnsembleConfig()
	ensembleCfg.CatBoost.Iterations = 50
	ensembleCfg.LightGBM.Estimators = 50
	ensembleCfg.ExtraTrees.Estimators = 50
	ensembleModel := TrainEnsembleWithWeights(X, Y, W, ensembleCfg)
	for i, fv := range X {
		pred := ensembleModel.Predict(fv.Values)
		if math.IsNaN(pred) || math.IsInf(pred, 0) {
			t.Fatalf("ensemble prediction %d is non-finite: %f", i, pred)
		}
		if math.Abs(pred) > 1000.0 {
			t.Errorf("ensemble prediction %d exploded: %f", i, pred)
		}
	}
}

func TestLightGBM_BackwardCompatibility_L2LeafRegZero(t *testing.T) {
	t.Parallel()
	// Verify that setting L2LeafReg: 0.0 runs without error and without div-by-zero
	X := []FeatureVector{
		{Values: []float64{1.0, 2.0}},
		{Values: []float64{2.0, 3.0}},
		{Values: []float64{3.0, 4.0}},
		{Values: []float64{4.0, 5.0}},
	}
	Y := []float64{10.0, 20.0, 30.0, 40.0}
	W := []float64{1.0, 1.0, 1.0, 1.0}

	params := LightGBMParams{
		MaxDepth:        2,
		MaxLeaves:       4,
		MinChildSamples: 1,
		Estimators:      5,
		LearningRate:    0.1,
		L2LeafReg:       0.0,
	}

	trees, base := TrainLeafwiseGBDT(X, Y, W, params)
	if len(trees) != 5 {
		t.Fatalf("expected 5 trees, got %d", len(trees))
	}
	if base <= 0 {
		t.Errorf("expected positive base value, got %f", base)
	}
}

func TestLightGBM_DiscreteFeatures_NoDivergence(t *testing.T) {
	t.Parallel()
	const nTrain = 200
	const nHoldout = 50
	const nTotal = nTrain + nHoldout

	rng := rand.New(rand.NewSource(12345))

	XAll := make([]FeatureVector, nTotal)
	YAll := make([]float64, nTotal)
	WAll := make([]float64, nTotal)

	for i := 0; i < nTotal; i++ {
		feat0 := float64(rng.Intn(2))                       // Binary flag [0.0, 1.0]
		feat1 := float64(rng.Intn(7))                       // Day of week [0.0 ... 6.0]
		feat2 := math.Cos(float64(i) * 2.0 * math.Pi / 7.0) // Bounded cosine [-1.0 ... 1.0]

		XAll[i] = FeatureVector{Values: []float64{feat0, feat1, feat2}}
		// Target: continuous value correlated with day of week
		YAll[i] = 15.0 + 3.0*feat1 - 4.0*feat0 + 2.0*feat2 + rng.NormFloat64()*0.2
		WAll[i] = 1.0
	}

	XTrain := XAll[:nTrain]
	YTrain := YAll[:nTrain]
	WTrain := WAll[:nTrain]

	XHoldout := XAll[nTrain:]

	params := LightGBMParams{
		MaxDepth:        6,
		MaxLeaves:       31,
		MinChildSamples: 5,
		Estimators:      200,
		LearningRate:    0.05,
		L2LeafReg:       0.0,
	}

	trees, baseVal := TrainLeafwiseGBDT(XTrain, YTrain, WTrain, params)
	if len(trees) != params.Estimators {
		t.Fatalf("expected %d trees, got %d", params.Estimators, len(trees))
	}

	// 1. Every tree in the ensemble is valid: no node has SplitFeature != -1 with LeftChild == -1 || RightChild == -1.
	// 2. All leaf values remain strictly bounded (|LeafValue| < 1000.0).
	for tIdx, tree := range trees {
		for _, node := range tree.Nodes {
			if node.SplitFeature != -1 {
				if node.LeftChild == -1 || node.RightChild == -1 {
					t.Fatalf("tree %d node %d has SplitFeature=%d but corrupted children (leftChild=%d, rightChild=%d)",
						tIdx, node.NodeID, node.SplitFeature, node.LeftChild, node.RightChild)
				}
			} else {
				if math.IsNaN(node.LeafValue) || math.IsInf(node.LeafValue, 0) {
					t.Fatalf("tree %d node %d has non-finite leaf value: %f", tIdx, node.NodeID, node.LeafValue)
				}
				if math.Abs(node.LeafValue) >= 1000.0 {
					t.Errorf("tree %d node %d leaf value exploded: %f", tIdx, node.NodeID, node.LeafValue)
				}
			}
		}
	}

	// 3. Predictions on training and holdout samples do not contain NaN, Inf, or exploding values.
	checkPredictions := func(name string, samples []FeatureVector) {
		for i, fv := range samples {
			pred := baseVal
			for _, tree := range trees {
				pred += params.LearningRate * EvaluateTree(tree.Nodes, fv)
			}
			if math.IsNaN(pred) || math.IsInf(pred, 0) {
				t.Fatalf("%s prediction %d is non-finite: %f", name, i, pred)
			}
			if math.Abs(pred) > 1000.0 {
				t.Errorf("%s prediction %d exploded: %f", name, i, pred)
			}
		}
	}

	checkPredictions("training", XTrain)
	checkPredictions("holdout", XHoldout)
}

func TestExtraTrees_DenominatorRegularization_NearDegenerateWeights(t *testing.T) {
	t.Parallel()
	// Verify that ExtraTrees with weights on the order of 1e-9 do not explode to 10^9
	nSamples := 50
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)
	W := make([]float64, nSamples)

	for i := 0; i < nSamples; i++ {
		X[i] = FeatureVector{Values: []float64{float64(i)}}
		Y[i] = 100.0 + float64(i%5)*10.0
		// Weights near 1e-9
		W[i] = 1e-9 + float64(i)*1e-10
	}

	params := ExtraTreesParams{
		Estimators:     20,
		MinSamplesLeaf: 2,
		MaxFeatures:    1.0,
		MaxLeafValue:   DefaultMaxLeafValue,
	}

	trees := TrainExtraTrees(X, Y, W, params)
	if len(trees) != 20 {
		t.Fatalf("expected 20 trees, got %d", len(trees))
	}

	for tIdx, tree := range trees {
		for _, node := range tree.Nodes {
			if node.SplitFeature == -1 {
				if math.IsNaN(node.LeafValue) || math.IsInf(node.LeafValue, 0) {
					t.Fatalf("tree %d node %d has non-finite leaf value: %f", tIdx, node.NodeID, node.LeafValue)
				}
				if math.Abs(node.LeafValue) > DefaultMaxLeafValue {
					t.Errorf("tree %d node %d leaf value exploded beyond MaxLeafValue: %f", tIdx, node.NodeID, node.LeafValue)
				}
			}
		}
	}
}

func TestLeafwiseGBDT_DegenerateSplit_BoundedLeafValues(t *testing.T) {
	// Construct degenerate dataset where most samples have zero/near-zero weight
	nSamples := 60
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)
	W := make([]float64, nSamples)

	for i := 0; i < nSamples; i++ {
		X[i] = FeatureVector{Values: []float64{float64(i % 3)}}
		if i < 3 {
			Y[i] = 50.0
			W[i] = 1.0
		} else {
			Y[i] = 0.0
			W[i] = 1e-9 // Near-degenerate child weights
		}
	}

	lgbParams := LightGBMParams{
		MaxDepth:        4,
		MaxLeaves:       8,
		MinChildSamples: 1,
		Estimators:      25,
		LearningRate:    0.1,
		L2LeafReg:       0.0,
		MaxLeafValue:    1e4,
	}

	lgbTrees, lgbBase := TrainLeafwiseGBDT(X, Y, W, lgbParams)
	if math.IsNaN(lgbBase) || math.IsInf(lgbBase, 0) {
		t.Fatalf("lgbBase is non-finite: %f", lgbBase)
	}

	for tIdx, tree := range lgbTrees {
		for _, node := range tree.Nodes {
			if node.SplitFeature == -1 {
				if math.IsNaN(node.LeafValue) || math.IsInf(node.LeafValue, 0) {
					t.Fatalf("tree %d node %d has non-finite leaf value: %f", tIdx, node.NodeID, node.LeafValue)
				}
				if math.Abs(node.LeafValue) > 1e4 {
					t.Errorf("tree %d node %d leaf value exceeded bound: %f", tIdx, node.NodeID, node.LeafValue)
				}
			}
		}
	}

	cbParams := CatBoostParams{
		Depth:        3,
		Iterations:   25,
		LearningRate: 0.1,
		L2LeafReg:    0.0,
		MaxLeafValue: 1e4,
	}
	cbTrees, cbBase := TrainSymmetricGBDT(X, Y, W, cbParams)
	if math.IsNaN(cbBase) || math.IsInf(cbBase, 0) {
		t.Fatalf("cbBase is non-finite: %f", cbBase)
	}

	for tIdx, tree := range cbTrees {
		for _, node := range tree.Nodes {
			if node.SplitFeature == -1 {
				if math.IsNaN(node.LeafValue) || math.IsInf(node.LeafValue, 0) {
					t.Fatalf("catboost tree %d node %d has non-finite leaf value: %f", tIdx, node.NodeID, node.LeafValue)
				}
				if math.Abs(node.LeafValue) > 1e4 {
					t.Errorf("catboost tree %d node %d leaf value exceeded bound: %f", tIdx, node.NodeID, node.LeafValue)
				}
			}
		}
	}
}

func TestEnsemble_ConfigurableMaxLeafValue(t *testing.T) {
	nSamples := 40
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)
	W := make([]float64, nSamples)

	for i := 0; i < nSamples; i++ {
		X[i] = FeatureVector{Values: []float64{float64(i)}}
		Y[i] = float64(i * 10)
		W[i] = 1.0
	}

	cfg := DefaultEnsembleConfig()
	cfg.MaxLeafValue = 15.0
	cfg.CatBoost.Iterations = 10
	cfg.LightGBM.Estimators = 10
	cfg.ExtraTrees.Estimators = 10

	model := TrainEnsembleWithWeights(X, Y, W, cfg)
	if model == nil {
		t.Fatalf("TrainEnsembleWithWeights returned nil")
	}

	for tIdx, tree := range model.Trees {
		for _, node := range tree.Nodes {
			if node.SplitFeature == -1 {
				if math.Abs(node.LeafValue) > 15.0 {
					t.Errorf("tree %d node %d leaf value %f exceeded configured MaxLeafValue 15.0",
						tIdx, node.NodeID, node.LeafValue)
				}
			}
		}
	}
}

func TestExtraTrees_DenominatorRegularization_Continuity(t *testing.T) {
	t.Parallel()
	// Verify that weights around 1.0 (e.g. 0.999 vs 1.001) behave continuously without step jumps
	nSamples := 40
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)
	wA := make([]float64, nSamples)
	wB := make([]float64, nSamples)

	for i := 0; i < nSamples; i++ {
		X[i] = FeatureVector{Values: []float64{float64(i)}}
		Y[i] = 100.0
		wA[i] = 0.999
		wB[i] = 1.001
	}

	params := ExtraTreesParams{
		Estimators:     10,
		MinSamplesLeaf: 1,
		MaxFeatures:    1.0,
		MaxLeafValue:   DefaultMaxLeafValue,
	}

	treesA := TrainExtraTrees(X, Y, wA, params)
	treesB := TrainExtraTrees(X, Y, wB, params)

	leafA := treesA[0].Nodes[len(treesA[0].Nodes)-1].LeafValue
	leafB := treesB[0].Nodes[len(treesB[0].Nodes)-1].LeafValue

	// Relative difference between 0.999 and 1.001 should be well under 5%, never a 50% step jump
	relDiff := math.Abs(leafA-leafB) / math.Max(1.0, math.Abs(leafA))
	if relDiff > 0.05 {
		t.Errorf("discontinuous leaf values across weight boundary 1.0: leafA=%f, leafB=%f, relDiff=%f",
			leafA, leafB, relDiff)
	}
}

func TestEnsemble_SubUnitFractionalWeights(t *testing.T) {
	nSamples := 50
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)
	W := make([]float64, nSamples)

	for i := 0; i < nSamples; i++ {
		X[i] = FeatureVector{Values: []float64{float64(i)}}
		Y[i] = 50.0 + float64(i)
		W[i] = 0.005 // total sum of weights is 0.25 (<< 1.0)
	}

	cfg := DefaultEnsembleConfig()
	cfg.CatBoost.Iterations = 10
	cfg.LightGBM.Estimators = 10
	cfg.ExtraTrees.Estimators = 10

	model := TrainEnsembleWithWeights(X, Y, W, cfg)
	if model == nil {
		t.Fatalf("TrainEnsembleWithWeights returned nil")
	}

	for _, tree := range model.Trees {
		for _, node := range tree.Nodes {
			if node.SplitFeature == -1 {
				if math.IsNaN(node.LeafValue) || math.IsInf(node.LeafValue, 0) {
					t.Fatalf("non-finite leaf value under fractional weights: %f", node.LeafValue)
				}
				if math.Abs(node.LeafValue) > DefaultMaxLeafValue {
					t.Fatalf("leaf value exploded under fractional weights: %f", node.LeafValue)
				}
			}
		}
	}

	pred := model.Predict([]float64{25.0})
	if math.IsNaN(pred) || math.IsInf(pred, 0) {
		t.Fatalf("non-finite prediction under fractional weights: %f", pred)
	}
}

func TestEnsemble_NegativeAndDegenerateHyperparameters(t *testing.T) {
	nSamples := 20
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)
	W := make([]float64, nSamples)

	for i := 0; i < nSamples; i++ {
		X[i] = FeatureVector{Values: []float64{float64(i)}}
		Y[i] = float64(i * 5)
		W[i] = 1.0
	}

	// 1. CatBoost with negative iterations, negative depth, and negative/NaN L2LeafReg
	cbParamsNeg := CatBoostParams{
		Depth:        -2,
		Iterations:   -5,
		LearningRate: 0.1,
		L2LeafReg:    -10.0,
	}
	treesCB, baseCB := TrainSymmetricGBDT(X, Y, W, cbParamsNeg)
	if len(treesCB) != 0 {
		t.Errorf("expected 0 trees for negative iterations, got %d", len(treesCB))
	}
	if math.IsNaN(baseCB) || math.IsInf(baseCB, 0) {
		t.Errorf("expected finite baseValue, got %f", baseCB)
	}

	cbParamsValidIter := CatBoostParams{
		Depth:        -1,
		Iterations:   5,
		LearningRate: 0.1,
		L2LeafReg:    math.NaN(),
	}
	treesCB2, _ := TrainSymmetricGBDT(X, Y, W, cbParamsValidIter)
	if len(treesCB2) != 5 {
		t.Errorf("expected 5 trees for clamped depth, got %d", len(treesCB2))
	}

	// 2. LightGBM with negative estimators, negative maxDepth, negative minChildSamples, negative/NaN L2LeafReg
	lgbParamsNeg := LightGBMParams{
		MaxDepth:        -2,
		MaxLeaves:       -4,
		MinChildSamples: -3,
		Estimators:      -5,
		LearningRate:    0.1,
		L2LeafReg:       -10.0,
	}
	treesLGB, baseLGB := TrainLeafwiseGBDT(X, Y, W, lgbParamsNeg)
	if len(treesLGB) != 0 {
		t.Errorf("expected 0 trees for negative estimators, got %d", len(treesLGB))
	}
	if math.IsNaN(baseLGB) || math.IsInf(baseLGB, 0) {
		t.Errorf("expected finite baseValue, got %f", baseLGB)
	}

	lgbParamsValidEst := LightGBMParams{
		MaxDepth:        -1,
		MaxLeaves:       -1,
		MinChildSamples: -1,
		Estimators:      5,
		LearningRate:    0.1,
		L2LeafReg:       math.NaN(),
	}
	treesLGB2, _ := TrainLeafwiseGBDT(X, Y, W, lgbParamsValidEst)
	if len(treesLGB2) != 5 {
		t.Errorf("expected 5 trees for clamped params, got %d", len(treesLGB2))
	}

	// 3. ExtraTrees with negative estimators, negative minChildSamples, negative/NaN maxFeatures
	etParamsNeg := ExtraTreesParams{
		Estimators:     -5,
		MinSamplesLeaf: -3,
		MaxFeatures:    -0.5,
	}
	treesET := TrainExtraTrees(X, Y, W, etParamsNeg)
	if len(treesET) != 0 {
		t.Errorf("expected 0 trees for negative estimators, got %d", len(treesET))
	}

	etParamsValidEst := ExtraTreesParams{
		Estimators:     5,
		MinSamplesLeaf: -1,
		MaxFeatures:    math.NaN(),
	}
	treesET2 := TrainExtraTrees(X, Y, W, etParamsValidEst)
	if len(treesET2) != 5 {
		t.Errorf("expected 5 trees for clamped params, got %d", len(treesET2))
	}

	// 4. Combined ensemble with negative/degenerate settings
	cfg := EnsembleConfig{
		MaxLeafValue:     1e4,
		CatBoostWeight:   1.0,
		LightGBMWeight:   1.0,
		ExtraTreesWeight: 1.0,
		CatBoost:         cbParamsValidIter,
		LightGBM:         lgbParamsValidEst,
		ExtraTrees:       etParamsValidEst,
	}
	model := TrainEnsembleWithWeights(X, Y, W, cfg)
	if model == nil {
		t.Fatalf("expected non-nil model for ensemble with degenerate settings")
	}
	pred := model.Predict([]float64{10.0})
	if math.IsNaN(pred) || math.IsInf(pred, 0) {
		t.Errorf("expected finite prediction, got %f", pred)
	}
}

// FuzzTrainEnsembleWithWeights tests ensemble training against arbitrary targets and sample weights.
func FuzzTrainEnsembleWithWeights(f *testing.F) {
	f.Add(float64(10.0), float64(50.0), float64(1.0), float64(10.0), float64(500.0))
	f.Add(float64(-100.0), float64(100.0), float64(1e-9), float64(1e-6), float64(10.0))
	f.Add(float64(0.0), float64(0.0), float64(0.0), float64(0.0), float64(1e4))

	f.Fuzz(func(t *testing.T, y0, y1, w0, w1, maxLeaf float64) {
		if math.IsNaN(y0) || math.IsNaN(y1) || math.IsNaN(w0) || math.IsNaN(w1) || math.IsNaN(maxLeaf) {
			return
		}
		if math.IsInf(y0, 0) || math.IsInf(y1, 0) || math.IsInf(w0, 0) || math.IsInf(w1, 0) || math.IsInf(maxLeaf, 0) {
			return
		}

		X := []FeatureVector{
			{Values: []float64{1.0, 2.0}},
			{Values: []float64{3.0, 4.0}},
			{Values: []float64{5.0, 6.0}},
			{Values: []float64{7.0, 8.0}},
		}
		Y := []float64{y0, y1, (y0 + y1) / 2.0, y1 * 2.0}
		W := []float64{math.Abs(w0), math.Abs(w1), 1.0, 2.0}

		cfg := DefaultEnsembleConfig()
		cfg.MaxLeafValue = math.Abs(maxLeaf)
		cfg.CatBoost.Iterations = 2
		cfg.LightGBM.Estimators = 2
		cfg.ExtraTrees.Estimators = 2

		model := TrainEnsembleWithWeights(X, Y, W, cfg)
		if model != nil {
			resolvedBound := cfg.MaxLeafValue
			if resolvedBound <= 0.0 {
				resolvedBound = DefaultMaxLeafValue
			}
			for _, tree := range model.Trees {
				for _, node := range tree.Nodes {
					if node.SplitFeature == -1 {
						if math.IsNaN(node.LeafValue) || math.IsInf(node.LeafValue, 0) {
							t.Fatalf("non-finite leaf value in trained ensemble: %f", node.LeafValue)
						}
						if math.Abs(node.LeafValue) > resolvedBound {
							t.Fatalf("leaf value %f exceeded bound %f", node.LeafValue, resolvedBound)
						}
					}
				}
			}
			pred := model.Predict([]float64{2.0, 3.0})
			if math.IsNaN(pred) || math.IsInf(pred, 0) {
				t.Fatalf("non-finite prediction: %f", pred)
			}
		}
	})
}

func TestEnsemble_ColsampleFeatureSelection(t *testing.T) {
	t.Parallel()
	// 1. Parameter validation: non-finite or out-of-bounds colsample must panic immediately
	invalidColsamples := []float64{-0.1, -1.0, 1.5, math.NaN(), math.Inf(1), math.Inf(-1)}
	for _, val := range invalidColsamples {
		assertPanics(t, fmt.Sprintf("CatBoost ColsampleByTree=%f", val), func() {
			cfg := DefaultEnsembleConfig()
			cfg.CatBoost.ColsampleByTree = val
			TrainEnsembleWithWeights([]FeatureVector{{Values: []float64{1.0, 2.0}}}, []float64{1.0}, nil, cfg)
		})
		assertPanics(t, fmt.Sprintf("LightGBM ColsampleByNode=%f", val), func() {
			cfg := DefaultEnsembleConfig()
			cfg.LightGBM.ColsampleByNode = val
			TrainEnsembleWithWeights([]FeatureVector{{Values: []float64{1.0, 2.0}}}, []float64{1.0}, nil, cfg)
		})
	}

	// 2. Boundary and valid ratios: 0.0 defaults to 1.0; 0.5 selects subset
	rng := rand.New(rand.NewSource(42))
	const nSamples = 100
	const nFeatures = 12
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)
	for i := 0; i < nSamples; i++ {
		vals := make([]float64, nFeatures)
		for f := 0; f < nFeatures; f++ {
			vals[f] = rng.Float64()*10.0 - 5.0
		}
		X[i] = FeatureVector{Values: vals}
		Y[i] = vals[0]*2.0 + vals[1]*3.0 + rng.NormFloat64()*0.1
	}

	cfg := DefaultEnsembleConfig()
	cfg.ColsampleByTree = 0.5
	cfg.ColsampleByNode = 0.7
	cfg.CatBoost.Iterations = 10
	cfg.LightGBM.Estimators = 10
	cfg.ExtraTrees.Estimators = 0

	model := TrainEnsemble(X, Y, cfg)
	if model == nil {
		t.Fatalf("expected non-nil model with colsample")
	}
	pred := model.Predict(X[0].Values)
	if math.IsNaN(pred) || math.IsInf(pred, 0) {
		t.Fatalf("invalid prediction: %f", pred)
	}
}

func TestEnsemble_EarlyStopping(t *testing.T) {
	t.Parallel()
	// Negative patience must panic
	assertPanics(t, "EarlyStoppingPatience=-5", func() {
		cfg := DefaultEnsembleConfig()
		cfg.EarlyStoppingPatience = -5
		TrainEnsembleWithWeights([]FeatureVector{{Values: []float64{1.0, 2.0}}}, []float64{1.0}, nil, cfg)
	})

	// Generate synthetic training & validation set where training overfits after iteration 10
	rng := rand.New(rand.NewSource(99))
	const nTrain = 200
	const nVal = 80
	const nFeatures = 8

	makeData := func(n int) ([]FeatureVector, []float64) {
		X := make([]FeatureVector, n)
		Y := make([]float64, n)
		for i := 0; i < n; i++ {
			vals := make([]float64, nFeatures)
			for f := 0; f < nFeatures; f++ {
				vals[f] = rng.Float64()*4.0 - 2.0
			}
			X[i] = FeatureVector{Values: vals}
			Y[i] = vals[0]*3.0 - vals[1]*2.0 + rng.NormFloat64()*0.5
		}
		return X, Y
	}

	trainX, trainY := makeData(nTrain)
	valX, valY := makeData(nVal)

	// Train Symmetric GBDT with high iteration budget (150) and EarlyStoppingPatience = 5
	cbParams := CatBoostParams{
		Depth:                 4,
		Iterations:            150,
		LearningRate:          0.1,
		L2LeafReg:             1.0,
		EarlyStoppingPatience: 5,
		ValidationX:           valX,
		ValidationY:           valY,
	}
	cbTrees, _ := TrainSymmetricGBDT(trainX, trainY, nil, cbParams)
	if len(cbTrees) >= 150 {
		t.Errorf("expected early stopping to truncate CatBoost trees before 150 iterations, got %d", len(cbTrees))
	}
	if len(cbTrees) == 0 {
		t.Errorf("expected non-zero trees from early stopping, got 0")
	}

	// Train Leaf-wise GBDT with high iteration budget (150) and EarlyStoppingPatience = 5
	lgbParams := LightGBMParams{
		MaxDepth:              4,
		MaxLeaves:             15,
		MinChildSamples:       5,
		Estimators:            150,
		LearningRate:          0.1,
		L2LeafReg:             1.0,
		EarlyStoppingPatience: 5,
		ValidationX:           valX,
		ValidationY:           valY,
	}
	lgbTrees, _ := TrainLeafwiseGBDT(trainX, trainY, nil, lgbParams)
	if len(lgbTrees) >= 150 {
		t.Errorf("expected early stopping to truncate LightGBM trees before 150 iterations, got %d", len(lgbTrees))
	}
	if len(lgbTrees) == 0 {
		t.Errorf("expected non-zero trees from early stopping, got 0")
	}
}

func TestEnsemble_IntraTreeParallelism(t *testing.T) {
	t.Parallel()
	// Construct dataset with N >= minSamplesForIntraTreeParallel (4096) and >= 8 features
	// to genuinely engage the intra-tree parallel worker fan-out.
	rng := rand.New(rand.NewSource(123))
	const nSamples = 4200
	const nFeatures = 18

	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)
	for i := 0; i < nSamples; i++ {
		vals := make([]float64, nFeatures)
		for f := 0; f < nFeatures; f++ {
			vals[f] = float64((i*f)%97)*0.1 + rng.Float64()
		}
		X[i] = FeatureVector{Values: vals}
		Y[i] = vals[0] + vals[10]*0.5
	}

	cbParams := CatBoostParams{
		Depth:        3,
		Iterations:   3,
		LearningRate: 0.1,
		L2LeafReg:    1.0,
	}
	trees, _ := TrainSymmetricGBDT(X, Y, nil, cbParams)
	if len(trees) != 3 {
		t.Fatalf("expected 3 trees, got %d", len(trees))
	}

	lgbParams := LightGBMParams{
		MaxDepth:        3,
		MaxLeaves:       10,
		MinChildSamples: 20,
		Estimators:      3,
		LearningRate:    0.1,
		L2LeafReg:       1.0,
	}
	lgbTrees, _ := TrainLeafwiseGBDT(X, Y, nil, lgbParams)
	if len(lgbTrees) != 3 {
		t.Fatalf("expected 3 leafwise trees, got %d", len(lgbTrees))
	}
}

// FuzzEnsembleEarlyStopping fuzzes early stopping patience and arbitrary validation targets.
func FuzzEnsembleEarlyStopping(f *testing.F) {
	f.Add(1, float64(10.0), float64(20.0))
	f.Add(5, float64(-50.0), float64(50.0))
	f.Add(0, float64(0.0), float64(0.0))
	f.Add(10, float64(1e5), float64(-1e5))

	f.Fuzz(func(t *testing.T, patience int, valY0, valY1 float64) {
		if patience < 0 || patience > 50 {
			return
		}
		if math.IsNaN(valY0) || math.IsNaN(valY1) || math.IsInf(valY0, 0) || math.IsInf(valY1, 0) {
			return
		}

		X := []FeatureVector{
			{Values: []float64{1.0, 2.0}},
			{Values: []float64{3.0, 4.0}},
			{Values: []float64{5.0, 6.0}},
			{Values: []float64{7.0, 8.0}},
		}
		Y := []float64{10.0, 20.0, 30.0, 40.0}

		valX := []FeatureVector{
			{Values: []float64{2.0, 3.0}},
			{Values: []float64{6.0, 7.0}},
		}
		valY := []float64{valY0, valY1}

		cfg := DefaultEnsembleConfig()
		cfg.EarlyStoppingPatience = patience
		cfg.ValidationX = valX
		cfg.ValidationY = valY
		cfg.CatBoost.Iterations = 5
		cfg.LightGBM.Estimators = 5
		cfg.ExtraTrees.Estimators = 0

		model := TrainEnsembleWithWeights(X, Y, nil, cfg)
		if model != nil {
			pred := model.Predict([]float64{4.0, 5.0})
			if math.IsNaN(pred) || math.IsInf(pred, 0) {
				t.Fatalf("non-finite prediction: %f", pred)
			}
		}
	})
}

// FuzzColsampleFeatureSelection fuzzes subsampling ratios with adversarial values.
func FuzzColsampleFeatureSelection(f *testing.F) {
	f.Add(float64(0.5), float64(0.8))
	f.Add(float64(1.0), float64(1.0))
	f.Add(float64(0.0), float64(0.0))
	f.Add(float64(0.1), float64(0.1))

	f.Fuzz(func(t *testing.T, colTree, colNode float64) {
		if math.IsNaN(colTree) || math.IsNaN(colNode) || math.IsInf(colTree, 0) || math.IsInf(colNode, 0) {
			return
		}
		if colTree < 0.0 || colTree > 1.0 || colNode < 0.0 || colNode > 1.0 {
			return
		}

		X := []FeatureVector{
			{Values: []float64{1.0, 2.0, 3.0, 4.0}},
			{Values: []float64{2.0, 3.0, 4.0, 5.0}},
			{Values: []float64{3.0, 4.0, 5.0, 6.0}},
			{Values: []float64{4.0, 5.0, 6.0, 7.0}},
		}
		Y := []float64{1.0, 2.0, 3.0, 4.0}

		cfg := DefaultEnsembleConfig()
		cfg.ColsampleByTree = colTree
		cfg.ColsampleByNode = colNode
		cfg.CatBoost.Iterations = 2
		cfg.LightGBM.Estimators = 2
		cfg.ExtraTrees.Estimators = 0

		model := TrainEnsembleWithWeights(X, Y, nil, cfg)
		if model != nil {
			pred := model.Predict([]float64{2.5, 3.5, 4.5, 5.5})
			if math.IsNaN(pred) || math.IsInf(pred, 0) {
				t.Fatalf("non-finite prediction: %f", pred)
			}
		}
	})
}

func TestLeafwiseSplitCandidateResult_CacheLayout(t *testing.T) {
	if sz := unsafe.Sizeof(leafwiseSplitCandidateResult{}); sz > 32 {
		t.Fatalf("leafwiseSplitCandidateResult size = %d bytes, want <= 32 bytes (half cache line)", sz)
	}
}

func TestLeafwiseGBDT_TerminalLeafMatchesRoutedSamples(t *testing.T) {
	t.Parallel()
	routeToLeaf := func(nodes []Node, data ColumnarDataset, sampleIdx int) int {
		curr := 0
		for steps := 0; steps < len(nodes); steps++ {
			node := nodes[curr]
			if node.SplitFeature == -1 {
				return curr
			}
			fVal := data.Features[node.SplitFeature*data.NumSamples+sampleIdx]
			if fVal < node.SplitValue {
				curr = node.LeftChild
			} else {
				curr = node.RightChild
			}
		}
		return -1
	}

	verifyTrees := func(t *testing.T, name string, data ColumnarDataset, params LightGBMParams) {
		t.Helper()
		trees, baseVal := TrainLeafwiseGBDTColumnar(data, params)
		if len(trees) == 0 {
			t.Fatalf("%s: expected non-empty trees", name)
		}

		n := data.NumSamples
		maxLeaf := resolveMaxLeafValue(params.MaxLeafValue)
		preds := make([]float64, n)
		for i := range preds {
			preds[i] = baseVal
		}
		residuals := make([]float64, n)

		for tIdx, tree := range trees {
			for i := 0; i < n; i++ {
				residuals[i] = data.Targets[i] - preds[i]
			}
			routed := make(map[int][]int)
			for i := 0; i < n; i++ {
				leafID := routeToLeaf(tree.Nodes, data, i)
				if leafID < 0 || leafID >= len(tree.Nodes) || tree.Nodes[leafID].SplitFeature != -1 {
					t.Fatalf("%s tree %d sample %d routed to invalid leaf %d", name, tIdx, i, leafID)
				}
				routed[leafID] = append(routed[leafID], i)
			}

			for nodeIdx, node := range tree.Nodes {
				if node.SplitFeature != -1 {
					continue
				}
				idxs := routed[nodeIdx]
				if len(idxs) < params.MinChildSamples {
					t.Fatalf("%s tree %d leaf %d has %d routed samples < MinChildSamples=%d",
						name, tIdx, nodeIdx, len(idxs), params.MinChildSamples)
				}

				var wantLeaf float64
				if params.LossFunction == LossPinball {
					var sumW float64
					vals := make([]float64, len(idxs))
					ws := make([]float64, len(idxs))
					for k, sIdx := range idxs {
						vals[k] = residuals[sIdx]
						ws[k] = data.Weights[sIdx]
						sumW += data.Weights[sIdx]
					}
					if sumW+params.L2LeafReg > 1e-9 {
						qVal := WeightedQuantile(vals, ws, params.Quantile)
						wantLeaf = (sumW / (sumW + params.L2LeafReg)) * qVal
					}
				} else {
					var sumW, sumWY float64
					for _, sIdx := range idxs {
						w := data.Weights[sIdx]
						sumW += w
						sumWY += w * residuals[sIdx]
					}
					if sumW+params.L2LeafReg > 1e-9 {
						wantLeaf = sumWY / (sumW + params.L2LeafReg)
					}
				}
				wantLeaf = clampLeafValue(wantLeaf, maxLeaf)
				tol := 1e-9 * math.Max(1.0, math.Abs(wantLeaf))
				if math.Abs(node.LeafValue-wantLeaf) > tol {
					t.Fatalf("%s tree %d leaf %d: LeafValue=%v != routed exact=%v (nRouted=%d)",
						name, tIdx, nodeIdx, node.LeafValue, wantLeaf, len(idxs))
				}
			}

			for i := 0; i < n; i++ {
				preds[i] += params.LearningRate * EvaluateTreeColumnar(tree.Nodes, data, i)
			}
		}
	}

	// 1. Continuous N=1000 with NaN, +Inf, -Inf, -0.0
	const n = 1000
	rng := rand.New(rand.NewSource(77))
	features := make([]float64, 2*n)
	targets := make([]float64, n)
	weights := make([]float64, n)
	negZero := math.Copysign(0.0, -1.0)
	for i := 0; i < n; i++ {
		x0 := float64(i)*0.1 - 50.0 + rng.NormFloat64()*0.05
		x1 := rng.Float64()*20.0 - 10.0
		switch i % 50 {
		case 0:
			x0 = math.NaN()
		case 1:
			x0 = math.Inf(1)
		case 2:
			x0 = math.Inf(-1)
		case 3:
			x0 = negZero
		}
		features[i] = x0
		features[n+i] = x1
		if math.IsNaN(x0) || math.IsInf(x0, 0) {
			targets[i] = 5.0 + 0.5*x1
		} else {
			targets[i] = 2.0*x0 - 1.5*x1 + rng.NormFloat64()
		}
		weights[i] = 0.5 + rng.Float64()*2.0
	}
	contData := ColumnarDataset{
		NumSamples:  n,
		NumFeatures: 2,
		Features:    features,
		Targets:     targets,
		Weights:     weights,
	}
	contData.Binned = QuantizeDataset(contData, 256)

	verifyTrees(t, "continuous_MSE", contData, LightGBMParams{
		MaxDepth:        5,
		MaxLeaves:       15,
		MinChildSamples: 20,
		Estimators:      3,
		LearningRate:    0.1,
		L2LeafReg:       1.5,
	})
	verifyTrees(t, "continuous_Pinball_0.5", contData, LightGBMParams{
		MaxDepth:        5,
		MaxLeaves:       15,
		MinChildSamples: 20,
		Estimators:      3,
		LearningRate:    0.1,
		L2LeafReg:       1.5,
		LossFunction:    LossPinball,
		Quantile:        0.5,
	})
	verifyTrees(t, "continuous_Pinball_0.9", contData, LightGBMParams{
		MaxDepth:        5,
		MaxLeaves:       15,
		MinChildSamples: 20,
		Estimators:      3,
		LearningRate:    0.1,
		L2LeafReg:       1.5,
		LossFunction:    LossPinball,
		Quantile:        0.9,
	})

	// 2. Caller-supplied misaligned pre-binned BinnedDataset (Bins disagrees with raw Features)
	const nMis = 100
	misFeat := make([]float64, nMis)
	misY := make([]float64, nMis)
	misW := make([]float64, nMis)
	misBins := make([]uint8, nMis)
	for i := 0; i < nMis; i++ {
		misFeat[i] = float64(i)
		misY[i] = float64(i) * 3.0
		misW[i] = 1.0
		// Intentionally misassign samples 45..54 (raw values 45..54) to bin 0 even though midpoint is 50.0,
		// and samples 0..2 to bin 1, so histogram counts/sums diverge from raw feature partition.
		if i < 3 {
			misBins[i] = 1
		} else if i < 55 {
			misBins[i] = 0
		} else {
			misBins[i] = 1
		}
	}
	misData := ColumnarDataset{
		NumSamples:  nMis,
		NumFeatures: 1,
		Features:    misFeat,
		Targets:     misY,
		Weights:     misW,
		Binned: BinnedDataset{
			NumSamples:    nMis,
			NumFeatures:   1,
			MaxBins:       2,
			Bins:          misBins,
			BinBoundaries: [][]float64{{0.0, 100.0}},
			BinCounts:     []int{2},
		},
	}
	verifyTrees(t, "misaligned_prebinned_MSE", misData, LightGBMParams{
		MaxDepth:        3,
		MaxLeaves:       8,
		MinChildSamples: 10,
		Estimators:      2,
		LearningRate:    0.1,
		L2LeafReg:       1.0,
	})
	verifyTrees(t, "misaligned_prebinned_Pinball", misData, LightGBMParams{
		MaxDepth:        3,
		MaxLeaves:       8,
		MinChildSamples: 10,
		Estimators:      2,
		LearningRate:    0.1,
		L2LeafReg:       1.0,
		LossFunction:    LossPinball,
		Quantile:        0.5,
	})

	// 3. Misaligned pre-binned matrix where histogram thinks minChildSamples=10 is met,
	//    but raw feature split sends only 2 samples to left child -> must reject split and keep parent as leaf.
	misSmallLeftBins := make([]uint8, nMis)
	for i := 0; i < nMis; i++ {
		if i < 50 {
			misSmallLeftBins[i] = 0
		} else {
			misSmallLeftBins[i] = 1
		}
	}
	misSmallLeftData := ColumnarDataset{
		NumSamples:  nMis,
		NumFeatures: 1,
		Features:    misFeat, // 0..99
		Targets:     misY,
		Weights:     misW,
		Binned: BinnedDataset{
			NumSamples:    nMis,
			NumFeatures:   1,
			MaxBins:       2,
			Bins:          misSmallLeftBins,
			BinBoundaries: [][]float64{{0.0, 4.0}}, // midpoint 2.0 -> only raw values 0,1 (< 10) go left!
			BinCounts:     []int{2},
		},
	}
	verifyTrees(t, "misaligned_minchild_guard", misSmallLeftData, LightGBMParams{
		MaxDepth:        3,
		MaxLeaves:       8,
		MinChildSamples: 10,
		Estimators:      1,
		LearningRate:    0.1,
		L2LeafReg:       1.0,
	})
}

func TestEarlyStopping_AllWorseningTruncatesToZero(t *testing.T) {
	t.Parallel()
	const n = 20
	trainX := make([]FeatureVector, n)
	trainY := make([]float64, n)
	valX := make([]FeatureVector, n)
	valY := make([]float64, n)
	for i := 0; i < n; i++ {
		x := float64(i)
		trainX[i] = FeatureVector{Values: []float64{x}}
		trainY[i] = 10.0 * x
		valX[i] = FeatureVector{Values: []float64{x}}
		// Strictly anti-correlated with identical mean/median -> every boosting step worsens validation loss.
		valY[i] = 10.0 * float64(n-1-i)
	}
	trainData := ToColumnar(trainX, trainY, nil)
	valData := ToColumnar(valX, valY, nil)

	wantMean := 95.0 // mean of 0, 10, ..., 190
	cases := []struct {
		name         string
		loss         string
		quantile     float64
		iters        int
		patience     int
		valData      ColumnarDataset
		expectedBase float64
	}{
		{"MSE_standard", LossMSE, 0, 20, 5, valData, wantMean},
		{"Pinball_standard", LossPinball, 0.5, 20, 5, valData, wantMean},
		{"MSE_patience1_iters1", LossMSE, 0, 1, 1, valData, wantMean},
		{"Pinball_patience1_iters1", LossPinball, 0.5, 1, 1, valData, wantMean},
	}

	for _, tc := range cases {
		t.Run("Symmetric_"+tc.name, func(t *testing.T) {
			trees, base := TrainSymmetricGBDTColumnar(trainData, CatBoostParams{
				Depth:                 3,
				Iterations:            tc.iters,
				LearningRate:          0.2,
				L2LeafReg:             1.0,
				LossFunction:          tc.loss,
				Quantile:              tc.quantile,
				EarlyStoppingPatience: tc.patience,
				ValidationData:        tc.valData,
			})
			if len(trees) != 0 {
				t.Fatalf("expected 0 trees when every iteration worsens validation loss, got %d", len(trees))
			}
			if math.Abs(base-tc.expectedBase) > 1e-6 {
				t.Fatalf("baseValue = %v, want %v", base, tc.expectedBase)
			}
		})
		t.Run("Leafwise_"+tc.name, func(t *testing.T) {
			trees, base := TrainLeafwiseGBDTColumnar(trainData, LightGBMParams{
				MaxDepth:              3,
				MaxLeaves:             8,
				MinChildSamples:       2,
				Estimators:            tc.iters,
				LearningRate:          0.2,
				L2LeafReg:             1.0,
				LossFunction:          tc.loss,
				Quantile:              tc.quantile,
				EarlyStoppingPatience: tc.patience,
				ValidationData:        tc.valData,
			})
			if len(trees) != 0 {
				t.Fatalf("expected 0 trees when every iteration worsens validation loss, got %d", len(trees))
			}
			if math.Abs(base-tc.expectedBase) > 1e-6 {
				t.Fatalf("baseValue = %v, want %v", base, tc.expectedBase)
			}
		})
	}

	// Flat validation loss (learning rate 0 -> identical validation loss every step) and NaN validation targets
	nanValY := make([]float64, n)
	for i := range nanValY {
		nanValY[i] = math.NaN()
	}
	nanValData := ToColumnar(valX, nanValY, nil)

	for _, tc := range []struct {
		name    string
		lr      float64
		valData ColumnarDataset
	}{
		{"flat_val_loss_lr0", 0.0, valData},
		{"nan_val_targets", 0.2, nanValData},
	} {
		t.Run("Symmetric_"+tc.name, func(t *testing.T) {
			trees, _ := TrainSymmetricGBDTColumnar(trainData, CatBoostParams{
				Depth:                 3,
				Iterations:            10,
				LearningRate:          tc.lr,
				L2LeafReg:             1.0,
				EarlyStoppingPatience: 3,
				ValidationData:        tc.valData,
			})
			if len(trees) != 0 {
				t.Fatalf("%s: expected 0 trees, got %d", tc.name, len(trees))
			}
		})
		t.Run("Leafwise_"+tc.name, func(t *testing.T) {
			trees, _ := TrainLeafwiseGBDTColumnar(trainData, LightGBMParams{
				MaxDepth:              3,
				MaxLeaves:             8,
				MinChildSamples:       2,
				Estimators:            10,
				LearningRate:          tc.lr,
				L2LeafReg:             1.0,
				EarlyStoppingPatience: 3,
				ValidationData:        tc.valData,
			})
			if len(trees) != 0 {
				t.Fatalf("%s: expected 0 trees, got %d", tc.name, len(trees))
			}
		})
	}
}

func TestEarlyStopping_NonExhaustedPatienceTruncatesAtBestIter(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewSource(101))
	const nTrain = 80
	const nVal = 60
	const nFeatures = 4

	makeNoisy := func(n int) ([]FeatureVector, []float64) {
		X := make([]FeatureVector, n)
		Y := make([]float64, n)
		for i := 0; i < n; i++ {
			vals := make([]float64, nFeatures)
			for f := 0; f < nFeatures; f++ {
				vals[f] = rng.Float64()*4.0 - 2.0
			}
			X[i] = FeatureVector{Values: vals}
			Y[i] = 3.0*vals[0] + rng.NormFloat64()*3.0
		}
		return X, Y
	}
	trainX, trainY := makeNoisy(nTrain)
	valX, valY := makeNoisy(nVal)
	trainData := ToColumnar(trainX, trainY, nil)
	valData := ToColumnar(valX, valY, nil)

	findBestPrefix := func(trees []Tree, base, lr float64, isPinball bool, q float64) int {
		valPreds := make([]float64, valData.NumSamples)
		for i := range valPreds {
			valPreds[i] = base
		}
		// Ensure uniform weights matching resolveValidationColumnar
		vd := valData
		vd.Weights = make([]float64, vd.NumSamples)
		for i := range vd.Weights {
			vd.Weights[i] = 1.0
		}
		bestLoss := computeValidationLoss(vd, valPreds, isPinball, q)
		bestIter := -1
		for m, tr := range trees {
			for i := 0; i < vd.NumSamples; i++ {
				valPreds[i] += lr * EvaluateTreeColumnar(tr.Nodes, vd, i)
			}
			loss := computeValidationLoss(vd, valPreds, isPinball, q)
			if loss < bestLoss-1e-12 {
				bestLoss = loss
				bestIter = m
			}
		}
		return bestIter
	}

	const budget = 15
	const hugePatience = 50 // > budget so break never fires

	for _, lossFn := range []string{LossMSE, LossPinball} {
		isPinball := lossFn == LossPinball
		q := 0.5
		if !isPinball {
			q = 0.0
		}

		// Symmetric GBDT
		cbBaseParams := CatBoostParams{
			Depth:        5,
			Iterations:   budget,
			LearningRate: 0.5,
			L2LeafReg:    0.1,
			LossFunction: lossFn,
			Quantile:     q,
		}
		fullCB, baseCB := TrainSymmetricGBDTColumnar(trainData, cbBaseParams)
		wantBestCB := findBestPrefix(fullCB, baseCB, cbBaseParams.LearningRate, isPinball, q)
		if wantBestCB < 0 || wantBestCB >= budget-1 {
			t.Fatalf("Symmetric %s: test setup did not produce interior bestIter (got %d for budget %d)", lossFn, wantBestCB, budget)
		}
		cbESParams := cbBaseParams
		cbESParams.EarlyStoppingPatience = hugePatience
		cbESParams.ValidationData = valData
		esCB, _ := TrainSymmetricGBDTColumnar(trainData, cbESParams)
		if len(esCB) != wantBestCB+1 {
			t.Fatalf("Symmetric %s: non-exhausted patience returned %d trees, want %d (bestIter=%d)",
				lossFn, len(esCB), wantBestCB+1, wantBestCB)
		}

		// Leafwise GBDT
		lgbBaseParams := LightGBMParams{
			MaxDepth:        5,
			MaxLeaves:       16,
			MinChildSamples: 2,
			Estimators:      budget,
			LearningRate:    0.5,
			L2LeafReg:       0.1,
			LossFunction:    lossFn,
			Quantile:        q,
		}
		fullLGB, baseLGB := TrainLeafwiseGBDTColumnar(trainData, lgbBaseParams)
		wantBestLGB := findBestPrefix(fullLGB, baseLGB, lgbBaseParams.LearningRate, isPinball, q)
		if wantBestLGB < 0 || wantBestLGB >= budget-1 {
			t.Fatalf("Leafwise %s: test setup did not produce interior bestIter (got %d for budget %d)", lossFn, wantBestLGB, budget)
		}
		lgbESParams := lgbBaseParams
		lgbESParams.EarlyStoppingPatience = hugePatience
		lgbESParams.ValidationData = valData
		esLGB, _ := TrainLeafwiseGBDTColumnar(trainData, lgbESParams)
		if len(esLGB) != wantBestLGB+1 {
			t.Fatalf("Leafwise %s: non-exhausted patience returned %d trees, want %d (bestIter=%d)",
				lossFn, len(esLGB), wantBestLGB+1, wantBestLGB)
		}
	}

	// Boundary case: bestIter == 0 (iter 0 hits exact val loss 0.0, all subsequent iters overshoot)
	b0X := []FeatureVector{
		{Values: []float64{0.0}},
		{Values: []float64{1.0}},
		{Values: []float64{2.0}},
		{Values: []float64{3.0}},
	}
	b0TrainData := ToColumnar(b0X, []float64{0.0, 0.0, 100.0, 100.0}, nil)
	b0ValData := ToColumnar(b0X, []float64{40.0, 40.0, 60.0, 60.0}, nil)
	for _, patience := range []int{3, 50} {
		cbB0, _ := TrainSymmetricGBDTColumnar(b0TrainData, CatBoostParams{
			Depth:                 1,
			Iterations:            10,
			LearningRate:          0.2,
			L2LeafReg:             0.0,
			EarlyStoppingPatience: patience,
			ValidationData:        b0ValData,
		})
		if len(cbB0) != 1 {
			t.Fatalf("Symmetric bestIter==0 (patience=%d): got %d trees, want 1", patience, len(cbB0))
		}
		lgbB0, _ := TrainLeafwiseGBDTColumnar(b0TrainData, LightGBMParams{
			MaxDepth:              1,
			MaxLeaves:             2,
			MinChildSamples:       1,
			Estimators:            10,
			LearningRate:          0.2,
			L2LeafReg:             0.0,
			EarlyStoppingPatience: patience,
			ValidationData:        b0ValData,
		})
		if len(lgbB0) != 1 {
			t.Fatalf("Leafwise bestIter==0 (patience=%d): got %d trees, want 1", patience, len(lgbB0))
		}
	}

	// Boundary case: bestIter == Iterations-1 (monotonically improving validation loss with small LR)
	cleanX := make([]FeatureVector, 40)
	cleanY := make([]float64, 40)
	for i := 0; i < 40; i++ {
		cleanX[i] = FeatureVector{Values: []float64{float64(i)}}
		cleanY[i] = float64(i) * 2.0
	}
	cleanData := ToColumnar(cleanX, cleanY, nil)
	cbClean, _ := TrainSymmetricGBDTColumnar(cleanData, CatBoostParams{
		Depth:                 3,
		Iterations:            5,
		LearningRate:          0.05,
		L2LeafReg:             1.0,
		EarlyStoppingPatience: 50,
		ValidationData:        cleanData,
	})
	if len(cbClean) != 5 {
		t.Fatalf("Symmetric monotonic improvement: expected 5 trees (bestIter==Iterations-1), got %d", len(cbClean))
	}
	lgbClean, _ := TrainLeafwiseGBDTColumnar(cleanData, LightGBMParams{
		MaxDepth:              3,
		MaxLeaves:             8,
		MinChildSamples:       2,
		Estimators:            5,
		LearningRate:          0.05,
		L2LeafReg:             1.0,
		EarlyStoppingPatience: 50,
		ValidationData:        cleanData,
	})
	if len(lgbClean) != 5 {
		t.Fatalf("Leafwise monotonic improvement: expected 5 trees (bestIter==Estimators-1), got %d", len(lgbClean))
	}
}

func TestTrainEnsembleColumnar_WeightNormalizationAndValidation(t *testing.T) {
	t.Parallel()
	const n = 40
	X := make([]FeatureVector, n)
	YConst := make([]float64, n)
	YLin := make([]float64, n)
	for i := 0; i < n; i++ {
		X[i] = FeatureVector{Values: []float64{float64(i)}}
		YConst[i] = 42.0
		YLin[i] = 10.0 + 2.0*float64(i)
	}
	constData := ToColumnar(X, YConst, nil)
	linData := ToColumnar(X, YLin, nil)

	// 1. ExtraTrees.Estimators = 0 on DefaultEnsembleConfig must NOT silently under-predict by 33%
	cfgNoET := DefaultEnsembleConfig()
	cfgNoET.CatBoost.Iterations = 10
	cfgNoET.LightGBM.Estimators = 10
	cfgNoET.ExtraTrees.Estimators = 0
	mNoET := TrainEnsembleColumnar(constData, cfgNoET)
	if pred := mNoET.Predict([]float64{20.0}); math.Abs(pred-42.0) > 1e-6 {
		t.Fatalf("ExtraTrees.Estimators=0 on constant 42.0: got %v, want 42.0", pred)
	}

	// 2. Disabling CatBoost (Iterations=0) while LightGBM is active must zero cbW (no shrinkage to constant cbBase)
	cfgOnlyLGB := DefaultEnsembleConfig()
	cfgOnlyLGB.CatBoost.Iterations = 0
	cfgOnlyLGB.LightGBM.Estimators = 30
	cfgOnlyLGB.LightGBM.MinChildSamples = 2
	cfgOnlyLGB.LightGBM.LearningRate = 0.1
	cfgOnlyLGB.ExtraTrees.Estimators = 0
	mOnlyLGB := TrainEnsembleColumnar(linData, cfgOnlyLGB)

	pureLGBTrees, pureLGBBase := TrainLeafwiseGBDTColumnar(linData, cfgOnlyLGB.LightGBM)
	pureLGB := &Model{BaseValue: pureLGBBase, Trees: pureLGBTrees, LearningRate: cfgOnlyLGB.LightGBM.LearningRate}
	for _, x := range []float64{0.0, 15.0, 39.0} {
		got := mOnlyLGB.Predict([]float64{x})
		want := pureLGB.Predict([]float64{x})
		if math.Abs(got-want) > 1e-6 {
			t.Fatalf("disabled CatBoost at x=%v: ensemble=%v != pure LightGBM=%v", x, got, want)
		}
	}

	// 3. Disabling LightGBM (Estimators=0) while CatBoost is active must zero lgbW
	cfgOnlyCB := DefaultEnsembleConfig()
	cfgOnlyCB.CatBoost.Iterations = 30
	cfgOnlyCB.CatBoost.LearningRate = 0.1
	cfgOnlyCB.LightGBM.Estimators = 0
	cfgOnlyCB.ExtraTrees.Estimators = 0
	mOnlyCB := TrainEnsembleColumnar(linData, cfgOnlyCB)

	pureCBTrees, pureCBBase := TrainSymmetricGBDTColumnar(linData, cfgOnlyCB.CatBoost)
	pureCB := &Model{BaseValue: pureCBBase, Trees: pureCBTrees, LearningRate: cfgOnlyCB.CatBoost.LearningRate}
	for _, x := range []float64{0.0, 15.0, 39.0} {
		got := mOnlyCB.Predict([]float64{x})
		want := pureCB.Predict([]float64{x})
		if math.Abs(got-want) > 1e-6 {
			t.Fatalf("disabled LightGBM at x=%v: ensemble=%v != pure CatBoost=%v", x, got, want)
		}
	}

	// 4. Only ExtraTrees active -> BaseValue == 0 and matches pure ExtraTrees average
	cfgOnlyET := DefaultEnsembleConfig()
	cfgOnlyET.CatBoost.Iterations = 0
	cfgOnlyET.LightGBM.Estimators = 0
	cfgOnlyET.ExtraTrees.Estimators = 15
	cfgOnlyET.ExtraTrees.MinSamplesLeaf = 2
	mOnlyET := TrainEnsembleColumnar(constData, cfgOnlyET)
	if mOnlyET.BaseValue != 0.0 {
		t.Fatalf("only ExtraTrees active: BaseValue=%v, want 0.0", mOnlyET.BaseValue)
	}
	if pred := mOnlyET.Predict([]float64{20.0}); math.Abs(pred-42.0) > 1e-6 {
		t.Fatalf("only ExtraTrees active on constant 42.0: got %v, want 42.0", pred)
	}

	// 5. All three components disabled (<=0 estimators) -> preserves constant baseValue predictor
	cfgAllOff := DefaultEnsembleConfig()
	cfgAllOff.CatBoost.Iterations = 0
	cfgAllOff.LightGBM.Estimators = 0
	cfgAllOff.ExtraTrees.Estimators = 0
	mAllOff := TrainEnsembleColumnar(constData, cfgAllOff)
	if len(mAllOff.Trees) != 0 {
		t.Fatalf("all components disabled: expected 0 trees, got %d", len(mAllOff.Trees))
	}
	if pred := mAllOff.Predict([]float64{20.0}); math.Abs(pred-42.0) > 1e-6 {
		t.Fatalf("all components disabled on constant 42.0: got %v, want 42.0", pred)
	}

	// 6. Extreme & non-unit weight normalization (overflow/underflow safe)
	for _, tc := range []struct {
		name string
		w    [3]float64
		et   int
	}{
		{"unit_1_1_1", [3]float64{1.0, 1.0, 1.0}, 5},
		{"overflow_1e308", [3]float64{1e308, 1e308, 0.0}, 0},
		{"underflow_1e-308", [3]float64{1e-308, 1e-308, 0.0}, 0},
		{"subnormal_5e-324", [3]float64{math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat64, 0.0}, 0},
		{"negzero_mixed", [3]float64{math.Copysign(0.0, -1.0), 1.0, 0.0}, 0},
	} {
		cfg := DefaultEnsembleConfig()
		cfg.CatBoostWeight = tc.w[0]
		cfg.LightGBMWeight = tc.w[1]
		cfg.ExtraTreesWeight = tc.w[2]
		cfg.CatBoost.Iterations = 5
		cfg.LightGBM.Estimators = 5
		cfg.ExtraTrees.Estimators = tc.et
		m := TrainEnsembleColumnar(constData, cfg)
		pred := m.Predict([]float64{20.0})
		if math.IsNaN(pred) || math.IsInf(pred, 0) || math.Abs(pred-42.0) > 1e-6 {
			t.Fatalf("%s: expected unbiased prediction 42.0, got %v", tc.name, pred)
		}
	}

	// 7. All-zero weights [0,0,0] and [-0.0,-0.0,-0.0] must NOT panic and must output 0.0 (agilecast contract)
	for _, z := range []float64{0.0, math.Copysign(0.0, -1.0)} {
		cfgZero := DefaultEnsembleConfig()
		cfgZero.CatBoostWeight = z
		cfgZero.LightGBMWeight = z
		cfgZero.ExtraTreesWeight = z
		cfgZero.CatBoost.Iterations = 5
		cfgZero.LightGBM.Estimators = 5
		cfgZero.ExtraTrees.Estimators = 5
		mZero := TrainEnsembleColumnar(constData, cfgZero)
		if pred := mZero.Predict([]float64{20.0}); pred != 0.0 {
			t.Fatalf("all-zero weights (%v): expected prediction 0.0, got %v", z, pred)
		}
	}

	// 8. LearningRate == 0.0 is allowed (no panic)
	cfgLR0 := DefaultEnsembleConfig()
	cfgLR0.CatBoost.Iterations = 5
	cfgLR0.CatBoost.LearningRate = 0.0
	cfgLR0.LightGBM.Estimators = 5
	cfgLR0.LightGBM.LearningRate = 0.0
	cfgLR0.ExtraTrees.Estimators = 0
	mLR0 := TrainEnsembleColumnar(constData, cfgLR0)
	if pred := mLR0.Predict([]float64{20.0}); math.Abs(pred-42.0) > 1e-6 {
		t.Fatalf("LearningRate=0.0: expected base prediction 42.0, got %v", pred)
	}

	// 9. Unknown LossFunction must panic (including case mismatches "Pinball"/"MSE")
	for _, badLoss := range []string{"Pinball", "MSE", "pinbal", "huber"} {
		assertPanics(t, "EnsembleConfig.LossFunction="+badLoss, func() {
			cfg := DefaultEnsembleConfig()
			cfg.LossFunction = badLoss
			TrainEnsembleColumnar(constData, cfg)
		})
		assertPanics(t, "CatBoost.LossFunction="+badLoss, func() {
			cfg := DefaultEnsembleConfig()
			cfg.CatBoost.LossFunction = badLoss
			TrainEnsembleColumnar(constData, cfg)
		})
		assertPanics(t, "LightGBM.LossFunction="+badLoss, func() {
			cfg := DefaultEnsembleConfig()
			cfg.LightGBM.LossFunction = badLoss
			TrainEnsembleColumnar(constData, cfg)
		})
		assertPanics(t, "ExtraTrees.LossFunction="+badLoss, func() {
			cfg := DefaultEnsembleConfig()
			cfg.ExtraTrees.LossFunction = badLoss
			TrainEnsembleColumnar(constData, cfg)
		})
		assertPanics(t, "TrainSymmetricGBDTColumnar LossFunction="+badLoss, func() {
			TrainSymmetricGBDTColumnar(constData, CatBoostParams{LossFunction: badLoss, Iterations: 1, LearningRate: 0.1})
		})
		assertPanics(t, "TrainLeafwiseGBDTColumnar LossFunction="+badLoss, func() {
			TrainLeafwiseGBDTColumnar(constData, LightGBMParams{LossFunction: badLoss, Estimators: 1, LearningRate: 0.1})
		})
		assertPanics(t, "TrainExtraTreesColumnar LossFunction="+badLoss, func() {
			TrainExtraTreesColumnar(constData, ExtraTreesParams{LossFunction: badLoss, Estimators: 1})
		})
	}

	// 10. Negative, NaN, and +/-Inf ensemble weights must panic
	badFloats := []float64{-1e-15, -1.0, math.NaN(), math.Inf(1), math.Inf(-1)}
	for _, badW := range badFloats {
		assertPanics(t, fmt.Sprintf("CatBoostWeight=%v", badW), func() {
			cfg := DefaultEnsembleConfig()
			cfg.CatBoostWeight = badW
			TrainEnsembleColumnar(constData, cfg)
		})
		assertPanics(t, fmt.Sprintf("LightGBMWeight=%v", badW), func() {
			cfg := DefaultEnsembleConfig()
			cfg.LightGBMWeight = badW
			TrainEnsembleColumnar(constData, cfg)
		})
		assertPanics(t, fmt.Sprintf("ExtraTreesWeight=%v", badW), func() {
			cfg := DefaultEnsembleConfig()
			cfg.ExtraTreesWeight = badW
			TrainEnsembleColumnar(constData, cfg)
		})
	}

	// 11. Negative, NaN, and +/-Inf LearningRate must panic
	for _, badLR := range badFloats {
		assertPanics(t, fmt.Sprintf("Ensemble CatBoost.LearningRate=%v", badLR), func() {
			cfg := DefaultEnsembleConfig()
			cfg.CatBoost.LearningRate = badLR
			TrainEnsembleColumnar(constData, cfg)
		})
		assertPanics(t, fmt.Sprintf("Ensemble LightGBM.LearningRate=%v", badLR), func() {
			cfg := DefaultEnsembleConfig()
			cfg.LightGBM.LearningRate = badLR
			TrainEnsembleColumnar(constData, cfg)
		})
		assertPanics(t, fmt.Sprintf("Standalone Symmetric LearningRate=%v", badLR), func() {
			TrainSymmetricGBDTColumnar(constData, CatBoostParams{Iterations: 1, LearningRate: badLR})
		})
		assertPanics(t, fmt.Sprintf("Standalone Leafwise LearningRate=%v", badLR), func() {
			TrainLeafwiseGBDTColumnar(constData, LightGBMParams{Estimators: 1, LearningRate: badLR})
		})
	}

	// 12. Preserve exact panic substring for early stopping patience (agilecast contract)
	func() {
		defer func() {
			r := recover()
			if r == nil {
				t.Fatalf("expected panic for negative early stopping patience")
			}
			msg := fmt.Sprint(r)
			if !strings.Contains(msg, "treeboost: invalid early stopping patience") {
				t.Fatalf("panic message %q missing required substring %q", msg, "treeboost: invalid early stopping patience")
			}
		}()
		cfg := DefaultEnsembleConfig()
		cfg.EarlyStoppingPatience = -1
		TrainEnsembleColumnar(constData, cfg)
	}()

	// 13. Direct checks on error-returning validators and normalizeEnsembleWeights
	if err := validateEnsembleConfigErr(DefaultEnsembleConfig()); err != nil {
		t.Fatalf("DefaultEnsembleConfig unexpectedly failed validation: %v", err)
	}
	badCfg := DefaultEnsembleConfig()
	badCfg.CatBoostWeight = -1e-15
	if err := validateEnsembleConfigErr(badCfg); err == nil {
		t.Fatalf("validateEnsembleConfigErr accepted negative weight")
	}

	cbW, lgbW, etW := normalizeEnsembleWeights(1.0/3.0, 1.0/3.0, 1.0/3.0, 10, 10, 10)
	if cbW != 1.0/3.0 || lgbW != 1.0/3.0 || etW != 1.0/3.0 {
		t.Fatalf("unit-sum weights not preserved bit-exact: got (%v, %v, %v)", cbW, lgbW, etW)
	}
	cbW, lgbW, etW = normalizeEnsembleWeights(1e308, 1e308, 0.0, 10, 10, 0)
	if cbW != 0.5 || lgbW != 0.5 || etW != 0.0 {
		t.Fatalf("[1e308, 1e308, 0] normalized to (%v, %v, %v), want (0.5, 0.5, 0)", cbW, lgbW, etW)
	}
	cbW, lgbW, etW = normalizeEnsembleWeights(1e-308, 1e-308, 0.0, 10, 10, 0)
	if cbW != 0.5 || lgbW != 0.5 || etW != 0.0 {
		t.Fatalf("[1e-308, 1e-308, 0] normalized to (%v, %v, %v), want (0.5, 0.5, 0)", cbW, lgbW, etW)
	}
	cbW, lgbW, etW = normalizeEnsembleWeights(0.0, 0.0, 0.0, 10, 10, 10)
	if cbW != 0.0 || lgbW != 0.0 || etW != 0.0 {
		t.Fatalf("[0, 0, 0] normalized to (%v, %v, %v), want (0, 0, 0)", cbW, lgbW, etW)
	}
	cbW, lgbW, etW = normalizeEnsembleWeights(1.0/3.0, 1.0/3.0, 1.0/3.0, 0, 0, 0)
	if cbW != 0.5 || lgbW != 0.5 || etW != 0.0 {
		t.Fatalf("all-disabled default weights normalized to (%v, %v, %v), want (0.5, 0.5, 0)", cbW, lgbW, etW)
	}
}

func TestColumnarEntryPoints_UnbinnedParityAndImmutability(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewSource(31))
	const n = 200
	const nFeatures = 4
	X := make([]FeatureVector, n)
	Y := make([]float64, n)
	W := make([]float64, n)
	for i := 0; i < n; i++ {
		vals := make([]float64, nFeatures)
		for f := 0; f < nFeatures; f++ {
			vals[f] = rng.NormFloat64() * 3.0
		}
		X[i] = FeatureVector{Values: vals}
		Y[i] = 2.5*vals[0] - 1.2*vals[1] + 0.5*vals[2]*vals[3]
		W[i] = 0.5 + rng.Float64()
	}

	prebinned := ToColumnar(X, Y, W)
	unbinned := prebinned
	unbinned.Binned = BinnedDataset{}

	cbParams := CatBoostParams{
		Depth:        4,
		Iterations:   6,
		LearningRate: 0.1,
		L2LeafReg:    3.0,
	}
	wantCB, wantCBBase := TrainSymmetricGBDTColumnar(prebinned, cbParams)
	gotCB, gotCBBase := TrainSymmetricGBDTColumnar(unbinned, cbParams)
	if gotCBBase != wantCBBase || !reflect.DeepEqual(gotCB, wantCB) {
		t.Fatalf("TrainSymmetricGBDTColumnar unbinned diverged from pre-binned (L2LeafReg=3.0)")
	}
	if len(unbinned.Binned.Bins) != 0 {
		t.Fatalf("TrainSymmetricGBDTColumnar mutated caller's ColumnarDataset.Binned")
	}

	lgbParams := LightGBMParams{
		MaxDepth:        4,
		MaxLeaves:       12,
		MinChildSamples: 5,
		Estimators:      6,
		LearningRate:    0.1,
		L2LeafReg:       3.0,
	}
	wantLGB, wantLGBBase := TrainLeafwiseGBDTColumnar(prebinned, lgbParams)
	gotLGB, gotLGBBase := TrainLeafwiseGBDTColumnar(unbinned, lgbParams)
	if gotLGBBase != wantLGBBase || !reflect.DeepEqual(gotLGB, wantLGB) {
		t.Fatalf("TrainLeafwiseGBDTColumnar unbinned diverged from pre-binned (L2LeafReg=3.0)")
	}
	if len(unbinned.Binned.Bins) != 0 {
		t.Fatalf("TrainLeafwiseGBDTColumnar mutated caller's ColumnarDataset.Binned")
	}

	// Verify caller's nil Weights stays nil across all 4 entry points
	unbinnedNilW := unbinned
	unbinnedNilW.Weights = nil
	_, _ = TrainSymmetricGBDTColumnar(unbinnedNilW, cbParams)
	_, _ = TrainLeafwiseGBDTColumnar(unbinnedNilW, lgbParams)
	_ = TrainExtraTreesColumnar(unbinnedNilW, ExtraTreesParams{Estimators: 2, MinSamplesLeaf: 2, MaxFeatures: 1.0})
	cfg := DefaultEnsembleConfig()
	cfg.CatBoost.Iterations = 2
	cfg.LightGBM.Estimators = 2
	cfg.ExtraTrees.Estimators = 2
	_ = TrainEnsembleColumnar(unbinnedNilW, cfg)
	if unbinnedNilW.Weights != nil || len(unbinnedNilW.Binned.Bins) != 0 {
		t.Fatalf("columnar entry point mutated caller struct (Weights=%v, len(Bins)=%d)", unbinnedNilW.Weights != nil, len(unbinnedNilW.Binned.Bins))
	}
}

func TestColumnarEntryPoints_InvalidShapesPanic(t *testing.T) {
	valid := ToColumnar(
		[]FeatureVector{{Values: []float64{1.0, 2.0}}, {Values: []float64{3.0, 4.0}}},
		[]float64{10.0, 20.0},
		[]float64{1.0, 1.0},
	)

	malformed := []struct {
		name string
		data ColumnarDataset
	}{
		{"negative_NumSamples", ColumnarDataset{NumSamples: -1, NumFeatures: 2}},
		{"negative_NumFeatures", ColumnarDataset{NumSamples: 2, NumFeatures: -1, Targets: []float64{1, 2}}},
		{"int_overflow_dims", ColumnarDataset{NumSamples: math.MaxInt / 2, NumFeatures: 3}},
		{"zero_samples_nonempty_targets", ColumnarDataset{NumSamples: 0, NumFeatures: 0, Targets: []float64{1.0}}},
		{"zero_samples_nonempty_weights", ColumnarDataset{NumSamples: 0, NumFeatures: 0, Weights: []float64{1.0}}},
		{"zero_samples_nonempty_features", ColumnarDataset{NumSamples: 0, NumFeatures: 1, Features: []float64{1.0}}},
		{"short_features", ColumnarDataset{NumSamples: 2, NumFeatures: 2, Features: []float64{1, 2, 3}, Targets: []float64{1, 2}}},
		{"short_targets", ColumnarDataset{NumSamples: 2, NumFeatures: 2, Features: []float64{1, 2, 3, 4}, Targets: []float64{1}}},
		{"short_weights", ColumnarDataset{NumSamples: 2, NumFeatures: 2, Features: []float64{1, 2, 3, 4}, Targets: []float64{1, 2}, Weights: []float64{1}}},
		{"partial_binned_bins_only", func() ColumnarDataset {
			d := valid
			d.Binned = BinnedDataset{NumSamples: 2, NumFeatures: 2, Bins: make([]uint8, 4), BinBoundaries: nil}
			return d
		}()},
		{"partial_binned_boundaries_only", func() ColumnarDataset {
			d := valid
			d.Binned = BinnedDataset{NumSamples: 2, NumFeatures: 2, Bins: nil, BinBoundaries: [][]float64{{1, 3}, {2, 4}}}
			return d
		}()},
		{"short_binned_boundaries", func() ColumnarDataset {
			d := valid
			d.Binned.BinBoundaries = valid.Binned.BinBoundaries[:1]
			return d
		}()},
		{"short_binned_bincounts", func() ColumnarDataset {
			d := valid
			d.Binned.BinCounts = valid.Binned.BinCounts[:1]
			return d
		}()},
		{"mismatched_binned_dims", func() ColumnarDataset {
			d := valid
			d.Binned.NumSamples = 99
			return d
		}()},
	}

	cbParams := CatBoostParams{Depth: 2, Iterations: 2, LearningRate: 0.1}
	lgbParams := LightGBMParams{MaxDepth: 2, MaxLeaves: 4, MinChildSamples: 1, Estimators: 2, LearningRate: 0.1}
	etParams := ExtraTreesParams{Estimators: 2, MinSamplesLeaf: 1, MaxFeatures: 1.0}
	ensCfg := DefaultEnsembleConfig()
	ensCfg.CatBoost.Iterations = 2
	ensCfg.LightGBM.Estimators = 2
	ensCfg.ExtraTrees.Estimators = 2

	for _, tc := range malformed {
		assertPanics(t, "Symmetric/"+tc.name, func() {
			TrainSymmetricGBDTColumnar(tc.data, cbParams)
		})
		assertPanics(t, "Leafwise/"+tc.name, func() {
			TrainLeafwiseGBDTColumnar(tc.data, lgbParams)
		})
		assertPanics(t, "ExtraTrees/"+tc.name, func() {
			TrainExtraTreesColumnar(tc.data, etParams)
		})
		assertPanics(t, "Ensemble/"+tc.name, func() {
			TrainEnsembleColumnar(tc.data, ensCfg)
		})
	}
}

func TestExtraTrees_NaNAndInfAtFirstSample(t *testing.T) {
	t.Parallel()
	// 1. All-NaN decoy column (feature 0) + informative feature 1 whose first 3 samples are NaN, +Inf, -Inf.
	// With MaxFeatures=0.5 (featuresToTry=1), the all-NaN column must not waste featuresChecked, and
	// NaN/±Inf at index 0 must not blind minF/maxF.
	const n = 100
	features := make([]float64, 2*n)
	targets := make([]float64, n)
	weights := make([]float64, n)
	for i := 0; i < n; i++ {
		features[i] = math.NaN() // feature 0: all-NaN decoy
		weights[i] = 1.0
		switch i {
		case 0:
			features[n+i] = math.NaN()
			targets[i] = 50.0
		case 1:
			features[n+i] = math.Inf(1)
			targets[i] = 50.0
		case 2:
			features[n+i] = math.Inf(-1)
			targets[i] = -50.0
		default:
			x := float64(i - 3) // 0..96
			features[n+i] = x
			targets[i] = 10.0 * x
		}
	}
	data := ColumnarDataset{
		NumSamples:  n,
		NumFeatures: 2,
		Features:    features,
		Targets:     targets,
		Weights:     weights,
	}

	trees := TrainExtraTreesColumnar(data, ExtraTreesParams{
		Estimators:     40,
		MinSamplesLeaf: 2,
		MaxFeatures:    0.5,
	})
	if len(trees) != 40 {
		t.Fatalf("expected 40 trees, got %d", len(trees))
	}

	splitCount := 0
	for _, tr := range trees {
		if len(tr.Nodes) > 1 && tr.Nodes[0].SplitFeature == 1 {
			splitCount++
		}
	}
	if splitCount != 40 {
		t.Fatalf("expected all 40 ExtraTrees to split on feature 1 (all-NaN feature 0 must not consume featuresChecked and sample 0 NaN/Inf must not blind feature 1), got %d", splitCount)
	}

	var sseAll, sseInterior float64
	interiorCount := 0
	for i := 3; i < n; i++ {
		var pred float64
		for _, tr := range trees {
			pred += EvaluateTreeColumnar(tr.Nodes, data, i)
		}
		pred /= float64(len(trees))
		if math.IsNaN(pred) || math.IsInf(pred, 0) {
			t.Fatalf("non-finite ExtraTrees prediction at sample %d: %v", i, pred)
		}
		diff := targets[i] - pred
		sseAll += diff * diff
		if i >= 10 && i <= 85 {
			sseInterior += diff * diff
			interiorCount++
		}
	}
	mseAll := sseAll / float64(n-3)
	mseInterior := sseInterior / float64(interiorCount)
	// Raw target variance is ~78,400; interior finite samples avoid boundary leaves shared with NaN/±Inf.
	if mseInterior > 200.0 || mseAll > 5000.0 {
		t.Fatalf("ExtraTrees MSE too high (interior=%v, all=%v; feature 1 was blinded by NaN/Inf)", mseInterior, mseAll)
	}

	// 2. Extreme opposite-sign finite range [-1e308, +1e308] where maxF - minF overflows to +Inf
	const nExt = 40
	extFeat := make([]float64, nExt)
	extY := make([]float64, nExt)
	extW := make([]float64, nExt)
	for i := 0; i < nExt; i++ {
		extW[i] = 1.0
		if i < nExt/2 {
			extFeat[i] = -1e308
			extY[i] = -100.0
		} else {
			extFeat[i] = 1e308
			extY[i] = 100.0
		}
	}
	extData := ColumnarDataset{
		NumSamples:  nExt,
		NumFeatures: 1,
		Features:    extFeat,
		Targets:     extY,
		Weights:     extW,
	}
	extTrees := TrainExtraTreesColumnar(extData, ExtraTreesParams{
		Estimators:     20,
		MinSamplesLeaf: 2,
		MaxFeatures:    1.0,
	})
	var predLow, predHigh float64
	for _, tr := range extTrees {
		predLow += EvaluateTreeColumnar(tr.Nodes, extData, 0)
		predHigh += EvaluateTreeColumnar(tr.Nodes, extData, nExt-1)
	}
	predLow /= float64(len(extTrees))
	predHigh /= float64(len(extTrees))
	if math.Abs(predLow-(-100.0)) > 1e-6 || math.Abs(predHigh-100.0) > 1e-6 {
		t.Fatalf("ExtraTrees [-1e308, +1e308] split failed: predLow=%v (want -100), predHigh=%v (want 100)", predLow, predHigh)
	}
}

func TestSplitScratch_L1CacheFootprint(t *testing.T) {
	if sz := unsafe.Sizeof(splitScratch{}); sz > 16384 {
		t.Fatalf("splitScratch size = %d bytes, want <= 16384 bytes (fits inside 32 KB L1d cache)", sz)
	}
	// Ensure splitScratch contains zero slice fields (no O(N) buffers in parallel worker pool).
	typ := reflect.TypeOf(splitScratch{})
	for i := 0; i < typ.NumField(); i++ {
		if typ.Field(i).Type.Kind() == reflect.Slice {
			t.Fatalf("splitScratch field %s is a slice; worker pool must hold fixed-size O(1) buffers only", typ.Field(i).Name)
		}
	}
}

func TestEnsemble_IntraTreeParallelParity(t *testing.T) {
	// NOTE: Mutates runtime.GOMAXPROCS — must NOT call t.Parallel().
	prev := runtime.GOMAXPROCS(1)
	defer runtime.GOMAXPROCS(prev)

	rng := rand.New(rand.NewSource(2026))
	const nSamples = 4200
	const nFeatures = 16
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)
	W := make([]float64, nSamples)
	for i := 0; i < nSamples; i++ {
		vals := make([]float64, nFeatures)
		for f := 0; f < nFeatures; f++ {
			vals[f] = rng.NormFloat64()
		}
		// Duplicate tied features to stress deterministic ascending tie-breaking across GOMAXPROCS.
		vals[8] = vals[0]
		vals[9] = vals[1]
		X[i] = FeatureVector{Values: vals}
		Y[i] = 3.0*vals[0] - 2.0*vals[1] + 1.5*vals[2]*vals[3] + 0.25*rng.NormFloat64()
		W[i] = 0.5 + rng.Float64()
	}
	data := ToColumnar(X, Y, W)

	for _, loss := range []struct {
		name string
		fn   string
		q    float64
	}{
		{"MSE", LossMSE, 0.0},
		{"Pinball_0.5", LossPinball, 0.5},
	} {
		cbParams := CatBoostParams{
			Depth:           3,
			Iterations:      3,
			LearningRate:    0.1,
			L2LeafReg:       1.0,
			LossFunction:    loss.fn,
			Quantile:        loss.q,
			ColsampleByTree: 0.8,
			ColsampleByNode: 0.8,
		}
		lgbParams := LightGBMParams{
			MaxDepth:        4,
			MaxLeaves:       15,
			MinChildSamples: 20,
			Estimators:      3,
			LearningRate:    0.1,
			L2LeafReg:       1.0,
			LossFunction:    loss.fn,
			Quantile:        loss.q,
			ColsampleByTree: 0.8,
			ColsampleByNode: 0.8,
		}

		runtime.GOMAXPROCS(1)
		seqCB, seqCBBase := TrainSymmetricGBDTColumnar(data, cbParams)
		seqLGB, seqLGBBase := TrainLeafwiseGBDTColumnar(data, lgbParams)

		for _, procs := range []int{2, 4, 8} {
			runtime.GOMAXPROCS(procs)
			parCB, parCBBase := TrainSymmetricGBDTColumnar(data, cbParams)
			if parCBBase != seqCBBase || !reflect.DeepEqual(seqCB, parCB) {
				t.Fatalf("Symmetric %s GOMAXPROCS=%d diverged from GOMAXPROCS=1", loss.name, procs)
			}
			parLGB, parLGBBase := TrainLeafwiseGBDTColumnar(data, lgbParams)
			if parLGBBase != seqLGBBase || !reflect.DeepEqual(seqLGB, parLGB) {
				t.Fatalf("Leafwise %s GOMAXPROCS=%d diverged from GOMAXPROCS=1", loss.name, procs)
			}
		}
	}

	// Stress edge worker partitioning:
	// 1) numFeatures=8 with GOMAXPROCS=32 (numWorkers clamped to numFeatures)
	// 2) numFeatures=9 with GOMAXPROCS=8 (activeWorkers=5 < concurrency=8, partial last chunk fEnd > numFeatures)
	ws := acquireWorkspace(nSamples, nFeatures)
	defer releaseWorkspace(ws)
	ws.Ranges = append(ws.Ranges[:0], nodeRange{start: 0, end: nSamples})
	ctx := symmetricSplitCtx{
		data:       data,
		levelStart: 0,
		levelEnd:   1,
		ranges:     ws.Ranges,
		sampleIdxs: ws.SampleIdxs,
		lambda:     1.0,
	}
	initRes := splitCandidateResult{feature: -1, val: 0.0, score: math.MaxFloat64}

	for _, tc := range []struct {
		name  string
		feats []int
		procs int
	}{
		{"F8_P32_clamped", []int{0, 1, 2, 3, 4, 5, 6, 7}, 32},
		{"F9_P8_partial_chunk", []int{0, 1, 2, 3, 4, 5, 6, 7, 8}, 8},
		{"F9_P8_ties_duplicated", []int{8, 0, 9, 1, 2, 3, 4, 5, 6}, 8},
	} {
		runtime.GOMAXPROCS(1)
		seq := evaluateFeaturesParallel(nSamples, tc.feats, &ws.splitScratch, ctx, initRes, evalSymmetricFeature, isBetterSymmetricSplit)
		runtime.GOMAXPROCS(tc.procs)
		par := evaluateFeaturesParallel(nSamples, tc.feats, &ws.splitScratch, ctx, initRes, evalSymmetricFeature, isBetterSymmetricSplit)
		if par != seq {
			t.Fatalf("%s: parallel result %+v != sequential %+v", tc.name, par, seq)
		}
	}
}

func TestEvaluateFeaturesParallel_SequentialZeroAlloc(t *testing.T) {
	// NOTE: Uses testing.AllocsPerRun — must NOT call t.Parallel().
	X, Y, W := phaseAData(500, 16, 17)
	data := ToColumnar(X, Y, W)
	ws := acquireWorkspace(data.NumSamples, data.NumFeatures)
	defer releaseWorkspace(ws)

	evalFeatures := make([]int, data.NumFeatures)
	for i := range evalFeatures {
		evalFeatures[i] = i
	}
	ranges := []nodeRange{{start: 0, end: data.NumSamples}}

	symCtx := symmetricSplitCtx{
		data:       data,
		levelStart: 0,
		levelEnd:   1,
		ranges:     ranges,
		sampleIdxs: ws.SampleIdxs,
		lambda:     1.0,
	}
	symInit := splitCandidateResult{feature: -1, val: 0.0, score: math.MaxFloat64}
	symAllocs := testing.AllocsPerRun(20, func() {
		res := evaluateFeaturesParallel(data.NumSamples, evalFeatures, &ws.splitScratch, symCtx, symInit, evalSymmetricFeature, isBetterSymmetricSplit)
		if res.feature == -1 {
			t.Fatal("expected split")
		}
	})
	if symAllocs != 0 {
		t.Fatalf("evaluateFeaturesParallel (symmetric sequential) allocated %v allocs/op, want 0", symAllocs)
	}

	var sumW, sumWY float64
	for i := 0; i < data.NumSamples; i++ {
		sumW += data.Weights[i]
		sumWY += data.Weights[i] * data.Targets[i]
	}
	buildNodes := []lgbBuildNode{{
		nodeID: 0, depth: 0, start: 0, end: data.NumSamples,
		splitFeature: -1, leftChild: -1, rightChild: -1, sumW: sumW, sumWY: sumWY,
	}}
	activeLeaves := []int{0}
	lgbCtx := leafwiseSplitCtx{
		data:            data,
		activeLeaves:    activeLeaves,
		buildNodes:      buildNodes,
		sampleIdxs:      ws.SampleIdxs,
		maxDepth:        4,
		minChildSamples: 5,
		lambda:          1.0,
	}
	lgbInit := leafwiseSplitCandidateResult{gain: -1.0, activeIdx: -1, feature: -1}
	lgbAllocs := testing.AllocsPerRun(20, func() {
		res := evaluateFeaturesParallel(data.NumSamples, evalFeatures, &ws.splitScratch, lgbCtx, lgbInit, evalLeafwiseFeature, isBetterLeafwiseSplit)
		if res.activeIdx == -1 {
			t.Fatal("expected split")
		}
	})
	if lgbAllocs != 0 {
		t.Fatalf("evaluateFeaturesParallel (leafwise sequential) allocated %v allocs/op, want 0", lgbAllocs)
	}
}

func TestLeafwiseHistogram_DoesNotAllocate(t *testing.T) {
	// NOTE: Uses testing.AllocsPerRun — must NOT call t.Parallel().
	X, Y, W := phaseAData(500, 4, 19)
	data := ToColumnar(X, Y, W)
	ws := acquireWorkspace(data.NumSamples, data.NumFeatures)
	defer releaseWorkspace(ws)

	var sumW, sumWY float64
	for i := 0; i < data.NumSamples; i++ {
		sumW += data.Weights[i]
		sumWY += data.Weights[i] * data.Targets[i]
	}
	buildNodes := []lgbBuildNode{{
		nodeID: 0, depth: 0, start: 0, end: data.NumSamples,
		splitFeature: -1, leftChild: -1, rightChild: -1, sumW: sumW, sumWY: sumWY,
	}}
	activeLeaves := []int{0}

	allocs := testing.AllocsPerRun(20, func() {
		res := evaluateLeafwiseFeatureSplits(data, 0, activeLeaves, buildNodes, ws.SampleIdxs, 4, 5, 1.0, &ws.splitScratch)
		if res.activeIdx == -1 {
			t.Fatal("expected split")
		}
	})
	if allocs != 0 {
		t.Fatalf("evaluateLeafwiseFeatureSplits allocated %v allocs/op, want 0", allocs)
	}

	// Verify defensive empty-bins guard in both binned splitters
	unbinned := data
	unbinned.Binned = BinnedDataset{}
	if res := evaluateLeafwiseFeatureSplits(unbinned, 0, activeLeaves, buildNodes, ws.SampleIdxs, 4, 5, 1.0, &ws.splitScratch); res.activeIdx != -1 {
		t.Fatalf("expected sentinel on empty bins in evaluateLeafwiseFeatureSplits, got %+v", res)
	}
	ranges := []nodeRange{{start: 0, end: data.NumSamples}}
	if res := evaluateSymmetricFeatureSplitsBinned(unbinned, 0, 0, 1, ranges, ws.SampleIdxs, 1.0, &ws.splitScratch); res.feature != -1 {
		t.Fatalf("expected sentinel on empty bins in evaluateSymmetricFeatureSplitsBinned, got %+v", res)
	}
	if err := validateColumnarDatasetErr(unbinned, true); err == nil {
		t.Fatalf("validateColumnarDatasetErr(unbinned, validateBinned=true) = nil, want error")
	}
}

func TestP2_3_UnbinnedValidationAndFailFastChecks(t *testing.T) {
	rng := rand.New(rand.NewSource(77))
	makeXY := func(n, f int) ([]FeatureVector, []float64) {
		X := make([]FeatureVector, n)
		Y := make([]float64, n)
		for i := 0; i < n; i++ {
			vals := make([]float64, f)
			for j := 0; j < f; j++ {
				vals[j] = rng.NormFloat64()
			}
			X[i] = FeatureVector{Values: vals}
			Y[i] = 2.0*vals[0] - 1.5*vals[1] + 0.3*vals[2]
		}
		return X, Y
	}

	trainX, trainY := makeXY(120, 4)
	valX, valY := makeXY(40, 4)
	trainData := ToColumnar(trainX, trainY, nil)

	// 1. resolveValidationColumnar must NOT quantize/bin ValidationX/Y.
	sharedVal := resolveValidationColumnar(trainData, ColumnarDataset{}, valX, valY, nil)
	if sharedVal.NumSamples != len(valX) || sharedVal.NumFeatures != 4 {
		t.Fatalf("sharedVal shape = (%d, %d), want (%d, 4)", sharedVal.NumSamples, sharedVal.NumFeatures, len(valX))
	}
	if len(sharedVal.Binned.Bins) != 0 || len(sharedVal.Binned.BinBoundaries) != 0 {
		t.Fatalf("expected unbinned sharedValData, got bins=%d boundaries=%d", len(sharedVal.Binned.Bins), len(sharedVal.Binned.BinBoundaries))
	}

	// 2. resolveEnsembleSubConfigs propagates sharedValData only (never raw ValidationX/Y/W).
	baseCfg := DefaultEnsembleConfig()
	baseCfg.CatBoost.Iterations = 15
	baseCfg.CatBoost.Depth = 4
	baseCfg.LightGBM.Estimators = 15
	baseCfg.LightGBM.MaxLeaves = 10
	baseCfg.ExtraTrees.Estimators = 0
	baseCfg.EarlyStoppingPatience = 3
	baseCfg.ValidationX = valX
	baseCfg.ValidationY = valY

	cbSub, lgbSub, _, _ := resolveEnsembleSubConfigs(baseCfg, sharedVal)
	if cbSub.ValidationData.NumSamples != len(valX) || len(cbSub.ValidationData.Binned.Bins) != 0 || len(cbSub.ValidationX) != 0 {
		t.Fatalf("unexpected cbSub validation propagation: samples=%d bins=%d rawX=%d",
			cbSub.ValidationData.NumSamples, len(cbSub.ValidationData.Binned.Bins), len(cbSub.ValidationX))
	}
	if lgbSub.ValidationData.NumSamples != len(valX) || len(lgbSub.ValidationData.Binned.Bins) != 0 || len(lgbSub.ValidationX) != 0 {
		t.Fatalf("unexpected lgbSub validation propagation: samples=%d bins=%d rawX=%d",
			lgbSub.ValidationData.NumSamples, len(lgbSub.ValidationData.Binned.Bins), len(lgbSub.ValidationX))
	}

	// 3. Exact parity between ValidationX/Y and pre-converted ValidationData under early stopping.
	mFromRaw := TrainEnsembleColumnar(trainData, baseCfg)
	cfgFromCol := baseCfg
	cfgFromCol.ValidationX = nil
	cfgFromCol.ValidationY = nil
	cfgFromCol.ValidationData = ToColumnar(valX, valY, nil)
	mFromCol := TrainEnsembleColumnar(trainData, cfgFromCol)
	if mFromRaw.BaseValue != mFromCol.BaseValue || !reflect.DeepEqual(mFromRaw.Trees, mFromCol.Trees) {
		t.Fatalf("unbinned ValidationX/Y early-stopped model diverged from binned ValidationData")
	}

	// 4. Fail-fast panics on malformed validation lengths, feature counts, and truncated Features.
	mustPanic := func(name string, fn func()) {
		t.Helper()
		defer func() {
			if r := recover(); r == nil {
				t.Errorf("%s: expected panic, got none", name)
			}
		}()
		fn()
	}

	badValXLen := baseCfg
	badValXLen.ValidationY = valY[:len(valY)-1]
	mustPanic("top-level len(ValidationX)!=len(ValidationY)", func() {
		TrainEnsembleColumnar(trainData, badValXLen)
	})

	badValWLen := baseCfg
	badValWLen.ValidationW = make([]float64, len(valY)-1)
	mustPanic("top-level len(ValidationW)!=len(ValidationY)", func() {
		TrainEnsembleColumnar(trainData, badValWLen)
	})

	wrongFeatX, wrongFeatY := makeXY(10, 3)
	badValXFeats := baseCfg
	badValXFeats.ValidationX = wrongFeatX
	badValXFeats.ValidationY = wrongFeatY
	mustPanic("top-level ValidationX feature count mismatch", func() {
		TrainEnsembleColumnar(trainData, badValXFeats)
	})

	raggedValX := append([]FeatureVector(nil), valX...)
	raggedValX[1] = FeatureVector{Values: []float64{1.0, 2.0}}
	badRagged := baseCfg
	badRagged.ValidationX = raggedValX
	mustPanic("top-level ragged ValidationX", func() {
		TrainEnsembleColumnar(trainData, badRagged)
	})

	badColFeats := baseCfg
	badColFeats.ValidationX = nil
	badColFeats.ValidationY = nil
	badColFeats.ValidationData = toColumnarUnbinned(wrongFeatX, wrongFeatY, nil)
	mustPanic("top-level ValidationData NumFeatures mismatch", func() {
		TrainEnsembleColumnar(trainData, badColFeats)
	})

	truncVal := toColumnarUnbinned(valX, valY, nil)
	truncVal.Features = truncVal.Features[:len(truncVal.Features)-1]
	badTrunc := baseCfg
	badTrunc.ValidationX = nil
	badTrunc.ValidationY = nil
	badTrunc.ValidationData = truncVal
	mustPanic("top-level truncated ValidationData.Features", func() {
		TrainEnsembleColumnar(trainData, badTrunc)
	})

	nestedBadCB := DefaultEnsembleConfig()
	nestedBadCB.CatBoost.Iterations = 5
	nestedBadCB.LightGBM.Estimators = 0
	nestedBadCB.ExtraTrees.Estimators = 0
	nestedBadCB.CatBoost.ValidationData = truncVal
	mustPanic("nested CatBoost truncated ValidationData.Features", func() {
		TrainEnsembleColumnar(trainData, nestedBadCB)
	})

	nestedBadLGB := DefaultEnsembleConfig()
	nestedBadLGB.CatBoost.Iterations = 0
	nestedBadLGB.LightGBM.Estimators = 5
	nestedBadLGB.ExtraTrees.Estimators = 0
	nestedBadLGB.LightGBM.ValidationX = wrongFeatX
	nestedBadLGB.LightGBM.ValidationY = wrongFeatY
	mustPanic("nested LightGBM ValidationX feature mismatch", func() {
		TrainEnsembleColumnar(trainData, nestedBadLGB)
	})

	mustPanic("direct TrainSymmetricGBDTColumnar truncated ValidationData", func() {
		p := DefaultEnsembleConfig().CatBoost
		p.Iterations = 5
		p.ValidationData = truncVal
		TrainSymmetricGBDTColumnar(trainData, p)
	})

	mustPanic("direct TrainLeafwiseGBDTColumnar ValidationX length mismatch", func() {
		p := DefaultEnsembleConfig().LightGBM
		p.Estimators = 5
		p.ValidationX = valX
		p.ValidationY = valY[:1]
		TrainLeafwiseGBDTColumnar(trainData, p)
	})
}
