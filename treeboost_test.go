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
	"os"
	"path/filepath"
	"testing"
)

func TestNode_IsLeaf(t *testing.T) {
	leaf := Node{NodeID: 1, SplitFeature: -1, LeafValue: 42.0}
	if !leaf.IsLeaf() {
		t.Errorf("Expected node with SplitFeature == -1 to be leaf")
	}

	splitNode := Node{NodeID: 0, SplitFeature: 0, SplitValue: 10.0, LeftChild: 1, RightChild: 2}
	if splitNode.IsLeaf() {
		t.Errorf("Expected node with SplitFeature >= 0 to not be leaf")
	}
}

func TestEvaluateTree(t *testing.T) {
	nodes := []Node{
		{NodeID: 0, SplitFeature: 0, SplitValue: 5.0, LeftChild: 1, RightChild: 2},
		{NodeID: 1, SplitFeature: -1, LeafValue: 10.0},
		{NodeID: 2, SplitFeature: -1, LeafValue: 20.0},
	}

	resLeft := EvaluateTree(nodes, FeatureVector{Values: []float64{3.0}})
	if resLeft != 10.0 {
		t.Errorf("Expected left leaf value 10.0, got %f", resLeft)
	}

	resRight := EvaluateTree(nodes, FeatureVector{Values: []float64{7.0}})
	if resRight != 20.0 {
		t.Errorf("Expected right leaf value 20.0, got %f", resRight)
	}
}

func TestComputeSampleWeights(t *testing.T) {
	Y := []float64{10.0, 10.0, 10.0, 100.0} // Mean is 32.5
	weights := ComputeSampleWeights(Y)

	if len(weights) != len(Y) {
		t.Fatalf("Expected weights length %d, got %d", len(Y), len(weights))
	}

	// For y = 100, diff = 67.5 => 5 * log10(77.5) - 4 ~= 5 * 1.889 - 4 = 5.44 => rounded to 5
	// Outlier should receive higher weight than mean samples
	if weights[3] <= weights[0] {
		t.Errorf("Expected outlier sample weight (%f) to be strictly greater than normal sample weight (%f)", weights[3], weights[0])
	}
}

func TestTrainSymmetricGBDT(t *testing.T) {
	// Synthetic dataset: Y = 2 * X0
	X := []FeatureVector{
		{Values: []float64{1.0}},
		{Values: []float64{2.0}},
		{Values: []float64{3.0}},
		{Values: []float64{4.0}},
		{Values: []float64{5.0}},
	}
	Y := []float64{2.0, 4.0, 6.0, 8.0, 10.0}
	W := []float64{1.0, 1.0, 1.0, 1.0, 1.0}

	params := CatBoostParams{
		Depth:        2,
		Iterations:   50,
		LearningRate: 0.1,
		L2LeafReg:    1.0,
	}

	trees, baseVal := TrainSymmetricGBDT(X, Y, W, params)
	if len(trees) != 50 {
		t.Fatalf("Expected 50 trees, got %d", len(trees))
	}

	model := &Model{
		BaseValue:    baseVal,
		Trees:        trees,
		LearningRate: 0.1,
	}

	pred := model.Predict([]float64{3.0})
	if math.Abs(pred-6.0) > 1.0 {
		t.Errorf("Expected prediction near 6.0 for X0=3.0, got %f", pred)
	}
}

func TestTrainLeafwiseGBDT(t *testing.T) {
	X := []FeatureVector{
		{Values: []float64{10.0}},
		{Values: []float64{20.0}},
		{Values: []float64{30.0}},
		{Values: []float64{40.0}},
	}
	Y := []float64{1.0, 2.0, 3.0, 4.0}
	W := []float64{1.0, 1.0, 1.0, 1.0}

	params := LightGBMParams{
		MaxDepth:        3,
		MaxLeaves:       8,
		MinChildSamples: 1,
		Estimators:      40,
		LearningRate:    0.1,
	}

	trees, baseVal := TrainLeafwiseGBDT(X, Y, W, params)
	if len(trees) != 40 {
		t.Fatalf("Expected 40 trees, got %d", len(trees))
	}

	model := &Model{
		BaseValue:    baseVal,
		Trees:        trees,
		LearningRate: 0.1,
	}

	pred := model.Predict([]float64{20.0})
	if math.Abs(pred-2.0) > 1.0 {
		t.Errorf("Expected prediction near 2.0 for X0=20.0, got %f", pred)
	}
}

func TestTrainExtraTrees(t *testing.T) {
	X := []FeatureVector{
		{Values: []float64{0.0, 1.0}},
		{Values: []float64{1.0, 0.0}},
		{Values: []float64{2.0, 2.0}},
	}
	Y := []float64{10.0, 20.0, 30.0}
	W := []float64{1.0, 1.0, 1.0}

	params := ExtraTreesParams{
		Estimators:     20,
		MinSamplesLeaf: 1,
		MaxFeatures:    1.0,
	}

	trees := TrainExtraTrees(X, Y, W, params)
	if len(trees) != 20 {
		t.Fatalf("Expected 20 extra trees, got %d", len(trees))
	}
}

func TestTrainEnsemble(t *testing.T) {
	X := []FeatureVector{
		{Values: []float64{1.0, 10.0}},
		{Values: []float64{2.0, 20.0}},
		{Values: []float64{3.0, 30.0}},
		{Values: []float64{4.0, 40.0}},
		{Values: []float64{5.0, 50.0}},
	}
	Y := []float64{15.0, 25.0, 35.0, 45.0, 55.0}

	config := EnsembleConfig{
		CatBoostWeight:   0.4,
		LightGBMWeight:   0.4,
		ExtraTreesWeight: 0.2,
		CatBoost: CatBoostParams{
			Depth:        3,
			Iterations:   30,
			LearningRate: 0.1,
			L2LeafReg:    1.0,
		},
		LightGBM: LightGBMParams{
			MaxDepth:        3,
			MaxLeaves:       8,
			MinChildSamples: 1,
			Estimators:      30,
			LearningRate:    0.1,
		},
		ExtraTrees: ExtraTreesParams{
			Estimators:     20,
			MinSamplesLeaf: 1,
			MaxFeatures:    1.0,
		},
	}

	model := TrainEnsemble(X, Y, config)
	if model == nil {
		t.Fatalf("Expected non-nil model from TrainEnsemble")
	}

	pred := model.Predict([]float64{3.0, 30.0})
	if math.IsNaN(pred) || math.IsInf(pred, 0) {
		t.Errorf("Prediction returned invalid float value: %f", pred)
	}
}

func TestSaveAndLoadModel(t *testing.T) {
	model := &Model{
		BaseValue:    12.34,
		LearningRate: 0.05,
		Trees: []Tree{
			{
				Nodes: []Node{
					{NodeID: 0, SplitFeature: 0, SplitValue: 2.5, LeftChild: 1, RightChild: 2},
					{NodeID: 1, SplitFeature: -1, LeafValue: 1.0},
					{NodeID: 2, SplitFeature: -1, LeafValue: 5.0},
				},
			},
		},
		MAE:      0.12,
		RMSE:     0.25,
		RSquared: 0.98,
	}

	tmpDir := t.TempDir()
	path := filepath.Join(tmpDir, "model.json")

	if err := model.SaveModel(path); err != nil {
		t.Fatalf("SaveModel failed: %v", err)
	}

	if _, err := os.Stat(path); os.IsNotExist(err) {
		t.Fatalf("Model file was not created at %s", path)
	}

	loaded, err := LoadModel(path)
	if err != nil {
		t.Fatalf("LoadModel failed: %v", err)
	}

	if loaded.BaseValue != model.BaseValue {
		t.Errorf("Expected BaseValue %f, got %f", model.BaseValue, loaded.BaseValue)
	}

	if len(loaded.Trees) != len(model.Trees) {
		t.Fatalf("Expected %d trees, got %d", len(model.Trees), len(loaded.Trees))
	}

	if loaded.Predict([]float64{1.0}) != model.Predict([]float64{1.0}) {
		t.Errorf("Loaded model prediction mismatch")
	}
}

func TestEdgeCases(t *testing.T) {
	// Nil model prediction
	var nilModel *Model
	if nilModel.Predict([]float64{1.0, 2.0}) != 0.0 {
		t.Errorf("Expected 0.0 prediction for nil model")
	}

	// Empty dataset for sample weights
	if weights := ComputeSampleWeights(nil); weights != nil {
		t.Errorf("Expected nil sample weights for empty input slice")
	}

	// EvaluateTree out-of-bounds node index handling
	badNodes := []Node{
		{NodeID: 0, SplitFeature: 0, SplitValue: 10.0, LeftChild: 99, RightChild: 100},
	}
	if val := EvaluateTree(badNodes, FeatureVector{Values: []float64{5.0}}); val != 0.0 {
		t.Errorf("Expected 0.0 for invalid child index traversal")
	}
}

func TestScaleTreeLeaves(t *testing.T) {
	tree := Tree{
		Nodes: []Node{
			{NodeID: 0, SplitFeature: 0, SplitValue: 5.0, LeftChild: 1, RightChild: 2},
			{NodeID: 1, SplitFeature: -1, LeafValue: 10.0},
			{NodeID: 2, SplitFeature: -1, LeafValue: 20.0},
		},
	}

	scaled := ScaleTreeLeaves(tree, 0.5)

	if scaled.Nodes[0].SplitFeature != 0 {
		t.Errorf("Expected root split feature to remain unchanged")
	}
	if scaled.Nodes[1].LeafValue != 5.0 {
		t.Errorf("Expected scaled leaf 1 value 5.0, got %f", scaled.Nodes[1].LeafValue)
	}
	if scaled.Nodes[2].LeafValue != 10.0 {
		t.Errorf("Expected scaled leaf 2 value 10.0, got %f", scaled.Nodes[2].LeafValue)
	}
}

func TestModelPredictOptions(t *testing.T) {
	// LearningRate == 0.0 defaults to 1.0
	modelZeroLR := &Model{
		BaseValue:    5.0,
		LearningRate: 0.0,
		Trees: []Tree{
			{
				Nodes: []Node{
					{NodeID: 0, SplitFeature: -1, LeafValue: 3.0},
				},
			},
			{
				Nodes: nil, // empty tree should be skipped
			},
		},
	}

	pred := modelZeroLR.Predict([]float64{1.0})
	if pred != 8.0 {
		t.Errorf("Expected prediction 8.0 (5.0 + 1.0 * 3.0), got %f", pred)
	}
}

func TestLoadModelErrors(t *testing.T) {
	// Non-existent file
	if _, err := LoadModel("/invalid/path/to/nonexistent_model.json"); err == nil {
		t.Errorf("Expected error for non-existent model file")
	}

	// Invalid JSON format
	tmpDir := t.TempDir()
	invalidPath := filepath.Join(tmpDir, "bad.json")
	if err := os.WriteFile(invalidPath, []byte("{invalid json"), 0644); err != nil {
		t.Fatalf("Failed to write temp file: %v", err)
	}

	if _, err := LoadModel(invalidPath); err == nil {
		t.Errorf("Expected unmarshal error for corrupt JSON file")
	}
}

func TestDefaultEnsembleConfigValues(t *testing.T) {
	cfg := DefaultEnsembleConfig()
	if cfg.CatBoostWeight <= 0 || cfg.LightGBMWeight <= 0 || cfg.ExtraTreesWeight <= 0 {
		t.Errorf("Default ensemble weights must be positive")
	}
	if cfg.CatBoost.Iterations != 500 || cfg.LightGBM.Estimators != 500 || cfg.ExtraTrees.Estimators != 700 {
		t.Errorf("Default estimators count mismatch")
	}
}

func BenchmarkGBDTTrainEnsemble(b *testing.B) {
	// Generate 500 synthetic samples with 10 features
	nSamples := 500
	nFeatures := 10
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)
	for i := 0; i < nSamples; i++ {
		vals := make([]float64, nFeatures)
		for f := 0; f < nFeatures; f++ {
			vals[f] = float64((i*37 + f*13) % 100)
		}
		X[i] = FeatureVector{Values: vals}
		Y[i] = vals[0]*2.0 + vals[1]*0.5
	}

	config := DefaultEnsembleConfig()

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		model := TrainEnsemble(X, Y, config)
		if model == nil {
			b.Fatal("TrainEnsemble returned nil")
		}
	}
}

func BenchmarkGBDTPredict(b *testing.B) {
	nSamples := 500
	nFeatures := 10
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)
	for i := 0; i < nSamples; i++ {
		vals := make([]float64, nFeatures)
		for f := 0; f < nFeatures; f++ {
			vals[f] = float64((i*37 + f*13) % 100)
		}
		X[i] = FeatureVector{Values: vals}
		Y[i] = vals[0]*2.0 + vals[1]*0.5
	}
	config := DefaultEnsembleConfig()
	config.CatBoost.Iterations = 50
	config.LightGBM.Estimators = 50
	config.ExtraTrees.Estimators = 50
	model := TrainEnsemble(X, Y, config)

	testFeatures := []float64{10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0}

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = model.Predict(testFeatures)
	}
}

func TestContiguousWeightedSum_Parity(t *testing.T) {
	testSizes := []int{0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 256, 1024}
	for _, n := range testSizes {
		W := make([]float64, n)
		Y := make([]float64, n)
		for i := 0; i < n; i++ {
			W[i] = float64(i+1)*0.25 + 0.1
			Y[i] = float64((i*23)%47) - 20.0
		}

		sumWScalar, sumWYScalar := computeWeightedSumContiguousScalar(W, Y)
		sumWDisp, sumWYDisp := computeWeightedSumContiguous(W, Y)

		if math.Abs(sumWScalar-sumWDisp) > 1e-5 {
			t.Errorf("size %d sumW mismatch: scalar %f, dispatch %f", n, sumWScalar, sumWDisp)
		}
		if math.Abs(sumWYScalar-sumWYDisp) > 1e-5 {
			t.Errorf("size %d sumWY mismatch: scalar %f, dispatch %f", n, sumWYScalar, sumWYDisp)
		}

		if hostHasAVX2 && n >= 8 {
			sumWAVX2, sumWYAVX2 := computeWeightedSumContiguousAVX2(W, Y)
			if math.Abs(sumWScalar-sumWAVX2) > 1e-5 {
				t.Errorf("size %d sumW mismatch: scalar %f, AVX2 %f", n, sumWScalar, sumWAVX2)
			}
			if math.Abs(sumWYScalar-sumWYAVX2) > 1e-5 {
				t.Errorf("size %d sumWY mismatch: scalar %f, AVX2 %f", n, sumWYScalar, sumWYAVX2)
			}
		}

		if hostHasAVX512 {
			sumWAVX512, sumWYAVX512 := computeWeightedSumContiguousAVX512(W, Y)
			if math.Abs(sumWScalar-sumWAVX512) > 1e-5 {
				t.Errorf("size %d sumW mismatch: scalar %f, AVX-512 %f", n, sumWScalar, sumWAVX512)
			}
			if math.Abs(sumWYScalar-sumWYAVX512) > 1e-5 {
				t.Errorf("size %d sumWY mismatch: scalar %f, AVX-512 %f", n, sumWYScalar, sumWYAVX512)
			}
		}
	}
}

func TestCPUFeatureDetection(t *testing.T) {
	// Verify CPU feature detection values without panics or unexpected states
	t.Logf("CPU Feature Detection -> AVX2: %v, AVX-512: %v, mode: %d", hostHasAVX2, hostHasAVX512, hostSIMDMode)
}

func TestSimulatedCPUEnvironments(t *testing.T) {
	t.Parallel()

	testCases := []struct {
		name string
		mode simdMode
	}{
		{"AVX512_Enabled", simdAVX512},
		{"AVX2_Only", simdAVX2},
		{"Scalar_Only", simdScalar},
	}

	testSizes := []int{0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 256, 1024}

	for _, tc := range testCases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if tc.mode == simdAVX512 && !hostHasAVX512 {
				t.Skip("Host does not support AVX-512")
			}
			if tc.mode == simdAVX2 && !hostHasAVX2 {
				t.Skip("Host does not support AVX2")
			}

			// 1. Check Contiguous Weighted Sum via stateless mode seam
			for _, n := range testSizes {
				W := make([]float64, n)
				Y := make([]float64, n)
				for i := 0; i < n; i++ {
					W[i] = float64(i+1)*0.25 + 0.1
					Y[i] = float64((i*23)%47) - 20.0
				}
				sumWScalar, sumWYScalar := computeWeightedSumContiguousScalar(W, Y)
				sumWDisp, sumWYDisp := computeWeightedSumContiguousWithMode(W, Y, tc.mode)
				if math.Abs(sumWScalar-sumWDisp) > 1e-5 || math.Abs(sumWYScalar-sumWYDisp) > 1e-5 {
					t.Fatalf("[%s] Size %d contiguous mismatch: scalar=(%f, %f), disp=(%f, %f)",
						tc.name, n, sumWScalar, sumWYScalar, sumWDisp, sumWYDisp)
				}
			}

			// 2. Check Full Ensemble Training on host mode
			X := []FeatureVector{
				{Values: []float64{1.0, 10.0}},
				{Values: []float64{2.0, 20.0}},
				{Values: []float64{3.0, 30.0}},
				{Values: []float64{4.0, 40.0}},
				{Values: []float64{5.0, 50.0}},
			}
			Y := []float64{15.0, 25.0, 35.0, 45.0, 55.0}
			config := DefaultEnsembleConfig()
			config.CatBoost.Iterations = 20
			config.LightGBM.Estimators = 20
			config.ExtraTrees.Estimators = 20
			model := TrainEnsemble(X, Y, config)
			if model == nil {
				t.Fatalf("[%s] TrainEnsemble returned nil", tc.name)
			}
			pred := model.Predict([]float64{3.0, 30.0})
			if math.IsNaN(pred) || math.IsInf(pred, 0) || math.Abs(pred-35.0) > 5.0 {
				t.Errorf("[%s] Unexpected prediction: %f", tc.name, pred)
			}
		})
	}
}

func BenchmarkWeightedSumContiguous(b *testing.B) {
	n := 1024
	W := make([]float64, n)
	Y := make([]float64, n)
	for i := 0; i < n; i++ {
		W[i] = float64(i+1) * 0.5
		Y[i] = float64((i*17)%31) - 15.0
	}

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_, _ = computeWeightedSumContiguous(W, Y)
	}
}

func BenchmarkWeightedSumContiguousAVX512(b *testing.B) {
	if !hostHasAVX512 {
		b.Skip("AVX-512 is not supported on this host")
	}
	n := 1024
	W := make([]float64, n)
	Y := make([]float64, n)
	for i := 0; i < n; i++ {
		W[i] = float64(i+1) * 0.5
		Y[i] = float64((i*17)%31) - 15.0
	}

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_, _ = computeWeightedSumContiguousAVX512(W, Y)
	}
}

func BenchmarkWeightedSumContiguousAVX2(b *testing.B) {
	if !hostHasAVX2 {
		b.Skip("AVX2 is not supported on this host")
	}
	n := 1024
	W := make([]float64, n)
	Y := make([]float64, n)
	for i := 0; i < n; i++ {
		W[i] = float64(i+1) * 0.5
		Y[i] = float64((i*17)%31) - 15.0
	}

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_, _ = computeWeightedSumContiguousAVX2(W, Y)
	}
}

func BenchmarkWeightedSumContiguousScalar(b *testing.B) {
	n := 1024
	W := make([]float64, n)
	Y := make([]float64, n)
	for i := 0; i < n; i++ {
		W[i] = float64(i+1) * 0.5
		Y[i] = float64((i*17)%31) - 15.0
	}

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_, _ = computeWeightedSumContiguousScalar(W, Y)
	}
}

func TestContiguousWeightedSum_EdgeCasesAndMismatchedLengths(t *testing.T) {
	checkPair := func(label string, W, Y []float64, relTol, absTol float64) {
		t.Helper()
		wantW, wantWY := computeWeightedSumContiguousScalar(W, Y)
		var sumAbsW, sumAbsWY float64
		n := len(W)
		if len(Y) < n {
			n = len(Y)
		}
		for i := 0; i < n; i++ {
			sumAbsW += math.Abs(W[i])
			sumAbsWY += math.Abs(W[i] * Y[i])
		}
		scaleW := math.Max(sumAbsW, 1.0)
		scaleWY := math.Max(sumAbsWY, 1.0)

		assertClose := func(kernel string, gotW, gotWY float64) {
			t.Helper()
			if math.IsNaN(gotW) != math.IsNaN(wantW) || math.IsNaN(gotWY) != math.IsNaN(wantWY) {
				t.Fatalf("%s [%s]: NaN mismatch got=(%v,%v) want=(%v,%v)", label, kernel, gotW, gotWY, wantW, wantWY)
			}
			if !math.IsNaN(wantW) {
				if diff := math.Abs(gotW - wantW); diff > absTol && diff/scaleW > relTol {
					t.Fatalf("%s [%s]: sumW mismatch got=%e want=%e diff=%e", label, kernel, gotW, wantW, diff)
				}
			}
			if !math.IsNaN(wantWY) {
				if diff := math.Abs(gotWY - wantWY); diff > absTol && diff/scaleWY > relTol {
					t.Fatalf("%s [%s]: sumWY mismatch got=%e want=%e diff=%e", label, kernel, gotWY, wantWY, diff)
				}
			}
		}

		gotW, gotWY := computeWeightedSumContiguous(W, Y)
		assertClose("dispatch", gotW, gotWY)
		if hostHasAVX2 {
			gotW2, gotWY2 := computeWeightedSumContiguousAVX2(W, Y)
			assertClose("AVX2", gotW2, gotWY2)
		}
		if hostHasAVX512 {
			gotW512, gotWY512 := computeWeightedSumContiguousAVX512(W, Y)
			assertClose("AVX512", gotW512, gotWY512)
		}
	}

	// 1. Exhaustive tail lengths 0..65.
	for n := 0; n <= 65; n++ {
		W := make([]float64, n)
		Y := make([]float64, n)
		for i := 0; i < n; i++ {
			W[i] = float64(i+1)*0.125 + 0.0625
			Y[i] = float64((i*29)%53) - 26.5
		}
		checkPair("tail_exact", W, Y, 1e-12, 1e-12)
	}

	// 2. Mismatched lengths: len(W) < len(Y) and len(W) > len(Y), including 0-length partners.
	mismatchPairs := [][2]int{
		{0, 17}, {17, 0}, {1, 25}, {25, 1}, {7, 32}, {32, 7},
		{8, 19}, {19, 8}, {13, 40}, {40, 13}, {16, 33}, {33, 16}, {65, 29}, {29, 65},
	}
	for _, p := range mismatchPairs {
		W := make([]float64, p[0])
		Y := make([]float64, p[1])
		for i := range W {
			W[i] = float64(i+1) * 0.5
		}
		for i := range Y {
			Y[i] = float64(i)*1.25 - 7.0
		}
		// Place poison values beyond min(len(W), len(Y)) to catch any over-read.
		minLen := p[0]
		if p[1] < minLen {
			minLen = p[1]
		}
		for i := minLen; i < len(W); i++ {
			W[i] = math.NaN()
		}
		for i := minLen; i < len(Y); i++ {
			Y[i] = math.NaN()
		}
		checkPair("mismatch", W, Y, 1e-12, 1e-12)
	}

	// 3. Negative zero (-0.0) weights and targets.
	negZero := math.Copysign(0, -1)
	WZero := make([]float64, 33)
	YZero := make([]float64, 33)
	for i := range WZero {
		WZero[i] = negZero
		YZero[i] = negZero
	}
	checkPair("neg_zero", WZero, YZero, 0, 0)

	// 4. Subnormals.
	WSub := make([]float64, 37)
	YSub := make([]float64, 37)
	for i := range WSub {
		WSub[i] = math.SmallestNonzeroFloat64 * float64(i+1)
		YSub[i] = 1.0 + float64(i%5)*1e-310
	}
	checkPair("subnormals", WSub, YSub, 1e-12, 1e-300)

	// 5. Large cancellations.
	WCancel := make([]float64, 41)
	YCancel := make([]float64, 41)
	for i := range WCancel {
		WCancel[i] = 1.0
		if i%2 == 0 {
			YCancel[i] = 1e12 + float64(i)*0.25
		} else {
			YCancel[i] = -1e12 + float64(i)*0.25
		}
	}
	checkPair("large_cancellations", WCancel, YCancel, 1e-10, 1e-3)
}

func TestLeafwiseRootSum_SIMDMatchesScalar(t *testing.T) {
	t.Parallel()

	const nSamples = 256
	const nFeatures = 6
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)
	W := make([]float64, nSamples)
	for i := 0; i < nSamples; i++ {
		vals := make([]float64, nFeatures)
		for f := 0; f < nFeatures; f++ {
			vals[f] = float64((i*17+f*11)%41) * 0.25
		}
		X[i] = FeatureVector{Values: vals}
		Y[i] = 3.0*vals[0] - 2.0*vals[1] + 0.5*vals[2] + float64(i%7)*0.25
		W[i] = 0.5 + float64(i%5)*0.25
	}
	data := ToColumnar(X, Y, W)

	// 1. Verify computeWeightedSumContiguousWithMode exact parity across all host-supported modes.
	scalarW, scalarWY := computeWeightedSumContiguousScalar(data.Weights, data.Targets)
	modes := []struct {
		name      string
		mode      simdMode
		supported bool
	}{
		{"scalar", simdScalar, true},
		{"avx2", simdAVX2, hostHasAVX2},
		{"avx512", simdAVX512, hostHasAVX512},
	}
	for _, m := range modes {
		if !m.supported {
			continue
		}
		gotW, gotWY := computeWeightedSumContiguousWithMode(data.Weights, data.Targets, m.mode)
		if math.Abs(gotW-scalarW) > 1e-11 || math.Abs(gotWY-scalarWY) > 1e-11 {
			t.Fatalf("mode %s mismatch: got=(%v, %v) scalar=(%v, %v)", m.name, gotW, gotWY, scalarW, scalarWY)
		}
	}

	// 2. Verify buildLeafwiseTree root sum matches computeWeightedSumContiguousScalar without mutating globals.
	ws := acquireWorkspace(data.NumSamples, data.NumFeatures)
	defer releaseWorkspace(ws)
	ctx := treeBuildContext{
		ws:              ws,
		data:            data,
		lambda:          0.0,
		maxLeaf:         1e6,
		colsampleByNode: 1.0,
	}
	rootOnlyNodes := buildLeafwiseTree(&ctx, 0, 1, 1)
	if len(rootOnlyNodes) != 1 {
		t.Fatalf("expected 1 root node, got %d", len(rootOnlyNodes))
	}
	expectedRootMean := scalarWY / scalarW
	if math.Abs(rootOnlyNodes[0].LeafValue-expectedRootMean) > 1e-11 {
		t.Fatalf("buildLeafwiseTree root leaf mismatch: got=%v want=%v", rootOnlyNodes[0].LeafValue, expectedRootMean)
	}

	// 3. Verify full TrainLeafwiseGBDTColumnar produces finite trees with baseValue matching scalar root mean.
	params := LightGBMParams{
		MaxDepth:        5,
		MaxLeaves:       16,
		MinChildSamples: 5,
		Estimators:      20,
		LearningRate:    0.1,
		L2LeafReg:       1.0,
	}
	trees, baseValue := TrainLeafwiseGBDTColumnar(data, params)
	if math.Abs(baseValue-expectedRootMean) > 1e-11 {
		t.Fatalf("baseValue mismatch: got=%v want=%v", baseValue, expectedRootMean)
	}
	if len(trees) != params.Estimators {
		t.Fatalf("tree count mismatch: got=%d want=%d", len(trees), params.Estimators)
	}
}

func TestInPlacePartitioning(t *testing.T) {
	features := []float64{10.0, 50.0, 20.0, 80.0, 30.0, 90.0, 40.0}
	sampleIdxs := []int{0, 1, 2, 3, 4, 5, 6}

	splitVal := 45.0
	mid := partitionSamplesInPlace(sampleIdxs, 0, len(sampleIdxs), features, 0, splitVal)

	for i := 0; i < mid; i++ {
		val := features[sampleIdxs[i]]
		if val >= splitVal {
			t.Errorf("Left partition index %d value %f >= splitVal %f", sampleIdxs[i], val, splitVal)
		}
	}
	for i := mid; i < len(sampleIdxs); i++ {
		val := features[sampleIdxs[i]]
		if val < splitVal {
			t.Errorf("Right partition index %d value %f < splitVal %f", sampleIdxs[i], val, splitVal)
		}
	}
}

func TestPredictBatch_Parity(t *testing.T) {
	nSamples := 64
	nFeatures := 10
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)
	var flatFeatures []float64

	for i := 0; i < nSamples; i++ {
		vals := make([]float64, nFeatures)
		for f := 0; f < nFeatures; f++ {
			vals[f] = float64((i*19 + f*7) % 50)
		}
		X[i] = FeatureVector{Values: vals}
		Y[i] = vals[0]*1.5 + vals[1]*0.8
		flatFeatures = append(flatFeatures, vals...)
	}

	config := DefaultEnsembleConfig()
	config.CatBoost.Iterations = 20
	config.LightGBM.Estimators = 20
	config.ExtraTrees.Estimators = 20
	model := TrainEnsemble(X, Y, config)

	batchPreds := model.PredictBatch(flatFeatures, nSamples)
	if len(batchPreds) != nSamples {
		t.Fatalf("Expected %d batch predictions, got %d", nSamples, len(batchPreds))
	}

	for i := 0; i < nSamples; i++ {
		singlePred := model.Predict(X[i].Values)
		if math.Abs(batchPreds[i]-singlePred) > 1e-6 {
			t.Errorf("Sample %d prediction mismatch: single %f, batch %f", i, singlePred, batchPreds[i])
		}
	}
}

func BenchmarkPredictBatch(b *testing.B) {
	nSamples := 64
	nFeatures := 10
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)
	var flatFeatures []float64

	for i := 0; i < nSamples; i++ {
		vals := make([]float64, nFeatures)
		for f := 0; f < nFeatures; f++ {
			vals[f] = float64((i*19 + f*7) % 50)
		}
		X[i] = FeatureVector{Values: vals}
		Y[i] = vals[0]*1.5 + vals[1]*0.8
		flatFeatures = append(flatFeatures, vals...)
	}

	config := DefaultEnsembleConfig()
	config.CatBoost.Iterations = 50
	config.LightGBM.Estimators = 50
	config.ExtraTrees.Estimators = 50
	model := TrainEnsemble(X, Y, config)

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = model.PredictBatch(flatFeatures, nSamples)
	}
}

func TestHistogramQuantizationAndSplit(t *testing.T) {
	nSamples := 100
	nFeatures := 4
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)
	W := make([]float64, nSamples)

	for i := 0; i < nSamples; i++ {
		vals := []float64{float64(i), float64(100 - i), float64(i % 10), float64(i * 2)}
		X[i] = FeatureVector{Values: vals}
		if i < 50 {
			Y[i] = 10.0
		} else {
			Y[i] = 100.0
		}
		W[i] = 1.0
	}

	cd := ToColumnar(X, Y, W)
	if cd.Binned.NumSamples != nSamples || cd.Binned.NumFeatures != nFeatures {
		t.Fatalf("Expected BinnedDataset samples=%d, features=%d, got samples=%d, features=%d",
			nSamples, nFeatures, cd.Binned.NumSamples, cd.Binned.NumFeatures)
	}

	var hist FeatureHistogram
	indices := make([]int, nSamples)
	for i := 0; i < nSamples; i++ {
		indices[i] = i
	}

	BuildHistogram(cd.Binned.Bins, 0, cd.Weights, cd.Targets, indices, &hist)
	splitVal, _, ok := FindBestHistogramSplit(&hist, cd.Binned.BinBoundaries[0], 100.0, 5500.0)
	if !ok {
		t.Fatalf("Expected valid histogram split for feature 0")
	}
	if splitVal < 40.0 || splitVal > 60.0 {
		t.Errorf("Expected split threshold around 49-50, got %f", splitVal)
	}
}

// TestNonlinearFunctionApproximation tests GBDT ensemble fitting on non-linear multi-variable functions.
func TestNonlinearFunctionApproximation(t *testing.T) {
	t.Parallel()
	nSamples := 300
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)

	for i := 0; i < nSamples; i++ {
		x0 := (float64(i) / float64(nSamples)) * 4.0 * math.Pi // 0 to 4pi
		x1 := float64(i%20) / 5.0                              // 0 to 4
		X[i] = FeatureVector{Values: []float64{x0, x1}}
		Y[i] = math.Sin(x0) + x1*x1
	}

	config := DefaultEnsembleConfig()
	config.CatBoost.Iterations = 150
	config.LightGBM.Estimators = 150
	config.ExtraTrees.Estimators = 150

	model := TrainEnsemble(X, Y, config)
	if model == nil {
		t.Fatalf("TrainEnsemble returned nil model")
	}

	if model.RSquared < 0.85 {
		t.Errorf("Expected R^2 >= 0.85 for non-linear fit, got %f (MAE: %f, RMSE: %f)",
			model.RSquared, model.MAE, model.RMSE)
	}

	// Test prediction on unseen test sample
	testPoint := []float64{math.Pi / 2.0, 2.0} // sin(pi/2) + 2^2 = 1 + 4 = 5
	pred := model.Predict(testPoint)
	if math.Abs(pred-5.0) > 1.5 {
		t.Errorf("Expected prediction near 5.0 for sin(pi/2)+4, got %f", pred)
	}
}

// TestConcurrentPredictions verifies that trained Model is thread-safe for concurrent read access.
func TestConcurrentPredictions(t *testing.T) {
	nSamples := 100
	nFeatures := 5
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)

	for i := 0; i < nSamples; i++ {
		vals := make([]float64, nFeatures)
		for f := 0; f < nFeatures; f++ {
			vals[f] = float64((i*11 + f*7) % 50)
		}
		X[i] = FeatureVector{Values: vals}
		Y[i] = vals[0] + vals[1]*2.0
	}

	config := DefaultEnsembleConfig()
	config.CatBoost.Iterations = 30
	config.LightGBM.Estimators = 30
	config.ExtraTrees.Estimators = 30
	model := TrainEnsemble(X, Y, config)

	const numGoroutines = 50
	const iterationsPerGoroutine = 100
	done := make(chan bool, numGoroutines)

	for g := 0; g < numGoroutines; g++ {
		go func(gID int) {
			for iter := 0; iter < iterationsPerGoroutine; iter++ {
				idx := (gID + iter) % nSamples
				pred := model.Predict(X[idx].Values)
				if math.IsNaN(pred) || math.IsInf(pred, 0) {
					t.Errorf("Goroutine %d produced invalid prediction: %f", gID, pred)
				}
			}
			done <- true
		}(g)
	}

	for g := 0; g < numGoroutines; g++ {
		<-done
	}
}

// TestSpecialFloatValuesAndBoundaries verifies graceful behavior with zero variance targets,
// uniform feature values, and extreme float inputs.
func TestSpecialFloatValuesAndBoundaries(t *testing.T) {
	// Zero variance targets (all targets = 42.0)
	XUniform := []FeatureVector{
		{Values: []float64{1.0, 2.0}},
		{Values: []float64{3.0, 4.0}},
		{Values: []float64{5.0, 6.0}},
	}
	YUniform := []float64{42.0, 42.0, 42.0}

	config := DefaultEnsembleConfig()
	config.CatBoost.Iterations = 10
	config.LightGBM.Estimators = 10
	config.ExtraTrees.Estimators = 10
	modelUniform := TrainEnsemble(XUniform, YUniform, config)

	predUniform := modelUniform.Predict([]float64{2.0, 3.0})
	if math.Abs(predUniform-42.0) > 1e-4 {
		t.Errorf("Expected prediction near 42.0 for uniform target, got %f", predUniform)
	}

	// Mismatched feature dimensions in Predict
	predMismatched := modelUniform.Predict([]float64{1.0}) // pass 1 feature instead of 2
	if math.IsNaN(predMismatched) || math.IsInf(predMismatched, 0) {
		t.Errorf("Predict returned invalid value for mismatched feature count: %f", predMismatched)
	}

	// Empty features in PredictBatch
	batchEmpty := modelUniform.PredictBatch(nil, 0)
	if len(batchEmpty) != 0 {
		t.Errorf("Expected empty batch slice for 0 samples")
	}
}

// TestQuantizationEdgeCases tests binning when sample count is less than maxBins or features are identical.
func TestQuantizationEdgeCases(t *testing.T) {
	// 3 samples binned into max 256 bins
	XSmall := []FeatureVector{
		{Values: []float64{10.0, 5.0}},
		{Values: []float64{20.0, 5.0}}, // feature 1 is identical
		{Values: []float64{30.0, 5.0}},
	}
	YSmall := []float64{1.0, 2.0, 3.0}
	WSmall := []float64{1.0, 1.0, 1.0}

	cd := ToColumnar(XSmall, YSmall, WSmall)
	if cd.Binned.NumSamples != 3 || cd.Binned.NumFeatures != 2 {
		t.Fatalf("Expected NumSamples=3, NumFeatures=2, got %d, %d", cd.Binned.NumSamples, cd.Binned.NumFeatures)
	}
	if cd.Binned.BinCounts[1] != 1 {
		t.Errorf("Expected 1 unique bin boundary for constant feature 1, got %d", cd.Binned.BinCounts[1])
	}
}

// TestFullEnsembleSerializationRoundtrip tests JSON marshalling and unmarshalling of complex multi-algorithm models.
func TestFullEnsembleSerializationRoundtrip(t *testing.T) {
	X := []FeatureVector{
		{Values: []float64{1.0, 5.0}},
		{Values: []float64{2.0, 10.0}},
		{Values: []float64{3.0, 15.0}},
		{Values: []float64{4.0, 20.0}},
	}
	Y := []float64{10.0, 20.0, 30.0, 40.0}

	config := DefaultEnsembleConfig()
	config.CatBoost.Iterations = 20
	config.LightGBM.Estimators = 20
	config.ExtraTrees.Estimators = 20

	model := TrainEnsemble(X, Y, config)
	model.HorizonBins = []string{"T1", "T2"}
	model.P10Offsets = []float64{-1.5, -2.5}
	model.P90Offsets = []float64{1.5, 2.5}

	tmpDir := t.TempDir()
	path := filepath.Join(tmpDir, "full_ensemble.json")

	if err := model.SaveModel(path); err != nil {
		t.Fatalf("SaveModel failed: %v", err)
	}

	loaded, err := LoadModel(path)
	if err != nil {
		t.Fatalf("LoadModel failed: %v", err)
	}

	if len(loaded.HorizonBins) != 2 || loaded.HorizonBins[0] != "T1" {
		t.Errorf("HorizonBins mismatch in loaded model")
	}
	if len(loaded.P10Offsets) != 2 || loaded.P10Offsets[0] != -1.5 {
		t.Errorf("P10Offsets mismatch in loaded model")
	}

	predOriginal := model.Predict([]float64{2.5, 12.5})
	predLoaded := loaded.Predict([]float64{2.5, 12.5})
	if math.Abs(predOriginal-predLoaded) > 1e-6 {
		t.Errorf("Loaded model prediction (%f) does not match original (%f)", predLoaded, predOriginal)
	}
}

func TestHistogramSplit_Midpoint(t *testing.T) {
	boundaries := []float64{0.0, 10.0, 20.0, 30.0}
	numBins := len(boundaries)

	var hist FeatureHistogram

	// Bin 0 has Y = 0.0, Bins 1..3 have Y = 10.0
	hist.Count[0] = 5
	hist.SumW[0] = 5.0
	hist.SumWY[0] = 0.0

	for b := 1; b < numBins; b++ {
		hist.Count[b] = 5
		hist.SumW[b] = 5.0
		hist.SumWY[b] = 50.0
	}

	totalW := 20.0
	totalWY := 150.0

	// Test FindBestHistogramSplit returns arithmetic midpoint of adjacent boundaries
	splitVal, _, found := FindBestHistogramSplit(&hist, boundaries, totalW, totalWY)
	if !found {
		t.Fatalf("expected FindBestHistogramSplit to find a split")
	}
	expectedSplit := (boundaries[0] + boundaries[1]) / 2.0 // (0.0 + 10.0) / 2.0 = 5.0
	if math.Abs(splitVal-expectedSplit) > 1e-9 {
		t.Errorf("FindBestHistogramSplit: expected midpoint %f, got %f", expectedSplit, splitVal)
	}

	// Test FindBestHistogramSplitWithCounts returns arithmetic midpoint of adjacent boundaries
	splitValC, _, _, _, _, _, foundC := FindBestHistogramSplitWithCounts(&hist, boundaries, totalW, totalWY, 20, 1)
	if !foundC {
		t.Fatalf("expected FindBestHistogramSplitWithCounts to find a split")
	}
	if math.Abs(splitValC-expectedSplit) > 1e-9 {
		t.Errorf("FindBestHistogramSplitWithCounts: expected midpoint %f, got %f", expectedSplit, splitValC)
	}
}

// FuzzEvaluateTree tests single tree evaluation and batch prediction with arbitrary tree topologies and features.
func FuzzEvaluateTree(f *testing.F) {
	f.Add(float64(5.0), float64(10.0), float64(2.5), 0, 1, 2)
	f.Add(float64(-50.0), float64(0.0), float64(100.0), -1, -1, -1)
	f.Add(float64(0.0), float64(1e-9), float64(-1e-9), 1, 0, 0)
	f.Add(float64(1000.0), float64(500.0), float64(-500.0), 3, 2, 1)

	f.Fuzz(func(t *testing.T, splitVal, leafLeft, leafRight float64, splitFeature, leftChild, rightChild int) {
		nodes := []Node{
			{NodeID: 0, SplitFeature: splitFeature % 4, SplitValue: splitVal, LeftChild: leftChild, RightChild: rightChild},
			{NodeID: 1, SplitFeature: -1, LeafValue: leafLeft},
			{NodeID: 2, SplitFeature: -1, LeafValue: leafRight},
		}

		features := []float64{1.0, 2.0, 3.0, 4.0}
		fv := FeatureVector{Values: features}

		// Verify EvaluateTree terminates without panicking
		_ = EvaluateTree(nodes, fv)

		// Test PredictBatch with single-tree model
		model := &Model{
			BaseValue:    0.0,
			LearningRate: 1.0,
			Trees: []Tree{
				{Nodes: nodes},
			},
		}

		batchFeatures := make([]float64, 8)
		copy(batchFeatures[:4], features)
		copy(batchFeatures[4:], features)
		_ = model.PredictBatch(batchFeatures, 2)
		_ = model.PredictBatch(batchFeatures, -1)
		_ = model.PredictBatch(batchFeatures, 0)
		_ = model.PredictBatch(nil, 2)

		// Test EvaluateTreeColumnar edge cases
		colData := ColumnarDataset{
			NumSamples:  1,
			NumFeatures: 4,
			Features:    features,
		}
		_ = EvaluateTreeColumnar(nodes, colData, 0)
		_ = EvaluateTreeColumnar(nodes, colData, -1)
		_ = EvaluateTreeColumnar(nodes, colData, 5)
	})
}

// FuzzModelDeserializationAndEvaluation tests model deserialization validation and traversal DoS safety.
func FuzzModelDeserializationAndEvaluation(f *testing.F) {
	// Seed 1: valid simple model JSON
	f.Add(`{"base_value": 10.5, "learning_rate": 1.0, "trees": [{"nodes": [{"split_feature": -1, "leaf_value": 5.0}]}]}`)
	// Seed 2: cyclic tree node pointing to itself
	f.Add(`{"base_value": 0.0, "learning_rate": 1.0, "trees": [{"nodes": [{"split_feature": 0, "left_child": 0, "right_child": 0}]}]}`)
	// Seed 3: out-of-bounds child pointer
	f.Add(`{"base_value": 0.0, "learning_rate": 1.0, "trees": [{"nodes": [{"split_feature": 0, "left_child": 99999, "right_child": -1}]}]}`)
	// Seed 4: malformed JSON
	f.Add(`{"base_value": "not_a_number"}`)

	f.Fuzz(func(t *testing.T, jsonStr string) {
		tmpFile, err := os.CreateTemp("", "fuzz_model_*.json")
		if err != nil {
			return
		}
		defer os.Remove(tmpFile.Name())

		if _, err := tmpFile.WriteString(jsonStr); err != nil {
			tmpFile.Close()
			return
		}
		tmpFile.Close()

		m, err := LoadModel(tmpFile.Name())
		if err == nil && m != nil {
			// If LoadModel succeeded, Validate must also succeed
			if valErr := m.Validate(); valErr != nil {
				t.Fatalf("LoadModel succeeded on invalid model: %v", valErr)
			}
			// Inference must never hang or crash
			features := []float64{1.0, 2.0, 3.0}
			_ = m.Predict(features)
			_ = m.PredictBatch([]float64{1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, 2)
			p10, p50, p90 := m.PredictInterval(features, 12.0)
			if p10 > p50 || p50 > p90 {
				t.Fatalf("interval broken on validated model: %f, %f, %f", p10, p50, p90)
			}
		}
	})
}

func TestP2_1_AtomicSaveModelValidateAndPredictBatch(t *testing.T) {
	countTmpFiles := func(dir string) int {
		entries, err := os.ReadDir(dir)
		if err != nil {
			t.Fatalf("ReadDir(%s): %v", dir, err)
		}
		n := 0
		for _, e := range entries {
			if filepath.Ext(e.Name()) == ".tmp" {
				n++
			}
		}
		return n
	}

	dir := t.TempDir()
	target := filepath.Join(dir, "model.json")

	// 1. Nil model and empty path must fail cleanly.
	var nilModel *Model
	if err := nilModel.SaveModel(target); err == nil {
		t.Fatal("expected error saving nil model")
	}
	validStub := &Model{BaseValue: 12.5, LearningRate: 0.0} // optigrid contract: LR == 0.0 & empty Trees allowed
	if err := validStub.Validate(); err != nil {
		t.Fatalf("expected LR=0.0 empty-Trees stub model to validate, got %v", err)
	}
	if err := validStub.SaveModel(""); err == nil {
		t.Fatal("expected error saving to empty path")
	}
	if err := validStub.SaveModel("   "); err == nil {
		t.Fatal("expected error saving to whitespace-only path")
	}

	// 2. Atomic save + overwrite with zero leftover .tmp files.
	if err := validStub.SaveModel(target); err != nil {
		t.Fatalf("initial SaveModel failed: %v", err)
	}
	if got := countTmpFiles(dir); got != 0 {
		t.Fatalf("expected 0 leftover .tmp files after save, got %d", got)
	}

	updated := &Model{
		BaseValue:    42.0,
		LearningRate: 0.1,
		LossFunction: LossMSE,
		P10Offsets:   []float64{-2.0},
		P90Offsets:   []float64{3.0},
		Trees: []Tree{{Nodes: []Node{
			{NodeID: 0, SplitFeature: 0, SplitValue: 1.5, LeftChild: 1, RightChild: 2},
			{NodeID: 1, SplitFeature: -1, LeafValue: -1.0},
			{NodeID: 2, SplitFeature: -1, LeafValue: 2.0},
		}}},
	}
	if err := updated.SaveModel(target); err != nil {
		t.Fatalf("overwrite SaveModel failed: %v", err)
	}
	if got := countTmpFiles(dir); got != 0 {
		t.Fatalf("expected 0 leftover .tmp files after overwrite, got %d", got)
	}
	loaded, err := LoadModel(target)
	if err != nil {
		t.Fatalf("LoadModel after atomic overwrite failed: %v", err)
	}
	if loaded.BaseValue != 42.0 {
		t.Fatalf("loaded BaseValue = %v, want 42.0", loaded.BaseValue)
	}

	// 3. Invalid model save must fail before disk I/O and NOT clobber existing target.
	invalidModel := &Model{BaseValue: math.NaN(), LearningRate: 1.0}
	if err := invalidModel.SaveModel(target); err == nil {
		t.Fatal("expected error saving invalid model")
	}
	if got := countTmpFiles(dir); got != 0 {
		t.Fatalf("expected 0 leftover .tmp files after failed invalid save, got %d", got)
	}
	stillValid, err := LoadModel(target)
	if err != nil || stillValid.BaseValue != 42.0 {
		t.Fatalf("existing model file was clobbered by invalid SaveModel: err=%v base=%v", err, stillValid)
	}

	// 4. Directory target fails on Rename and leaves 0 leftover .tmp files.
	subDir := filepath.Join(dir, "existing_dir")
	if err := os.Mkdir(subDir, 0755); err != nil {
		t.Fatalf("Mkdir failed: %v", err)
	}
	if err := updated.SaveModel(subDir); err == nil {
		t.Fatal("expected error saving model over an existing directory")
	}
	if got := countTmpFiles(dir); got != 0 {
		t.Fatalf("expected 0 leftover .tmp files after directory target failure, got %d", got)
	}

	// 5. Tightened Model.Validate checks.
	invalidModels := []struct {
		name string
		m    *Model
	}{
		{"negative LR", &Model{BaseValue: 1.0, LearningRate: -0.1}},
		{"unknown LossFunction", &Model{BaseValue: 1.0, LearningRate: 0.1, LossFunction: "huber"}},
		{"NaN P10Offsets", &Model{BaseValue: 1.0, LearningRate: 0.1, P10Offsets: []float64{-1.0, math.NaN()}}},
		{"Inf P90Offsets", &Model{BaseValue: 1.0, LearningRate: 0.1, P90Offsets: []float64{math.Inf(1)}}},
		{"SplitFeature -2", &Model{
			BaseValue:    1.0,
			LearningRate: 0.1,
			Trees: []Tree{{Nodes: []Node{
				{NodeID: 0, SplitFeature: -2, SplitValue: 0.0, LeftChild: 1, RightChild: 2},
				{NodeID: 1, SplitFeature: -1, LeafValue: 0.0},
				{NodeID: 2, SplitFeature: -1, LeafValue: 0.0},
			}}},
		}},
	}
	for _, tc := range invalidModels {
		if err := tc.m.Validate(); err == nil {
			t.Errorf("Validate(%s) = nil, want error", tc.name)
		}
		if err := tc.m.SaveModel(filepath.Join(dir, "should_not_exist.json")); err == nil {
			t.Errorf("SaveModel(%s) = nil, want error", tc.name)
		}
	}

	// 6. PredictBatch divisibility panic vs preserved edge cases.
	if got := updated.PredictBatch([]float64{1.0, 2.0}, 0); got != nil {
		t.Fatalf("PredictBatch(nSamples=0) = %v, want nil", got)
	}
	if got := updated.PredictBatch([]float64{1.0, 2.0}, -2); got != nil {
		t.Fatalf("PredictBatch(nSamples=-2) = %v, want nil", got)
	}
	if got := updated.PredictBatch(nil, 3); len(got) != 3 {
		t.Fatalf("PredictBatch(nil, 3) len = %d, want 3", len(got))
	}
	if got := nilModel.PredictBatch([]float64{1.0, 2.0, 3.0}, 2); len(got) != 2 {
		t.Fatalf("nil.PredictBatch(len=3, 2) len = %d, want 2", len(got))
	}

	func() {
		defer func() {
			if r := recover(); r == nil {
				t.Fatal("expected panic for non-divisible PredictBatch feature buffer (len=5, nSamples=2)")
			}
		}()
		_ = updated.PredictBatch([]float64{1, 2, 3, 4, 5}, 2)
	}()

	func() {
		defer func() {
			if r := recover(); r == nil {
				t.Fatal("expected panic for short PredictBatch feature buffer (len=1, nSamples=2)")
			}
		}()
		_ = updated.PredictBatch([]float64{1}, 2)
	}()
}
