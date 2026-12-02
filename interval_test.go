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
	"strings"
	"testing"
)

func TestHorizonBinForLeadTime(t *testing.T) {
	testCases := []struct {
		leadHours float64
		wantBin   int
	}{
		{-5.0, 0},
		{0.0, 0},
		{5.999, 0},
		{6.0, 1},
		{11.999, 1},
		{12.0, 2},
		{23.999, 2},
		{24.0, 3},
		{35.999, 3},
		{36.0, 4},
		{47.999, 4},
		{48.0, 5},
		{100.0, 5},
	}

	for _, tc := range testCases {
		got := HorizonBinForLeadTime(tc.leadHours)
		if got != tc.wantBin {
			t.Errorf("HorizonBinForLeadTime(%f) = %d, want %d", tc.leadHours, got, tc.wantBin)
		}
	}
}

func TestHorizonBinForLeadTimeWithBins(t *testing.T) {
	// 1. Nil / empty should match HorizonBinForLeadTime
	for _, h := range []float64{0.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0} {
		if got := HorizonBinForLeadTimeWithBins(h, nil); got != HorizonBinForLeadTime(h) {
			t.Errorf("HorizonBinForLeadTimeWithBins(nil) = %d, want %d", got, HorizonBinForLeadTime(h))
		}
		if got := HorizonBinForLeadTimeWithBins(h, []string{}); got != HorizonBinForLeadTime(h) {
			t.Errorf("HorizonBinForLeadTimeWithBins(empty) = %d, want %d", got, HorizonBinForLeadTime(h))
		}
		if got := HorizonBinForLeadTimeWithBins(h, DefaultHorizonBins); got != HorizonBinForLeadTime(h) {
			t.Errorf("HorizonBinForLeadTimeWithBins(DefaultHorizonBins) = %d, want %d", got, HorizonBinForLeadTime(h))
		}
	}

	// 2. ExtendedHorizonBins (8 bins: 0-6h, 6-12h, 12-24h, 24-36h, 36-48h, 48-96h, 96-168h, >168h)
	extendedCases := []struct {
		leadHours float64
		wantBin   int
	}{
		{0.0, 0},
		{5.99, 0},
		{6.0, 1},
		{11.99, 1},
		{12.0, 2},
		{23.99, 2},
		{24.0, 3},
		{35.99, 3},
		{36.0, 4},
		{47.99, 4},
		{48.0, 5},
		{95.99, 5},
		{96.0, 6},
		{167.99, 6},
		{168.0, 7},
		{336.0, 7},
	}

	for _, tc := range extendedCases {
		got := HorizonBinForLeadTimeWithBins(tc.leadHours, ExtendedHorizonBins)
		if got != tc.wantBin {
			t.Errorf("ExtendedHorizonBins(%f) = %d, want %d", tc.leadHours, got, tc.wantBin)
		}
	}

	// 3. Custom bins
	customBins := []string{"0-24h", "24-72h", ">72h"}
	customCases := []struct {
		leadHours float64
		wantBin   int
	}{
		{0.0, 0},
		{12.0, 0},
		{23.99, 0},
		{24.0, 1},
		{50.0, 1},
		{71.99, 1},
		{72.0, 2},
		{200.0, 2},
	}
	for _, tc := range customCases {
		got := HorizonBinForLeadTimeWithBins(tc.leadHours, customBins)
		if got != tc.wantBin {
			t.Errorf("customBins(%f) = %d, want %d", tc.leadHours, got, tc.wantBin)
		}
	}
}

func TestHorizonBinForLeadTime_SpecialFloats(t *testing.T) {
	testCases := []struct {
		name      string
		leadHours float64
		wantBin   int
		wantExt   int
	}{
		{"NaN", math.NaN(), 0, 0},
		{"NegInf", math.Inf(-1), 0, 0},
		{"PosInf", math.Inf(1), 5, 7},
		{"NegZero", math.Copysign(0, -1), 0, 0},
	}

	for _, tc := range testCases {
		if got := HorizonBinForLeadTime(tc.leadHours); got != tc.wantBin {
			t.Errorf("HorizonBinForLeadTime(%s) = %d, want %d", tc.name, got, tc.wantBin)
		}
		if got := horizonBinForExtendedLeadTime(tc.leadHours); got != tc.wantExt {
			t.Errorf("horizonBinForExtendedLeadTime(%s) = %d, want %d", tc.name, got, tc.wantExt)
		}
	}
}

func TestHorizonBinForLeadTimeWithBins_CustomSixAndEightBins(t *testing.T) {
	// Custom 6-bin slice ending in ">48h" must NOT hit the DefaultHorizonBins fast path.
	custom6 := []string{"0-1h", "1-3h", "3-6h", "6-12h", "12-48h", ">48h"}
	custom6Cases := []struct {
		leadHours float64
		wantBin   int
	}{
		{math.NaN(), 0},
		{math.Inf(-1), 0},
		{math.Copysign(0, -1), 0},
		{0.0, 0},
		{0.5, 0},
		{1.0, 1},
		{2.0, 1},
		{3.0, 2},
		{5.99, 2},
		{6.0, 3},
		{11.99, 3},
		{12.0, 4},
		{24.0, 4},
		{47.99, 4},
		{48.0, 5},
		{100.0, 5},
		{math.Inf(1), 5},
	}
	for _, tc := range custom6Cases {
		got := HorizonBinForLeadTimeWithBins(tc.leadHours, custom6)
		if got != tc.wantBin {
			t.Errorf("HorizonBinForLeadTimeWithBins(%v, custom6) = %d, want %d", tc.leadHours, got, tc.wantBin)
		}
	}

	// Custom 8-bin slice ending in ">168h" must NOT hit the ExtendedHorizonBins fast path.
	custom8 := []string{"0-1h", "1-2h", "2-4h", "4-8h", "8-24h", "24-72h", "72-168h", ">168h"}
	custom8Cases := []struct {
		leadHours float64
		wantBin   int
	}{
		{math.NaN(), 0},
		{math.Inf(-1), 0},
		{math.Copysign(0, -1), 0},
		{0.0, 0},
		{0.5, 0},
		{1.0, 1},
		{1.5, 1},
		{2.0, 2},
		{3.5, 2},
		{4.0, 3},
		{7.5, 3},
		{8.0, 4},
		{23.5, 4},
		{24.0, 5},
		{71.5, 5},
		{72.0, 6},
		{167.5, 6},
		{168.0, 7},
		{300.0, 7},
		{math.Inf(1), 7},
	}
	for _, tc := range custom8Cases {
		got := HorizonBinForLeadTimeWithBins(tc.leadHours, custom8)
		if got != tc.wantBin {
			t.Errorf("HorizonBinForLeadTimeWithBins(%v, custom8) = %d, want %d", tc.leadHours, got, tc.wantBin)
		}
	}

	// Special floats on DefaultHorizonBins and ExtendedHorizonBins.
	specialDefault := []struct {
		name      string
		leadHours float64
		wantDef   int
		wantExt   int
	}{
		{"NaN", math.NaN(), 0, 0},
		{"NegInf", math.Inf(-1), 0, 0},
		{"NegZero", math.Copysign(0, -1), 0, 0},
		{"PosInf", math.Inf(1), 5, 7},
	}
	for _, tc := range specialDefault {
		if got := HorizonBinForLeadTimeWithBins(tc.leadHours, DefaultHorizonBins); got != tc.wantDef {
			t.Errorf("HorizonBinForLeadTimeWithBins(%s, DefaultHorizonBins) = %d, want %d", tc.name, got, tc.wantDef)
		}
		if got := HorizonBinForLeadTimeWithBins(tc.leadHours, ExtendedHorizonBins); got != tc.wantExt {
			t.Errorf("HorizonBinForLeadTimeWithBins(%s, ExtendedHorizonBins) = %d, want %d", tc.name, got, tc.wantExt)
		}
	}
}

func TestHorizonBinForLeadTimeWithBins_MutationResistance(t *testing.T) {
	// Intentionally sequential (no t.Parallel) because this test temporarily mutates
	// exported package-level slice elements and restores them via defer.
	origDefault0 := DefaultHorizonBins[0]
	origExtended0 := ExtendedHorizonBins[0]
	defer func() {
		DefaultHorizonBins[0] = origDefault0
		ExtendedHorizonBins[0] = origExtended0
	}()

	DefaultHorizonBins[0] = "0-1h"
	ExtendedHorizonBins[0] = "0-1h"

	// Mutated exported slices must no longer trigger the hardcoded fast path.
	if got := HorizonBinForLeadTimeWithBins(2.0, DefaultHorizonBins); got != 1 {
		t.Errorf("mutated DefaultHorizonBins(2.0) = %d, want 1", got)
	}
	if got := HorizonBinForLeadTimeWithBins(2.0, ExtendedHorizonBins); got != 1 {
		t.Errorf("mutated ExtendedHorizonBins(2.0) = %d, want 1", got)
	}

	// Unmutated copies with the standard bin names must still match the immutable internal fast paths.
	freshDefault := []string{"0-6h", "6-12h", "12-24h", "24-36h", "36-48h", ">48h"}
	if got := HorizonBinForLeadTimeWithBins(2.0, freshDefault); got != 0 {
		t.Errorf("freshDefault(2.0) = %d, want 0", got)
	}
	if got := HorizonBinForLeadTimeWithBins(2.0, nil); got != 0 {
		t.Errorf("nil bins(2.0) = %d, want 0", got)
	}

	freshExtended := []string{"0-6h", "6-12h", "12-24h", "24-36h", "36-48h", "48-96h", "96-168h", ">168h"}
	if got := HorizonBinForLeadTimeWithBins(2.0, freshExtended); got != 0 {
		t.Errorf("freshExtended(2.0) = %d, want 0", got)
	}
	if got := HorizonBinForLeadTimeWithBins(100.0, freshExtended); got != 6 {
		t.Errorf("freshExtended(100.0) = %d, want 6", got)
	}
}

func TestModel_PredictInterval(t *testing.T) {
	// Case 1: Positive prices with standard offsets
	modelPos := &Model{
		BaseValue:   50.0,
		P10Offsets:  []float64{-5.0, -8.0, -12.0, -15.0, -18.0, -22.0},
		P90Offsets:  []float64{6.0, 9.0, 14.0, 18.0, 21.0, 25.0},
		HorizonBins: DefaultHorizonBins,
	}

	p10, p50, p90 := modelPos.PredictInterval([]float64{1.0}, 2.0) // Bin 0
	if math.Abs(p50-50.0) > 1e-9 {
		t.Errorf("expected p50=50.0, got %f", p50)
	}
	if math.Abs(p10-45.0) > 1e-9 {
		t.Errorf("expected p10=45.0, got %f", p10)
	}
	if math.Abs(p90-56.0) > 1e-9 {
		t.Errorf("expected p90=56.0, got %f", p90)
	}
	if !(p10 <= p50 && p50 <= p90) {
		t.Errorf("interval ordering violated: p10=%f, p50=%f, p90=%f", p10, p50, p90)
	}

	// Case 2: Severe negative prices (e.g. -30.0)
	modelNeg := &Model{
		BaseValue:   -30.0,
		P10Offsets:  []float64{-10.0, -15.0, -20.0, -25.0, -30.0, -35.0},
		P90Offsets:  []float64{8.0, 12.0, 16.0, 20.0, 24.0, 28.0},
		HorizonBins: DefaultHorizonBins,
	}

	p10Neg, p50Neg, p90Neg := modelNeg.PredictInterval([]float64{1.0}, 15.0) // Bin 2
	if math.Abs(p50Neg - -30.0) > 1e-9 {
		t.Errorf("expected p50=-30.0, got %f", p50Neg)
	}
	if math.Abs(p10Neg - -50.0) > 1e-9 {
		t.Errorf("expected p10=-50.0, got %f", p10Neg)
	}
	if math.Abs(p90Neg - -14.0) > 1e-9 {
		t.Errorf("expected p90=-14.0, got %f", p90Neg)
	}
	if !(p10Neg <= p50Neg && p50Neg <= p90Neg) {
		t.Errorf("negative interval ordering violated: p10=%f, p50=%f, p90=%f", p10Neg, p50Neg, p90Neg)
	}

	// Case 3: Pathological inverted / flipped offsets (P10 > 0, P90 < 0, P90 < P10)
	modelPathological := &Model{
		BaseValue:   -30.0,
		P10Offsets:  []float64{15.0},  // Raw P10 would be -15.0 (> p50)
		P90Offsets:  []float64{-20.0}, // Raw P90 would be -50.0 (< p50)
		HorizonBins: DefaultHorizonBins,
	}

	p10Clamped, p50Clamped, p90Clamped := modelPathological.PredictInterval([]float64{1.0}, 2.0)
	if !(p10Clamped <= p50Clamped && p50Clamped <= p90Clamped) {
		t.Fatalf("unconditional ordering failed on pathological offsets: p10=%f, p50=%f, p90=%f",
			p10Clamped, p50Clamped, p90Clamped)
	}
	// Both must be clamped to p50
	if p10Clamped != -30.0 || p90Clamped != -30.0 {
		t.Errorf("expected clamped p10=-30.0, p90=-30.0, got p10=%f, p90=%f", p10Clamped, p90Clamped)
	}

	// Case 4: Missing/empty offsets
	modelEmpty := &Model{BaseValue: 12.0}
	p10Empty, p50Empty, p90Empty := modelEmpty.PredictInterval([]float64{1.0}, 10.0)
	if p10Empty != 12.0 || p50Empty != 12.0 || p90Empty != 12.0 {
		t.Errorf("expected missing offsets to yield point prediction 12.0, got p10=%f, p50=%f, p90=%f",
			p10Empty, p50Empty, p90Empty)
	}

	// Case 5: Nil model
	var nilModel *Model
	p10Nil, p50Nil, p90Nil := nilModel.PredictInterval([]float64{1.0}, 10.0)
	if p10Nil != 0.0 || p50Nil != 0.0 || p90Nil != 0.0 {
		t.Errorf("expected nil model to return 0.0, got %f, %f, %f", p10Nil, p50Nil, p90Nil)
	}
}

func TestModel_PredictBatchInterval(t *testing.T) {
	model := &Model{
		BaseValue:   20.0,
		P10Offsets:  []float64{-3.0, -6.0, -9.0, -12.0, -15.0, -18.0},
		P90Offsets:  []float64{4.0, 8.0, 12.0, 16.0, 20.0, 24.0},
		HorizonBins: DefaultHorizonBins,
	}

	flatFeatures := []float64{
		1.0, 2.0,
		3.0, 4.0,
		5.0, 6.0,
	}
	leadHours := []float64{2.0, 15.0, 50.0}

	p10s, p50s, p90s := model.PredictBatchInterval(flatFeatures, leadHours)
	if len(p10s) != 3 || len(p50s) != 3 || len(p90s) != 3 {
		t.Fatalf("expected 3 batch results, got %d, %d, %d", len(p10s), len(p50s), len(p90s))
	}

	for i := 0; i < 3; i++ {
		singleFeatures := flatFeatures[i*2 : (i+1)*2]
		p10, p50, p90 := model.PredictInterval(singleFeatures, leadHours[i])
		if math.Abs(p10s[i]-p10) > 1e-9 || math.Abs(p50s[i]-p50) > 1e-9 || math.Abs(p90s[i]-p90) > 1e-9 {
			t.Errorf("batch mismatch at index %d: batch=(%f, %f, %f) vs single=(%f, %f, %f)",
				i, p10s[i], p50s[i], p90s[i], p10, p50, p90)
		}
		if !(p10s[i] <= p50s[i] && p50s[i] <= p90s[i]) {
			t.Errorf("batch ordering violated at index %d: %f <= %f <= %f", i, p10s[i], p50s[i], p90s[i])
		}
	}

	// Empty batch
	p10Empty, p50Empty, p90Empty := model.PredictBatchInterval(nil, nil)
	if p10Empty != nil || p50Empty != nil || p90Empty != nil {
		t.Errorf("expected nil slices for empty batch")
	}
}

func TestModel_PredictInterval_ExtendedHorizonBins(t *testing.T) {
	model := &Model{
		BaseValue:   100.0,
		P10Offsets:  []float64{-5.0, -8.0, -12.0, -15.0, -18.0, -22.0, -28.0, -35.0},
		P90Offsets:  []float64{6.0, 9.0, 14.0, 18.0, 21.0, 25.0, 32.0, 40.0},
		HorizonBins: ExtendedHorizonBins,
	}

	// Lead time 100h should map to Bin 6 (96-168h): P10 offset -28.0, P90 offset 32.0
	p10, p50, p90 := model.PredictInterval([]float64{1.0}, 100.0)
	if math.Abs(p50-100.0) > 1e-9 {
		t.Errorf("expected p50=100.0, got %f", p50)
	}
	if math.Abs(p10-72.0) > 1e-9 {
		t.Errorf("expected p10=72.0, got %f", p10)
	}
	if math.Abs(p90-132.0) > 1e-9 {
		t.Errorf("expected p90=132.0, got %f", p90)
	}

	// Lead time 200h should map to Bin 7 (>168h): P10 offset -35.0, P90 offset 40.0
	p10L, p50L, p90L := model.PredictInterval([]float64{1.0}, 200.0)
	if math.Abs(p50L-100.0) > 1e-9 {
		t.Errorf("expected p50L=100.0, got %f", p50L)
	}
	if math.Abs(p10L-65.0) > 1e-9 {
		t.Errorf("expected p10=65.0, got %f", p10L)
	}
	if math.Abs(p90L-140.0) > 1e-9 {
		t.Errorf("expected p90=140.0, got %f", p90L)
	}
}

func TestTrainEnsembleWithWeights(t *testing.T) {
	nSamples := 50
	X := make([]FeatureVector, nSamples)
	Y := make([]float64, nSamples)

	for i := 0; i < nSamples; i++ {
		X[i] = FeatureVector{Values: []float64{float64(i)}}
		if i < 25 {
			Y[i] = 10.0
		} else {
			Y[i] = 100.0
		}
	}

	// Weights 1: heavily weigh the lower half
	w1 := make([]float64, nSamples)
	for i := 0; i < nSamples; i++ {
		if i < 25 {
			w1[i] = 100.0
		} else {
			w1[i] = 0.01
		}
	}

	// Weights 2: heavily weigh the upper half
	w2 := make([]float64, nSamples)
	for i := 0; i < nSamples; i++ {
		if i < 25 {
			w2[i] = 0.01
		} else {
			w2[i] = 100.0
		}
	}

	config := DefaultEnsembleConfig()
	config.CatBoost.Iterations = 30
	config.LightGBM.Estimators = 30
	config.ExtraTrees.Estimators = 30

	m1 := TrainEnsembleWithWeights(X, Y, w1, config)
	m2 := TrainEnsembleWithWeights(X, Y, w2, config)

	testSample := []float64{12.0}
	pred1 := m1.Predict(testSample)
	pred2 := m2.Predict(testSample)

	// Model 1 (weighted heavily towards 10.0) should predict a value closer to 10.0 than Model 2
	if math.Abs(pred1-pred2) < 1.0 {
		t.Errorf("expected distinct model predictions with different weights, got pred1=%f, pred2=%f",
			pred1, pred2)
	}

	// Verify TrainEnsemble backwards-compatible wrapper runs without error
	mDefault := TrainEnsemble(X, Y, config)
	if mDefault == nil || len(mDefault.Trees) == 0 {
		t.Fatal("TrainEnsemble returned invalid model")
	}
}

// FuzzHorizonBinAndIntervalPrediction tests horizon bin resolution and interval predictions
// guaranteeing P10 <= P50 <= P90 under all adversarial inputs.
func FuzzHorizonBinAndIntervalPrediction(f *testing.F) {
	f.Add(float64(12.5), float64(50.0), float64(-10.0), float64(15.0), "0-6h,6-12h,12-24h,>24h")
	f.Add(float64(-5.0), float64(100.0), float64(-50.0), float64(50.0), "")
	f.Add(float64(1e6), float64(-200.0), float64(10.0), float64(-10.0), "invalid,0-0h,>100h")
	f.Add(float64(0.0), float64(0.0), float64(0.0), float64(0.0), ">48h")

	f.Fuzz(func(t *testing.T, leadHours, baseVal, off10, off90 float64, customBinsStr string) {
		var bins []string
		if len(customBinsStr) > 0 {
			bins = strings.Split(customBinsStr, ",")
		}

		bin := HorizonBinForLeadTimeWithBins(leadHours, bins)
		if bin < 0 {
			t.Fatalf("HorizonBinForLeadTimeWithBins returned negative bin: %d", bin)
		}
		if len(bins) > 0 && bin >= len(bins) {
			t.Fatalf("HorizonBinForLeadTimeWithBins returned out-of-bounds bin %d (len %d)", bin, len(bins))
		}

		m := &Model{
			BaseValue:   baseVal,
			HorizonBins: bins,
			P10Offsets:  []float64{off10},
			P90Offsets:  []float64{off90},
		}

		p10, p50, p90 := m.PredictInterval([]float64{1.0, 2.0}, leadHours)

		if math.IsNaN(p10) || math.IsNaN(p50) || math.IsNaN(p90) {
			t.Fatalf("PredictInterval returned NaN: p10=%f, p50=%f, p90=%f", p10, p50, p90)
		}
		if math.IsInf(p10, 0) || math.IsInf(p50, 0) || math.IsInf(p90, 0) {
			t.Fatalf("PredictInterval returned Inf: p10=%f, p50=%f, p90=%f", p10, p50, p90)
		}

		if p10 > p50 {
			t.Fatalf("invariant broken: P10 (%f) > P50 (%f)", p10, p50)
		}
		if p50 > p90 {
			t.Fatalf("invariant broken: P50 (%f) > P90 (%f)", p50, p90)
		}
	})
}

func TestP2_4_IntervalOverflowMalformedBinsAndBatchHygiene(t *testing.T) {
	// 1. Overflow clamping on 1e308 bounds (must stay finite and preserve p10 <= p50 <= p90).
	mPosOverflow := &Model{
		BaseValue:   1e308,
		HorizonBins: DefaultHorizonBins,
		P10Offsets:  []float64{-1e307},
		P90Offsets:  []float64{1e308},
	}
	p10, p50, p90 := mPosOverflow.PredictInterval([]float64{1.0}, 2.0)
	if math.IsNaN(p10) || math.IsInf(p10, 0) || math.IsNaN(p50) || math.IsInf(p50, 0) || math.IsNaN(p90) || math.IsInf(p90, 0) {
		t.Fatalf("positive overflow produced non-finite interval: (%v, %v, %v)", p10, p50, p90)
	}
	if !(p10 <= p50 && p50 <= p90) || p90 != math.MaxFloat64 {
		t.Fatalf("unexpected positive overflow interval: (%v, %v, %v)", p10, p50, p90)
	}
	bp10, bp50, bp90 := mPosOverflow.PredictBatchInterval([]float64{1.0}, []float64{2.0})
	if bp10[0] != p10 || bp50[0] != p50 || bp90[0] != p90 {
		t.Fatalf("batch vs single positive overflow mismatch: batch=(%v,%v,%v) single=(%v,%v,%v)",
			bp10[0], bp50[0], bp90[0], p10, p50, p90)
	}

	mNegOverflow := &Model{
		BaseValue:   -1e308,
		HorizonBins: DefaultHorizonBins,
		P10Offsets:  []float64{-1e308},
		P90Offsets:  []float64{1e307},
	}
	np10, np50, np90 := mNegOverflow.PredictInterval([]float64{1.0}, math.NaN())
	if math.IsNaN(np10) || math.IsInf(np10, 0) || !(np10 <= np50 && np50 <= np90) || np10 != -math.MaxFloat64 {
		t.Fatalf("unexpected negative overflow interval: (%v, %v, %v)", np10, np50, np90)
	}

	// 2. Malformed custom bins + NaN/Inf/-0.0 leadHours parity between HorizonBinForLeadTimeWithBins,
	// horizonBinResolver, PredictInterval, and PredictBatchInterval.
	binSets := [][]string{
		nil,
		{},
		DefaultHorizonBins,
		ExtendedHorizonBins,
		{">48h"},
		{"invalid", "0-12h", "bad-range", "12-48h", ">48h"},
		{"0-NaNh", "0-6h", ">6h"},
		{">10h", "10-20h", ">20h"},
	}
	leads := []float64{math.NaN(), math.Inf(-1), math.Copysign(0, -1), 0.0, 3.0, 6.0, 12.0, 30.0, 60.0, 200.0, math.Inf(1)}

	for _, bins := range binSets {
		resolver := newHorizonBinResolver(bins)
		m := &Model{
			BaseValue:   25.0,
			HorizonBins: bins,
			P10Offsets:  []float64{-1, -2, -3, -4, -5, -6, -7, -8},
			P90Offsets:  []float64{1, 2, 3, 4, 5, 6, 7, 8},
		}
		flat := make([]float64, len(leads))
		for i := range leads {
			flat[i] = float64(i)
		}
		b10, b50, b90 := m.PredictBatchInterval(flat, leads)
		for i, h := range leads {
			wantBin := HorizonBinForLeadTimeWithBins(h, bins)
			gotBin := resolver.resolve(h)
			if gotBin != wantBin {
				t.Errorf("bins=%v lead=%v: resolver=%d want=%d", bins, h, gotBin, wantBin)
			}
			s10, s50, s90 := m.PredictInterval([]float64{float64(i)}, h)
			if b10[i] != s10 || b50[i] != s50 || b90[i] != s90 {
				t.Errorf("bins=%v lead=%v: batch=(%v,%v,%v) != single=(%v,%v,%v)",
					bins, h, b10[i], b50[i], b90[i], s10, s50, s90)
			}
		}
	}

	// 3. Zero-alloc resolver construction for nil/default/extended bins and O(1)-alloc custom batch resolution.
	for _, tc := range []struct {
		name string
		bins []string
	}{
		{"nil", nil},
		{"default", DefaultHorizonBins},
		{"extended", ExtendedHorizonBins},
	} {
		allocs := testing.AllocsPerRun(100, func() {
			r := newHorizonBinResolver(tc.bins)
			if r.resolve(12.0) < 0 {
				t.Fatal("negative bin")
			}
		})
		if allocs != 0 {
			t.Errorf("newHorizonBinResolver(%s) allocated %v allocs/op, want 0", tc.name, allocs)
		}
	}

	customModel := &Model{
		BaseValue:   10.0,
		HorizonBins: []string{"0-1h", "1-3h", "3-6h", "6-12h", "12-48h", ">48h"},
		P10Offsets:  []float64{-1, -2, -3, -4, -5, -6},
		P90Offsets:  []float64{1, 2, 3, 4, 5, 6},
	}
	smallFlat := make([]float64, 10)
	smallLeads := make([]float64, 10)
	largeFlat := make([]float64, 1000)
	largeLeads := make([]float64, 1000)
	for i := range largeLeads {
		largeLeads[i] = float64(i % 60)
	}
	allocsSmall := testing.AllocsPerRun(50, func() {
		customModel.PredictBatchInterval(smallFlat, smallLeads)
	})
	allocsLarge := testing.AllocsPerRun(50, func() {
		customModel.PredictBatchInterval(largeFlat, largeLeads)
	})
	if allocsSmall != allocsLarge {
		t.Errorf("PredictBatchInterval allocations scaled with batch size: N=10 (%v) vs N=1000 (%v)", allocsSmall, allocsLarge)
	}
}
