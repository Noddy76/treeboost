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

func TestComputeSampleWeightsWithConfig(t *testing.T) {
	// Empty slice test
	if w := ComputeSampleWeightsWithConfig(nil, DefaultWeightConfig()); w != nil {
		t.Fatalf("expected nil for empty input, got %v", w)
	}

	targets := []float64{-50.0, -10.0, 0.0, 10.0, 50.0, 100.0}

	// 1. Verify DefaultWeightConfig matches ComputeSampleWeights
	defaultWeights := ComputeSampleWeights(targets)
	cfgWeights := ComputeSampleWeightsWithConfig(targets, DefaultWeightConfig())

	if len(defaultWeights) != len(cfgWeights) {
		t.Fatalf("length mismatch: %d vs %d", len(defaultWeights), len(cfgWeights))
	}
	for i := range defaultWeights {
		if math.Abs(defaultWeights[i]-cfgWeights[i]) > 1e-9 {
			t.Errorf("mismatch at index %d: default=%f, cfg=%f", i, defaultWeights[i], cfgWeights[i])
		}
	}

	// 2. Verify NegativeMultiplier = 1.5 scales negative targets while preserving non-negative targets
	cfgAsymm := DefaultWeightConfig()
	cfgAsymm.NegativeMultiplier = 1.5
	asymmWeights := ComputeSampleWeightsWithConfig(targets, cfgAsymm)

	for i, y := range targets {
		if y >= 0 {
			if math.Abs(asymmWeights[i]-defaultWeights[i]) > 1e-9 {
				t.Errorf("expected non-negative target %f at index %d to remain unchanged: got %f, want %f",
					y, i, asymmWeights[i], defaultWeights[i])
			}
		} else {
			expected := defaultWeights[i] * 1.5
			if math.Abs(asymmWeights[i]-expected) > 1e-9 {
				t.Errorf("expected negative target %f at index %d to be scaled 1.5x: got %f, want %f",
					y, i, asymmWeights[i], expected)
			}
		}
	}

	// 3. Test custom parameters
	cfgCustom := WeightConfig{
		Multiplier:         10.0,
		Offset:             5.0,
		Subtrahend:         2.0,
		MinWeight:          2.5,
		NegativeMultiplier: 2.0,
	}
	customWeights := ComputeSampleWeightsWithConfig(targets, cfgCustom)
	for i, w := range customWeights {
		if targets[i] >= 0 && w < cfgCustom.MinWeight {
			t.Errorf("expected weight >= minWeight %f, got %f", cfgCustom.MinWeight, w)
		}
		if targets[i] < 0 && w < cfgCustom.MinWeight*cfgCustom.NegativeMultiplier {
			t.Errorf("expected scaled weight >= %f, got %f", cfgCustom.MinWeight*cfgCustom.NegativeMultiplier, w)
		}
	}
}

func TestComputeSampleWeights_OverflowSafeExtremeTargets(t *testing.T) {
	cfg := DefaultWeightConfig()

	// 1. [1e308, 1e308, 0.0]: naive sum overflows to +Inf, collapsing 0.0 weight to MinWeight.
	// With overflow-safe Welford mean (~6.67e307), 0.0 is far from the mean and gets a high finite weight.
	w1 := ComputeSampleWeightsWithConfig([]float64{1e308, 1e308, 0.0}, cfg)
	if len(w1) != 3 {
		t.Fatalf("expected 3 weights, got %d", len(w1))
	}
	for i, w := range w1 {
		if math.IsNaN(w) || math.IsInf(w, 0) {
			t.Fatalf("case 1: weight[%d] is non-finite: %v", i, w)
		}
	}
	if w1[2] <= cfg.MinWeight {
		t.Fatalf("case 1: expected 0.0 outlier weight > cfg.MinWeight (%v), got %v", cfg.MinWeight, w1[2])
	}

	// 2. [-1e308, +1e308]: exact Welford mean is 0.0; both samples are equidistant (1e308) from mean.
	w2 := ComputeSampleWeightsWithConfig([]float64{-1e308, 1e308}, cfg)
	if len(w2) != 2 {
		t.Fatalf("expected 2 weights, got %d", len(w2))
	}
	for i, w := range w2 {
		if math.IsNaN(w) || math.IsInf(w, 0) || w <= cfg.MinWeight {
			t.Fatalf("case 2: expected finite weight > %v at index %d, got %v", cfg.MinWeight, i, w)
		}
	}
	if w2[0] != w2[1] {
		t.Fatalf("case 2: expected symmetric weights around mean 0.0, got %v vs %v", w2[0], w2[1])
	}

	// 3. [-1e308, -1e308, -1e308, +1e308] and [-1.5e308, -1.5e308, -1.5e308, +1.5e308]:
	// Both must produce finite high outlier weights for the positive outlier, including when |y-mean| overflows +Inf.
	for _, scale := range []float64{1e308, 1.5e308} {
		w3 := ComputeSampleWeightsWithConfig([]float64{-scale, -scale, -scale, scale}, cfg)
		if len(w3) != 4 {
			t.Fatalf("scale=%g: expected 4 weights, got %d", scale, len(w3))
		}
		for i, w := range w3 {
			if math.IsNaN(w) || math.IsInf(w, 0) {
				t.Fatalf("scale=%g: weight[%d] is non-finite: %v", scale, i, w)
			}
		}
		if w3[3] <= cfg.MinWeight || w3[3] <= w3[0] {
			t.Fatalf("scale=%g: expected finite high outlier weight for +%g (> %v and > %v), got %v",
				scale, scale, cfg.MinWeight, w3[0], w3[3])
		}
	}
}

// FuzzComputeSampleWeights fuzzes sample weight calculation under arbitrary targets and configurations.
func FuzzComputeSampleWeights(f *testing.F) {
	f.Add(float64(10.0), float64(5.0), float64(4.0), float64(1.0), float64(1.0), float64(50.0))
	f.Add(float64(-10.0), float64(-5.0), float64(0.0), float64(0.5), float64(2.0), float64(-100.0))
	f.Add(float64(0.0), float64(0.0), float64(0.0), float64(0.0), float64(0.0), float64(0.0))
	f.Add(float64(1e6), float64(1e6), float64(1e6), float64(100.0), float64(10.0), float64(1e12))

	f.Fuzz(func(t *testing.T, mult, offset, subtrahend, minW, negMult, targetVal float64) {
		cfg := WeightConfig{
			Multiplier:         mult,
			Offset:             offset,
			Subtrahend:         subtrahend,
			MinWeight:          minW,
			NegativeMultiplier: negMult,
		}

		targets := []float64{
			targetVal,
			-targetVal,
			0.0,
			targetVal * 2.5,
			math.NaN(),
			math.Inf(1),
			math.Inf(-1),
		}

		weights := ComputeSampleWeightsWithConfig(targets, cfg)
		if len(weights) != len(targets) {
			t.Fatalf("expected %d weights, got %d", len(targets), len(weights))
		}

		expectedMin := cfg.MinWeight
		if expectedMin <= 0.0 || math.IsNaN(expectedMin) || math.IsInf(expectedMin, 0) {
			expectedMin = 1.0
		}

		for i, w := range weights {
			if math.IsNaN(w) || math.IsInf(w, 0) {
				t.Fatalf("weight at index %d is non-finite: %f (target=%f)", i, w, targets[i])
			}
			if w < expectedMin {
				t.Fatalf("weight %f at index %d is less than minWeight %f (target=%f)", w, i, expectedMin, targets[i])
			}
		}
	})
}
