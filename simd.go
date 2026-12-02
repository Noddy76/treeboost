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

import "golang.org/x/sys/cpu"

type simdMode uint8

const (
	simdScalar simdMode = iota
	simdAVX2
	simdAVX512
)

var (
	hostHasAVX2   = cpu.X86.HasAVX2 && cpu.X86.HasFMA
	hostHasAVX512 = cpu.X86.HasAVX512 && cpu.X86.HasAVX512F && cpu.X86.HasAVX512DQ
	hostSIMDMode  = detectHostSIMDMode()
)

func detectHostSIMDMode() simdMode {
	if hostHasAVX512 {
		return simdAVX512
	}
	if hostHasAVX2 {
		return simdAVX2
	}
	return simdScalar
}

func computeWeightedSumContiguousScalar(W []float64, Y []float64) (float64, float64) {
	n := len(W)
	if len(Y) < n {
		n = len(Y)
	}
	var sumW, sumWY float64
	for i := 0; i < n; i++ {
		w := W[i]
		sumW += w
		sumWY += w * Y[i]
	}
	return sumW, sumWY
}

func computeWeightedSumContiguousWithMode(W []float64, Y []float64, mode simdMode) (float64, float64) {
	n := len(W)
	if len(Y) < n {
		n = len(Y)
	}
	switch mode {
	case simdAVX512:
		if n >= 16 {
			return computeWeightedSumContiguousAVX512(W, Y)
		}
		if hostHasAVX2 && n >= 8 {
			return computeWeightedSumContiguousAVX2(W, Y)
		}
	case simdAVX2:
		if n >= 8 {
			return computeWeightedSumContiguousAVX2(W, Y)
		}
	}
	return computeWeightedSumContiguousScalar(W, Y)
}

func computeWeightedSumContiguous(W []float64, Y []float64) (float64, float64) {
	return computeWeightedSumContiguousWithMode(W, Y, hostSIMDMode)
}
