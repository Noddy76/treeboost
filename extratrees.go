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
)

// ExtraTreesParams holds hyperparameters for Extremely Randomized Trees.
// Reference: https://en.wikipedia.org/wiki/Random_forest#ExtraTrees
type ExtraTreesParams struct {
	Estimators     int     `json:"estimators"`
	MinSamplesLeaf int     `json:"min_samples_leaf"`
	MaxFeatures    float64 `json:"max_features"`
	MaxLeafValue   float64 `json:"max_leaf_value,omitempty"`
	LossFunction   string  `json:"loss_function,omitempty"`
	Quantile       float64 `json:"quantile,omitempty"`
}

// extraTreeContext carries per-tree ExtraTrees construction state on the stack.
type extraTreeContext struct {
	ws             *TrainWorkspace
	rng            *rand.Rand
	data           ColumnarDataset
	sampleIdxs     []int
	maxDepth       int
	minSamplesLeaf int
	maxFeatures    float64
	maxLeaf        float64
	nodes          []Node
	lossFunction   string
	quantile       float64
}

func buildExtraTreeNodes(ctx *extraTreeContext, start, end, depth int) int {
	if ctx.minSamplesLeaf < 1 {
		ctx.minSamplesLeaf = 1
	}
	if ctx.maxDepth < 0 {
		ctx.maxDepth = 0
	}
	if ctx.maxFeatures <= 0.0 || math.IsNaN(ctx.maxFeatures) || math.IsInf(ctx.maxFeatures, 0) {
		ctx.maxFeatures = 1.0
	} else if ctx.maxFeatures > 1.0 {
		ctx.maxFeatures = 1.0
	}
	if ctx.data.NumSamples > 0 && len(ctx.data.Weights) == 0 {
		weights := make([]float64, ctx.data.NumSamples)
		for i := range weights {
			weights[i] = 1.0
		}
		ctx.data.Weights = weights
	}
	ws := ctx.ws
	rng := ctx.rng
	data := ctx.data
	sampleIdxs := ctx.sampleIdxs
	maxDepth := ctx.maxDepth
	minSamplesLeaf := ctx.minSamplesLeaf
	maxFeatures := ctx.maxFeatures
	maxLeaf := ctx.maxLeaf
	lossFunction := ctx.lossFunction
	quantile := ctx.quantile

	nSamples := end - start
	currIdx := len(ctx.nodes)
	ctx.nodes = append(ctx.nodes, Node{NodeID: currIdx, SplitFeature: -1, LeftChild: -1, RightChild: -1})

	if nSamples < minSamplesLeaf || depth >= maxDepth {
		leafVal := 0.0
		if lossFunction == LossPinball {
			leafVal = weightedQuantileIndexed(sampleIdxs[start:end], data.Targets, data.Weights, quantile, &ws.QuantileScratch)
		} else {
			var sumW, sumWY float64
			for i := start; i < end; i++ {
				idx := sampleIdxs[i]
				w := data.Weights[idx]
				sumW += w
				sumWY += w * data.Targets[idx]
			}
			if sumW > 1e-9 {
				den := sumW
				if den < 1.0 {
					den = 1.0
				}
				leafVal = sumWY / den
			}
		}
		ctx.nodes[currIdx].LeafValue = clampLeafValue(leafVal, maxLeaf)
		return currIdx
	}

	var sumW, sumWY, sumWY2 float64
	for i := start; i < end; i++ {
		idx := sampleIdxs[i]
		w := data.Weights[idx]
		y := data.Targets[idx]
		sumW += w
		sumWY += w * y
		sumWY2 += w * y * y
	}
	if sumW <= 1e-9 {
		ctx.nodes[currIdx].LeafValue = 0.0
		return currIdx
	}
	var defaultLeafVal float64
	if lossFunction == LossPinball {
		defaultLeafVal = clampLeafValue(weightedQuantileIndexed(sampleIdxs[start:end], data.Targets, data.Weights, quantile, &ws.QuantileScratch), maxLeaf)
	} else {
		den := sumW
		if den < 1.0 {
			den = 1.0
		}
		defaultLeafVal = clampLeafValue(sumWY/den, maxLeaf)
	}
	errVal := sumWY2 - (sumWY*sumWY)/sumW
	if errVal <= 1e-9 || math.IsNaN(errVal) {
		ctx.nodes[currIdx].LeafValue = defaultLeafVal
		return currIdx
	}

	numFeatures := data.NumFeatures
	featuresToTry := int(math.Ceil(float64(numFeatures) * maxFeatures))
	if featuresToTry < 1 {
		featuresToTry = 1
	}

	perm := ws.PermBuf[:numFeatures]
	for i := 0; i < numFeatures; i++ {
		perm[i] = i
	}
	for i := numFeatures - 1; i > 0; i-- {
		j := rng.Intn(i + 1)
		perm[i], perm[j] = perm[j], perm[i]
	}

	bestFeature := -1
	bestVal := 0.0
	bestScore := math.MaxFloat64

	featuresChecked := 0
	for _, f := range perm {
		if featuresChecked >= featuresToTry {
			break
		}

		fOffset := f * data.NumSamples
		hasFinite := false
		var minF, maxF float64
		for i := start; i < end; i++ {
			v := data.Features[fOffset+sampleIdxs[i]]
			if math.IsNaN(v) || math.IsInf(v, 0) {
				continue
			}
			if !hasFinite {
				minF, maxF, hasFinite = v, v, true
			} else {
				if v < minF {
					minF = v
				}
				if v > maxF {
					maxF = v
				}
			}
		}

		if !hasFinite || minF == maxF {
			continue
		}

		featuresChecked++
		u := rng.Float64()
		var val float64
		if span := maxF - minF; math.IsInf(span, 0) {
			val = (1.0-u)*minF + u*maxF
		} else {
			val = minF + u*span
		}
		if math.IsNaN(val) || math.IsInf(val, 0) {
			continue
		}

		var sumWLeft, sumWYLeft, sumWY2Left float64
		var sumWRight, sumWYRight, sumWY2Right float64
		var countLeft, countRight int

		for i := start; i < end; i++ {
			idx := sampleIdxs[i]
			w := data.Weights[idx]
			y := data.Targets[idx]
			if data.Features[fOffset+idx] < val {
				sumWLeft += w
				sumWYLeft += w * y
				sumWY2Left += w * y * y
				countLeft++
			} else {
				sumWRight += w
				sumWYRight += w * y
				sumWY2Right += w * y * y
				countRight++
			}
		}

		if countLeft == 0 || countRight == 0 {
			continue
		}

		var errLeft, errRight float64
		if sumWLeft > 1e-9 {
			errLeft = sumWY2Left - (sumWYLeft*sumWYLeft)/sumWLeft
			if errLeft < 0 || math.IsNaN(errLeft) || math.IsInf(errLeft, 0) {
				errLeft = 0
			}
		}
		if sumWRight > 1e-9 {
			errRight = sumWY2Right - (sumWYRight*sumWYRight)/sumWRight
			if errRight < 0 || math.IsNaN(errRight) || math.IsInf(errRight, 0) {
				errRight = 0
			}
		}

		score := errLeft + errRight
		if math.IsNaN(score) || math.IsInf(score, 0) {
			continue
		}
		if score < bestScore {
			bestScore = score
			bestFeature = f
			bestVal = val
		}
	}

	if bestFeature == -1 {
		ctx.nodes[currIdx].LeafValue = defaultLeafVal
		return currIdx
	}

	mid := partitionSamplesInPlace(sampleIdxs, start, end, data.Features, bestFeature*data.NumSamples, bestVal)
	if mid == start || mid == end {
		ctx.nodes[currIdx].LeafValue = defaultLeafVal
		return currIdx
	}

	ctx.nodes[currIdx].SplitFeature = bestFeature
	ctx.nodes[currIdx].SplitValue = bestVal

	leftIdx := buildExtraTreeNodes(ctx, start, mid, depth+1)
	rightIdx := buildExtraTreeNodes(ctx, mid, end, depth+1)

	ctx.nodes[currIdx].LeftChild = leftIdx
	ctx.nodes[currIdx].RightChild = rightIdx

	return currIdx
}

func trainExtraTree(ws *TrainWorkspace, rng *rand.Rand, X []FeatureVector, Y []float64, W []float64, indices []int, depth int, maxDepth int, minSamplesLeaf int, maxFeatures float64, maxLeaf float64) []Node {
	data := ToColumnar(X, Y, W)
	sampleIdxs := make([]int, len(indices))
	copy(sampleIdxs, indices)
	ctx := extraTreeContext{
		ws:             ws,
		rng:            rng,
		data:           data,
		sampleIdxs:     sampleIdxs,
		maxDepth:       maxDepth,
		minSamplesLeaf: minSamplesLeaf,
		maxFeatures:    maxFeatures,
		maxLeaf:        maxLeaf,
		nodes:          make([]Node, 0, 64),
	}
	buildExtraTreeNodes(&ctx, 0, len(indices), depth)
	return ctx.nodes
}

// TrainExtraTreesColumnar fits an ExtraTrees regression ensemble on ColumnarDataset without per-iteration conversions.
func TrainExtraTreesColumnar(data ColumnarDataset, params ExtraTreesParams) []Tree {
	var trees []Tree
	validateQuantileParams(params.LossFunction, params.Quantile)
	data = prepareColumnarDataset(data, false)
	if data.NumSamples == 0 || params.Estimators <= 0 {
		return trees
	}
	maxLeaf := resolveMaxLeafValue(params.MaxLeafValue)
	trees = make([]Tree, 0, params.Estimators)
	rng := rand.New(rand.NewSource(42))

	ws := acquireWorkspace(data.NumSamples, data.NumFeatures)
	defer releaseWorkspace(ws)

	sampleIdxs := make([]int, data.NumSamples)
	minSamplesLeaf := params.MinSamplesLeaf
	if minSamplesLeaf < 1 {
		minSamplesLeaf = 1
	}

	for m := 0; m < params.Estimators; m++ {
		for i := range sampleIdxs {
			sampleIdxs[i] = i
		}

		ctx := extraTreeContext{
			ws:             ws,
			rng:            rng,
			data:           data,
			sampleIdxs:     sampleIdxs,
			maxDepth:       12,
			minSamplesLeaf: minSamplesLeaf,
			maxFeatures:    params.MaxFeatures,
			maxLeaf:        maxLeaf,
			nodes:          make([]Node, 0, 64),
			lossFunction:   params.LossFunction,
			quantile:       params.Quantile,
		}
		buildExtraTreeNodes(&ctx, 0, data.NumSamples, 0)
		trees = append(trees, Tree{Nodes: ctx.nodes})
	}

	return trees
}

// TrainExtraTrees fits an Extremely Randomized Trees (ExtraTrees) regression ensemble.
func TrainExtraTrees(X []FeatureVector, Y []float64, W []float64, params ExtraTreesParams) []Tree {
	if len(X) != len(Y) {
		panic(fmt.Sprintf("treeboost: length mismatch: len(X)=%d != len(Y)=%d", len(X), len(Y)))
	}
	if len(W) > 0 && len(W) != len(Y) {
		panic(fmt.Sprintf("treeboost: length mismatch: len(W)=%d != len(Y)=%d", len(W), len(Y)))
	}
	data := toColumnarUnbinned(X, Y, W)
	return TrainExtraTreesColumnar(data, params)
}
