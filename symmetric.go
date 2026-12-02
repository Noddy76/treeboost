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

// CatBoostParams holds hyperparameters for Symmetric GBDT (obliviated trees).
// Reference: https://en.wikipedia.org/wiki/CatBoost
type CatBoostParams struct {
	Depth                 int             `json:"depth"`
	Iterations            int             `json:"iterations"`
	LearningRate          float64         `json:"learning_rate"`
	L2LeafReg             float64         `json:"l2_leaf_reg"`
	MaxLeafValue          float64         `json:"max_leaf_value,omitempty"`
	LossFunction          string          `json:"loss_function,omitempty"`
	Quantile              float64         `json:"quantile,omitempty"`
	ColsampleByTree       float64         `json:"colsample_bytree,omitempty"`
	ColsampleByNode       float64         `json:"colsample_bynode,omitempty"`
	EarlyStoppingPatience int             `json:"early_stopping_patience,omitempty"`
	ValidationData        ColumnarDataset `json:"-"`
	ValidationX           []FeatureVector `json:"-"`
	ValidationY           []float64       `json:"-"`
	ValidationW           []float64       `json:"-"`
}
type splitCandidateResult struct {
	feature int
	val     float64
	score   float64
}

type symmetricSplitCtx struct {
	data       ColumnarDataset
	levelStart int
	levelEnd   int
	ranges     []nodeRange
	sampleIdxs []int
	lambda     float64
}

func evalSymmetricFeature(ctx symmetricSplitCtx, f int, scratch *splitScratch) splitCandidateResult {
	return evaluateSymmetricFeatureSplitsBinned(ctx.data, f, ctx.levelStart, ctx.levelEnd, ctx.ranges, ctx.sampleIdxs, ctx.lambda, scratch)
}

func isBetterSymmetricSplit(cand, cur splitCandidateResult) bool {
	return cand.feature != -1 && cand.score < cur.score
}

// evaluateSymmetricFeatureSplitsBinned finds the level-optimal oblivious split threshold for feature f
// over all active nodes [levelStart, levelEnd) using quantized histograms.
//
// For every non-empty node a histogram over that node's samples is accumulated and swept once across the
// bin boundaries, adding the node's L2-regularized negative gain
//
//	-(leftWY^2/(leftW+lambda) + rightWY^2/(rightW+lambda))
//
// into scratch.LevelScore[b]. The boundary b minimizing the level-wide sum is selected. This is mathematically
// identical to holding a histogram per node and sweeping all nodes together, but reuses a single histogram,
// so memory stays O(bins) instead of O(2^depth * bins) and the hot path never allocates or scans raw floats.
func evaluateSymmetricFeatureSplitsBinned(
	data ColumnarDataset,
	f int,
	levelStart, levelEnd int,
	ranges []nodeRange,
	sampleIdxs []int,
	lambda float64,
	scratch *splitScratch,
) splitCandidateResult {
	res := splitCandidateResult{feature: -1, val: 0.0, score: math.MaxFloat64}
	if len(data.Binned.Bins) == 0 || f < 0 || f >= len(data.Binned.BinBoundaries) {
		return res
	}
	boundaries := data.Binned.BinBoundaries[f]
	numBins := len(boundaries)
	if numBins > len(scratch.Hist.SumW) {
		numBins = len(scratch.Hist.SumW)
	}
	if numBins <= 1 {
		return res
	}
	fOffset := f * data.NumSamples

	for b := 0; b < numBins-1; b++ {
		scratch.LevelScore[b] = 0.0
		scratch.LevelHasSplit[b] = false
	}

	for nIdx := levelStart; nIdx < levelEnd; nIdx++ {
		r := ranges[nIdx]
		if r.end-r.start == 0 {
			continue
		}
		BuildHistogramSlice(data.Binned.Bins, fOffset, data.Weights, data.Targets, sampleIdxs, r.start, r.end, &scratch.Hist)

		var totalW, totalWY float64
		var totalCount int
		for b := 0; b < numBins; b++ {
			totalW += scratch.Hist.SumW[b]
			totalWY += scratch.Hist.SumWY[b]
			totalCount += scratch.Hist.Count[b]
		}

		var leftW, leftWY float64
		var leftCount int
		for b := 0; b < numBins-1; b++ {
			leftW += scratch.Hist.SumW[b]
			leftWY += scratch.Hist.SumWY[b]
			leftCount += scratch.Hist.Count[b]

			if leftCount > 0 && totalCount-leftCount > 0 {
				scratch.LevelHasSplit[b] = true
			}

			rightW := totalW - leftW
			if rightW < 0.0 {
				rightW = 0.0
			}
			rightWY := totalWY - leftWY

			var gain float64
			if denom := leftW + lambda; denom > 1e-9 {
				gain += leftWY * leftWY / denom
			}
			if denom := rightW + lambda; denom > 1e-9 {
				gain += rightWY * rightWY / denom
			}
			scratch.LevelScore[b] -= gain
		}
	}

	for b := 0; b < numBins-1; b++ {
		score := scratch.LevelScore[b]
		if !scratch.LevelHasSplit[b] || math.IsNaN(score) || math.IsInf(score, 0) || score >= res.score {
			continue
		}
		val := histogramMidpoint(boundaries[b], boundaries[b+1])
		if math.IsNaN(val) || math.IsInf(val, 0) {
			continue
		}
		res.score = score
		res.feature = f
		res.val = val
	}
	return res
}

func trainSymmetricTreeColumnarWithColsample(ws *TrainWorkspace, data ColumnarDataset, depth int, lambda float64, maxLeaf float64, lossFunction string, quantile float64, residuals []float64, colsampleByNode float64, treeFeatures []int, rng *rand.Rand) []Node {
	if depth < 0 {
		depth = 0
	} else if depth > 16 {
		depth = 16
	}
	if lambda < 0.0 || math.IsNaN(lambda) || math.IsInf(lambda, 0) {
		lambda = 0.0
	}
	if data.NumSamples > 0 && len(data.Weights) == 0 {
		weights := make([]float64, data.NumSamples)
		for i := range weights {
			weights[i] = 1.0
		}
		data.Weights = weights
	}
	numNodes := (1 << (depth + 1)) - 1
	nodes := make([]Node, numNodes)
	for i := range nodes {
		nodes[i] = Node{NodeID: i, SplitFeature: -1}
	}

	if cap(ws.Ranges) < numNodes {
		ws.Ranges = make([]nodeRange, numNodes)
	} else {
		ws.Ranges = ws.Ranges[:numNodes]
	}

	for i := 0; i < data.NumSamples; i++ {
		ws.SampleIdxs[i] = i
	}
	ws.Ranges[0] = nodeRange{start: 0, end: data.NumSamples}

	// Prepare tree-level feature candidates
	activeFeatures := treeFeatures
	if len(activeFeatures) == 0 {
		if cap(ws.PermBuf) < data.NumFeatures {
			ws.PermBuf = make([]int, data.NumFeatures)
		} else {
			ws.PermBuf = ws.PermBuf[:data.NumFeatures]
		}
		for i := 0; i < data.NumFeatures; i++ {
			ws.PermBuf[i] = i
		}
		activeFeatures = ws.PermBuf
	}

	actualDepth := depth
	for d := 0; d < depth; d++ {
		levelStart := (1 << d) - 1
		levelEnd := (1 << (d + 1)) - 1

		// Subsample features per node/level if colsampleByNode < 1.0
		evalFeatures := activeFeatures
		if colsampleByNode > 0.0 && colsampleByNode < 1.0 && rng != nil {
			evalFeatures = sampleFeatures(activeFeatures, colsampleByNode, ws.NodeFeatureIdxs, ws.PermBuf, rng)
		}

		best := evaluateFeaturesParallel(
			data.NumSamples,
			evalFeatures,
			&ws.splitScratch,
			symmetricSplitCtx{
				data:       data,
				levelStart: levelStart,
				levelEnd:   levelEnd,
				ranges:     ws.Ranges,
				sampleIdxs: ws.SampleIdxs,
				lambda:     lambda,
			},
			splitCandidateResult{feature: -1, val: 0.0, score: math.MaxFloat64},
			evalSymmetricFeature,
			isBetterSymmetricSplit,
		)
		bestFeature := best.feature
		bestVal := best.val

		if bestFeature == -1 {
			actualDepth = d
			break
		}

		fOffset := bestFeature * data.NumSamples
		for nIdx := levelStart; nIdx < levelEnd; nIdx++ {
			nodes[nIdx].SplitFeature = bestFeature
			nodes[nIdx].SplitValue = bestVal
			nodes[nIdx].LeftChild = 2*nIdx + 1
			nodes[nIdx].RightChild = 2*nIdx + 2

			r := ws.Ranges[nIdx]
			if r.end-r.start == 0 {
				ws.Ranges[2*nIdx+1] = nodeRange{start: r.start, end: r.start}
				ws.Ranges[2*nIdx+2] = nodeRange{start: r.start, end: r.start}
				continue
			}

			mid := partitionSamplesInPlace(ws.SampleIdxs, r.start, r.end, data.Features, fOffset, bestVal)
			ws.Ranges[2*nIdx+1] = nodeRange{start: r.start, end: mid}
			ws.Ranges[2*nIdx+2] = nodeRange{start: mid, end: r.end}
		}
	}

	leafStart := (1 << actualDepth) - 1
	leafEnd := (1 << (actualDepth + 1)) - 1
	nodes = nodes[:leafEnd]
	for nIdx := leafStart; nIdx < leafEnd; nIdx++ {
		r := ws.Ranges[nIdx]
		nodes[nIdx].SplitFeature = -1
		if r.end-r.start == 0 {
			nodes[nIdx].LeafValue = 0.0
			continue
		}
		if lossFunction == LossPinball && len(residuals) > 0 {
			var sumW float64
			for i := r.start; i < r.end; i++ {
				idx := ws.SampleIdxs[i]
				sumW += data.Weights[idx]
			}
			leafVal := 0.0
			if sumW+lambda > 1e-9 {
				qVal := weightedQuantileIndexed(ws.SampleIdxs[r.start:r.end], residuals, data.Weights, quantile, &ws.QuantileScratch)
				leafVal = (sumW / (sumW + lambda)) * qVal
			}
			nodes[nIdx].LeafValue = clampLeafValue(leafVal, maxLeaf)
		} else {
			var sumWY, sumW float64
			for i := r.start; i < r.end; i++ {
				idx := ws.SampleIdxs[i]
				sumWY += data.Weights[idx] * data.Targets[idx]
				sumW += data.Weights[idx]
			}
			leafVal := 0.0
			if sumW+lambda > 1e-9 {
				leafVal = sumWY / (sumW + lambda)
			}
			nodes[nIdx].LeafValue = clampLeafValue(leafVal, maxLeaf)
		}
	}

	var prune func(curr int)
	prune = func(curr int) {
		if curr >= len(nodes) {
			return
		}
		node := &nodes[curr]
		if node.SplitFeature == -1 {
			return
		}
		prune(node.LeftChild)
		prune(node.RightChild)
		if node.LeftChild < len(nodes) && node.RightChild < len(nodes) {
			leftNode := nodes[node.LeftChild]
			rightNode := nodes[node.RightChild]
			if leftNode.SplitFeature == -1 && rightNode.SplitFeature == -1 && leftNode.LeafValue == 0.0 && rightNode.LeafValue == 0.0 {
				node.SplitFeature = -1
				node.LeafValue = 0.0
			}
		}
	}
	prune(0)

	return nodes
}

func trainSymmetricTreeColumnar(ws *TrainWorkspace, data ColumnarDataset, depth int, lambda float64, maxLeaf float64, lossFunction string, quantile float64, residuals []float64) []Node {
	return trainSymmetricTreeColumnarWithColsample(ws, data, depth, lambda, maxLeaf, lossFunction, quantile, residuals, 1.0, nil, nil)
}

func trainSymmetricTree(ws *TrainWorkspace, X []FeatureVector, Y []float64, W []float64, depth int, lambda float64, maxLeaf float64) []Node {
	data := ToColumnar(X, Y, W)
	return trainSymmetricTreeColumnar(ws, data, depth, lambda, maxLeaf, "", 0.0, nil)
}

// TrainSymmetricGBDTColumnar fits a CatBoost-style GBDT on ColumnarDataset without per-iteration conversions.
func TrainSymmetricGBDTColumnar(data ColumnarDataset, params CatBoostParams) ([]Tree, float64) {
	validateQuantileParams(params.LossFunction, params.Quantile)
	validateLearningRate("learning_rate", params.LearningRate)
	validateEarlyStopping(params.EarlyStoppingPatience)
	colsampleByTree := resolveColsample("colsample_bytree", params.ColsampleByTree)
	colsampleByNode := resolveColsample("colsample_bynode", params.ColsampleByNode)

	data = prepareColumnarDataset(data, true)
	n := data.NumSamples
	if n == 0 {
		return nil, 0.0
	}
	maxLeaf := resolveMaxLeafValue(params.MaxLeafValue)
	baseValue := 0.0
	if params.LossFunction == LossPinball {
		baseValue = WeightedQuantile(data.Targets, data.Weights, params.Quantile)
	} else {
		sumW, sumWY := computeWeightedSumContiguous(data.Weights, data.Targets)
		if sumW > 1e-9 {
			baseValue = sumWY / sumW
		}
	}
	baseValue = clampLeafValue(baseValue, maxLeaf)

	if params.Iterations <= 0 {
		return nil, baseValue
	}

	valData := resolveValidationColumnar(data, params.ValidationData, params.ValidationX, params.ValidationY, params.ValidationW)
	useEarlyStopping := params.EarlyStoppingPatience > 0 && valData.NumSamples > 0

	var valPreds []float64
	bestValLoss := math.MaxFloat64
	bestIter := -1
	patienceCount := 0

	if useEarlyStopping {
		valPreds = make([]float64, valData.NumSamples)
		for i := 0; i < valData.NumSamples; i++ {
			valPreds[i] = baseValue
		}
		bestValLoss = computeValidationLoss(valData, valPreds, params.LossFunction == LossPinball, params.Quantile)
	}

	preds := make([]float64, n)
	for i := 0; i < n; i++ {
		preds[i] = baseValue
	}

	trees := make([]Tree, 0, params.Iterations)
	residuals := make([]float64, n)
	var gradients []float64
	isPinball := params.LossFunction == LossPinball
	if isPinball {
		gradients = make([]float64, n)
	}

	ws := acquireWorkspace(data.NumSamples, data.NumFeatures)
	defer releaseWorkspace(ws)

	rng := rand.New(rand.NewSource(42))
	allFeatures := make([]int, data.NumFeatures)
	for i := 0; i < data.NumFeatures; i++ {
		allFeatures[i] = i
	}

	iterData := data
	for m := 0; m < params.Iterations; m++ {
		for i := 0; i < n; i++ {
			residuals[i] = data.Targets[i] - preds[i]
		}
		if isPinball {
			q := params.Quantile
			for i := 0; i < n; i++ {
				r := residuals[i]
				if r > 0 {
					gradients[i] = q
				} else if r < 0 {
					gradients[i] = q - 1.0
				} else {
					gradients[i] = 0.0
				}
			}
			iterData.Targets = gradients
		} else {
			iterData.Targets = residuals
		}

		// Feature subsampling per tree
		treeFeatures := allFeatures
		if colsampleByTree > 0.0 && colsampleByTree < 1.0 {
			treeFeatures = sampleFeatures(allFeatures, colsampleByTree, ws.TreeFeatureIdxs, ws.PermBuf, rng)
		}

		treeNodes := trainSymmetricTreeColumnarWithColsample(ws, iterData, params.Depth, params.L2LeafReg, maxLeaf, params.LossFunction, params.Quantile, residuals, colsampleByNode, treeFeatures, rng)
		trees = append(trees, Tree{Nodes: treeNodes})

		for i := 0; i < n; i++ {
			preds[i] += params.LearningRate * EvaluateTreeColumnar(treeNodes, iterData, i)
		}

		if useEarlyStopping {
			for i := 0; i < valData.NumSamples; i++ {
				valPreds[i] += params.LearningRate * EvaluateTreeColumnar(treeNodes, valData, i)
			}
			valLoss := computeValidationLoss(valData, valPreds, isPinball, params.Quantile)
			if valLoss < bestValLoss-1e-12 {
				bestValLoss = valLoss
				bestIter = m
				patienceCount = 0
			} else {
				patienceCount++
				if patienceCount >= params.EarlyStoppingPatience {
					break
				}
			}
		}
	}

	if useEarlyStopping {
		trees = trees[:bestIter+1]
	}

	return trees, baseValue
}

// TrainSymmetricGBDT fits a symmetric (CatBoost-style) gradient boosted decision tree ensemble.
func TrainSymmetricGBDT(X []FeatureVector, Y []float64, W []float64, params CatBoostParams) ([]Tree, float64) {
	if len(X) != len(Y) {
		panic(fmt.Sprintf("treeboost: length mismatch: len(X)=%d != len(Y)=%d", len(X), len(Y)))
	}
	if len(W) > 0 && len(W) != len(Y) {
		panic(fmt.Sprintf("treeboost: length mismatch: len(W)=%d != len(Y)=%d", len(W), len(Y)))
	}
	data := ToColumnar(X, Y, W)
	return TrainSymmetricGBDTColumnar(data, params)
}
