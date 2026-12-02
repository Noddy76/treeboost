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

// LightGBMParams holds hyperparameters for Leaf-wise GBDT (best-first tree growth).
// Reference: https://en.wikipedia.org/wiki/LightGBM
type LightGBMParams struct {
	MaxDepth              int             `json:"max_depth"`
	MaxLeaves             int             `json:"max_leaves"`
	MinChildSamples       int             `json:"min_child_samples"`
	Estimators            int             `json:"estimators"`
	LearningRate          float64         `json:"learning_rate"`
	L2LeafReg             float64         `json:"l2_leaf_reg"` // L2 leaf regularization parameter (lambda >= 0.0)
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
type lgbBuildNode struct {
	nodeID       int
	depth        int
	start        int
	end          int
	splitFeature int
	splitValue   float64
	leftChild    int
	rightChild   int
	leafValue    float64
	sumW         float64
	sumWY        float64
}

type leafwiseSplitCandidateResult struct {
	gain      float64
	val       float64
	activeIdx int
	feature   int
}

type leafwiseSplitCtx struct {
	data            ColumnarDataset
	activeLeaves    []int
	buildNodes      []lgbBuildNode
	sampleIdxs      []int
	maxDepth        int
	minChildSamples int
	lambda          float64
}

func evalLeafwiseFeature(ctx leafwiseSplitCtx, f int, scratch *splitScratch) leafwiseSplitCandidateResult {
	return evaluateLeafwiseFeatureSplits(ctx.data, f, ctx.activeLeaves, ctx.buildNodes, ctx.sampleIdxs, ctx.maxDepth, ctx.minChildSamples, ctx.lambda, scratch)
}

func isBetterLeafwiseSplit(cand, cur leafwiseSplitCandidateResult) bool {
	return cand.activeIdx != -1 && cand.gain > cur.gain
}

func evaluateLeafwiseFeatureSplits(
	data ColumnarDataset,
	f int,
	activeLeaves []int,
	buildNodes []lgbBuildNode,
	sampleIdxs []int,
	maxDepth int,
	minChildSamples int,
	lambda float64,
	scratch *splitScratch,
) leafwiseSplitCandidateResult {
	res := leafwiseSplitCandidateResult{gain: -1.0, activeIdx: -1, feature: -1}
	if len(data.Binned.Bins) == 0 || f < 0 || f >= len(data.Binned.BinBoundaries) {
		return res
	}
	fOffset := f * data.NumSamples

	for i, nodeIdx := range activeLeaves {
		leaf := &buildNodes[nodeIdx]
		nSamples := leaf.end - leaf.start
		if leaf.depth >= maxDepth || nSamples < minChildSamples*2 {
			continue
		}

		BuildHistogramSlice(data.Binned.Bins, fOffset, data.Weights, data.Targets, sampleIdxs, leaf.start, leaf.end, &scratch.Hist)
		val, _, leftW, leftWY, rightW, rightWY, ok := FindBestHistogramSplitWithCountsReg(
			&scratch.Hist, data.Binned.BinBoundaries[f], leaf.sumW, leaf.sumWY, nSamples, minChildSamples, lambda)
		if !ok {
			continue
		}

		parentGain := 0.0
		if leaf.sumW+lambda > 1e-9 {
			parentGain = (leaf.sumWY * leaf.sumWY) / (leaf.sumW + lambda)
		}
		gain := (leftWY*leftWY/(leftW+lambda) + rightWY*rightWY/(rightW+lambda)) - parentGain
		if math.IsNaN(gain) || math.IsInf(gain, 0) {
			continue
		}

		if gain > res.gain {
			res.gain = gain
			res.activeIdx = i
			res.feature = f
			res.val = val
		}
	}
	return res
}

func trainLeafwiseTreeColumnarWithColsample(ws *TrainWorkspace, data ColumnarDataset, maxDepth int, maxLeaves int, minChildSamples int, lambda float64, maxLeaf float64, lossFunction string, quantile float64, residuals []float64, colsampleByNode float64, treeFeatures []int, rng *rand.Rand) []Node {
	if maxDepth < 0 {
		maxDepth = 0
	}
	if maxLeaves < 2 {
		maxLeaves = 2
	}
	if minChildSamples < 1 {
		minChildSamples = 1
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
	for i := 0; i < data.NumSamples; i++ {
		ws.SampleIdxs[i] = i
	}

	var sumW, sumWY float64
	for i := 0; i < data.NumSamples; i++ {
		w := data.Weights[i]
		y := data.Targets[i]
		sumW += w
		sumWY += w * y
	}

	meanRoot := 0.0
	if sumW+lambda > 1e-9 {
		meanRoot = sumWY / (sumW + lambda)
	}
	meanRoot = clampLeafValue(meanRoot, maxLeaf)

	buildNodes := make([]lgbBuildNode, 0, maxLeaves*2+1)
	buildNodes = append(buildNodes, lgbBuildNode{
		nodeID:       0,
		depth:        0,
		start:        0,
		end:          data.NumSamples,
		splitFeature: -1,
		leftChild:    -1,
		rightChild:   -1,
		leafValue:    meanRoot,
		sumW:         sumW,
		sumWY:        sumWY,
	})

	activeLeaves := []int{0}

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

	for len(activeLeaves) < maxLeaves {
		// Subsample features per node split if colsampleByNode < 1.0
		evalFeatures := activeFeatures
		if colsampleByNode > 0.0 && colsampleByNode < 1.0 && rng != nil {
			evalFeatures = sampleFeatures(activeFeatures, colsampleByNode, ws.NodeFeatureIdxs, ws.PermBuf, rng)
		}

		best := evaluateFeaturesParallel(
			data.NumSamples,
			evalFeatures,
			&ws.splitScratch,
			leafwiseSplitCtx{
				data:            data,
				activeLeaves:    activeLeaves,
				buildNodes:      buildNodes,
				sampleIdxs:      ws.SampleIdxs,
				maxDepth:        maxDepth,
				minChildSamples: minChildSamples,
				lambda:          lambda,
			},
			leafwiseSplitCandidateResult{gain: -1.0, activeIdx: -1, feature: -1},
			evalLeafwiseFeature,
			isBetterLeafwiseSplit,
		)
		bestActiveIdx := best.activeIdx
		bestGain := best.gain
		bestF := best.feature
		bestVal := best.val

		if bestActiveIdx == -1 || bestGain <= 1e-9 {
			break
		}

		parentIdx := activeLeaves[bestActiveIdx]
		parent := &buildNodes[parentIdx]
		parentStart, parentEnd, parentDepth := parent.start, parent.end, parent.depth

		mid := partitionSamplesInPlace(ws.SampleIdxs, parentStart, parentEnd, data.Features, bestF*data.NumSamples, bestVal)
		if mid-parentStart < minChildSamples || parentEnd-mid < minChildSamples {
			// Partitioning could not divide samples into children satisfying minChildSamples
			// (e.g. constant feature values or misaligned caller-supplied pre-binned matrix).
			// Do not corrupt parent node; keep it as a leaf and remove from active list.
			activeLeaves = append(activeLeaves[:bestActiveIdx], activeLeaves[bestActiveIdx+1:]...)
			continue
		}

		var leftW, leftWY float64
		for i := parentStart; i < mid; i++ {
			idx := ws.SampleIdxs[i]
			w := data.Weights[idx]
			leftW += w
			leftWY += w * data.Targets[idx]
		}
		var rightW, rightWY float64
		for i := mid; i < parentEnd; i++ {
			idx := ws.SampleIdxs[i]
			w := data.Weights[idx]
			rightW += w
			rightWY += w * data.Targets[idx]
		}

		leftLeafVal := 0.0
		if leftW+lambda > 1e-9 {
			leftLeafVal = leftWY / (leftW + lambda)
		}
		leftLeafVal = clampLeafValue(leftLeafVal, maxLeaf)

		rightLeafVal := 0.0
		if rightW+lambda > 1e-9 {
			rightLeafVal = rightWY / (rightW + lambda)
		}
		rightLeafVal = clampLeafValue(rightLeafVal, maxLeaf)

		parent.splitFeature = bestF
		parent.splitValue = bestVal

		leftNodeID := len(buildNodes)
		rightNodeID := len(buildNodes) + 1

		parent.leftChild = leftNodeID
		parent.rightChild = rightNodeID

		buildNodes = append(buildNodes,
			lgbBuildNode{
				nodeID:       leftNodeID,
				depth:        parentDepth + 1,
				start:        parentStart,
				end:          mid,
				splitFeature: -1,
				leftChild:    -1,
				rightChild:   -1,
				leafValue:    leftLeafVal,
				sumW:         leftW,
				sumWY:        leftWY,
			},
			lgbBuildNode{
				nodeID:       rightNodeID,
				depth:        parentDepth + 1,
				start:        mid,
				end:          parentEnd,
				splitFeature: -1,
				leftChild:    -1,
				rightChild:   -1,
				leafValue:    rightLeafVal,
				sumW:         rightW,
				sumWY:        rightWY,
			},
		)

		activeLeaves = append(activeLeaves[:bestActiveIdx], activeLeaves[bestActiveIdx+1:]...)
		activeLeaves = append(activeLeaves, leftNodeID, rightNodeID)
	}

	nodes := make([]Node, len(buildNodes))
	for i, bn := range buildNodes {
		leafVal := bn.leafValue
		if bn.splitFeature == -1 && lossFunction == LossPinball && len(residuals) > 0 {
			if bn.end-bn.start == 0 {
				leafVal = 0.0
			} else {
				var sumW float64
				for j := bn.start; j < bn.end; j++ {
					idx := ws.SampleIdxs[j]
					sumW += data.Weights[idx]
				}
				if sumW+lambda > 1e-9 {
					qVal := weightedQuantileIndexed(ws.SampleIdxs[bn.start:bn.end], residuals, data.Weights, quantile, &ws.QuantileScratch)
					leafVal = (sumW / (sumW + lambda)) * qVal
				} else {
					leafVal = 0.0
				}
			}
		}
		nodes[i] = Node{
			NodeID:       bn.nodeID,
			SplitFeature: bn.splitFeature,
			SplitValue:   bn.splitValue,
			LeafValue:    clampLeafValue(leafVal, maxLeaf),
			LeftChild:    bn.leftChild,
			RightChild:   bn.rightChild,
		}
	}

	return nodes
}

func trainLeafwiseTreeColumnar(ws *TrainWorkspace, data ColumnarDataset, maxDepth int, maxLeaves int, minChildSamples int, lambda float64, maxLeaf float64, lossFunction string, quantile float64, residuals []float64) []Node {
	return trainLeafwiseTreeColumnarWithColsample(ws, data, maxDepth, maxLeaves, minChildSamples, lambda, maxLeaf, lossFunction, quantile, residuals, 1.0, nil, nil)
}

func trainLeafwiseTree(ws *TrainWorkspace, X []FeatureVector, Y []float64, W []float64, maxDepth int, maxLeaves int, minChildSamples int, lambda float64, maxLeaf float64) []Node {
	data := ToColumnar(X, Y, W)
	return trainLeafwiseTreeColumnar(ws, data, maxDepth, maxLeaves, minChildSamples, lambda, maxLeaf, "", 0.0, nil)
}

// TrainLeafwiseGBDTColumnar fits a leaf-wise GBDT on ColumnarDataset without per-iteration conversions.
func TrainLeafwiseGBDTColumnar(data ColumnarDataset, params LightGBMParams) ([]Tree, float64) {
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

	if params.Estimators <= 0 {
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

	trees := make([]Tree, 0, params.Estimators)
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
	for m := 0; m < params.Estimators; m++ {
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

		treeNodes := trainLeafwiseTreeColumnarWithColsample(ws, iterData, params.MaxDepth, params.MaxLeaves, params.MinChildSamples, params.L2LeafReg, maxLeaf, params.LossFunction, params.Quantile, residuals, colsampleByNode, treeFeatures, rng)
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

// TrainLeafwiseGBDT fits a leaf-wise (LightGBM-style) gradient boosted decision tree ensemble.
func TrainLeafwiseGBDT(X []FeatureVector, Y []float64, W []float64, params LightGBMParams) ([]Tree, float64) {
	if len(X) != len(Y) {
		panic(fmt.Sprintf("treeboost: length mismatch: len(X)=%d != len(Y)=%d", len(X), len(Y)))
	}
	if len(W) > 0 && len(W) != len(Y) {
		panic(fmt.Sprintf("treeboost: length mismatch: len(W)=%d != len(Y)=%d", len(W), len(Y)))
	}
	data := ToColumnar(X, Y, W)
	return TrainLeafwiseGBDTColumnar(data, params)
}
