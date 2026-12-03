# Release v0.8.0: Exact Histogram-Partition Parity, L1-Resident Parallel Pooling, Modular GBDT Core, Atomic Persistence, and Lean SIMD Dependencies

## Overview & Motivation
`treeboost` v0.8.0 delivers a comprehensive correctness, performance, and maintainability upgrade addressing all 16 findings from a full codebase audit. It resolves subtle numerical bugs in histogram quantization, LightGBM leaf refitting, early stopping, ensemble weight normalization, and custom horizon binning; eliminates $O(N)$ per-worker pool churn in intra-tree parallelism via L1-cache-resident `splitScratch` buffers; decomposes the 2,111-LOC `ensemble.go` monolith into six focused, stack-allocated modules; isolates `cmd/gen_simd` into its own Go module so downstream consumers no longer inherit `avo` or `golang.org/x/tools`; wires contiguous AVX-512/AVX2 SIMD directly into LightGBM's per-tree root sum; and hardens `Model.SaveModel` with cross-platform atomic persistence.

---

## Key Capabilities & Algorithmic Implementations

### 1. Exact Histogram-vs-Partition Parity & LightGBM Leaf Accuracy (`P0-1`)
- Introduced a shared `histogramMidpoint(a, b)` helper (`a*0.5 + b*0.5`) across `QuantizeDataset`, `FindBestHistogramSplitReg`, `FindBestHistogramSplitWithCountsReg`, and `evaluateSymmetricFeatureSplitsBinned`.
- Refactored `QuantizeDataset` with finite-only sorting, exact distinct boundaries for low-cardinality/bimodal features, centered equal-frequency quantiles with massive-tie safeguards, and stack-allocated midpoint binary search (`-Inf -> bin 0`, `NaN/+Inf -> bin K-1`), establishing a 100% IEEE-754 bijection `bin(x) <= b <=> !NaN(x) && x < mids[b]` matching `partitionSamplesInPlace` and `EvaluateTree*`.
- LightGBM (`buildLeafwiseTree`) now enforces post-partition `MinChildSamples`, recomputes child `sumW`, `sumWY`, and `LeafValue` directly over partitioned `ws.SampleIdxs` ranges (0 heap allocations), and shrinks `leafwiseSplitCandidateResult` from **80 B to 32 B** (half a 64-byte cache line).

### 2. Early Stopping, Ensemble Weight Normalization & Horizon Bin Fixes (`P0-2`, `P0-3`, `P0-4`, `P2-4`)
- Fixed two early-stopping truncation bugs in both Symmetric and Leaf-wise GBDT trainers via unconditional post-loop `trees = trees[:bestIter+1]` (accurately returning `0` trees when `bestIter == -1` and dropping trailing degraded trees when iterations finish before patience exhausts).
- Unified overflow/underflow-safe `normalizeEnsembleWeights` inside `TrainEnsembleColumnar` (eliminating silent 33% under-prediction when `ExtraTrees.Estimators == 0`, while preserving intentional all-zero `[0, 0, 0]` weight ensembles) and added fail-fast validation for unknown `LossFunction`, negative/non-finite weights, and negative/non-finite `LearningRate`.
- Fixed `HorizonBinForLeadTime` (`NaN`/`<= 0 -> 0`) and `HorizonBinForLeadTimeWithBins` (full `slices.Equal` fast paths against immutable bin arrays so custom 6- or 8-bin schedules ending in `">48h"` / `">168h"` route accurately).
- Deduplicated interval offset clamping via `applyIntervalOffsets` (with `±math.MaxFloat64` finite overflow clamping) and pre-parsed custom horizon thresholds via `horizonBinResolver`.

### 3. L1-Resident `splitScratch` Parallel Pool & Unified Columnar Validation (`P1-1`, `P1-3`, `P2-3`)
- Added fixed-size `splitScratch` (`8,448 B <= 16 KB`, comfortably resident in 32 KB L1d cache with zero $O(N)$ slices) and `splitScratchPool`, anonymously embedded in `TrainWorkspace`.
- Replaced duplicated parallel loops with generic `evaluateFeaturesParallel` + `//go:noinline evaluateFeaturesParallelFanout` (0 sequential heap escapes verified via `-gcflags='-m=2'` and `testing.AllocsPerRun == 0`; deterministic bit-exact parity across `GOMAXPROCS`).
- Cut `BenchmarkIntraTreeParallelSplit_5000` allocations by **-68% to -71% B/op** (`-46%` allocs/op) and overall `BenchmarkGBDTTrainEnsemble` allocations by **-66.0%** (`17,434 -> 5,927 allocs/op`).
- Unified `validateColumnarDatasetErr` / `prepareColumnarDataset` across all four `*Columnar` entry points, removed dead 0%-covered unbinned GBDT fallbacks, fixed ExtraTrees finite-only `minF`/`maxF` scanning on `NaN`/`±Inf`/`[-1e308, +1e308]`, and resolved validation sets once unbinned via `toColumnarUnbinned`.

### 4. Modular Architecture, Atomic Persistence & CV Error Hygiene (`P1-2`, `P2-1`, `P2-5`, `P3-2`)
- Decomposed `ensemble.go` (2,111 LOC) into `workspace.go`, `gbdt.go`, `symmetric.go`, `leafwise.go`, `extratrees.go`, and `ensemble.go`, unifying the duplicated GBDT boosting loop into `trainBoostedTreesColumnar` with stack-allocated `treeBuildContext` and `extraTreeContext` (0 heap escapes).
- Hardened `Model.SaveModel` with cross-platform (Linux/macOS/Windows) atomic `CreateTemp -> Write -> Chmod -> Sync -> Close -> Rename`, tightened `Model.Validate` (`SplitFeature < -1`, `LearningRate < 0`, unknown `LossFunction`, non-finite horizon offsets), and added fail-fast `PredictBatch` buffer-divisibility validation.
- Updated `ChronologicalCVWithOptions` to return wrapped `error`s upfront for invalid `EnsembleConfig` / nested validation slices instead of panicking inside fold 1, while reusing `fvBuf` and sharing `computeRegressionMetrics`.
- Upgraded `ComputeSampleWeightsWithConfig` to overflow-safe Welford running mean and rescaled `log10` for extreme opposite-sign targets (`[-1e308, +1e308]`).

### 5. Lean SIMD Submodule, Hot-Path Wiring & Race-Free Test Seams (`P2-2`, `P3-1`, `P3-3`, `P3-4`)
- Isolated `cmd/gen_simd` into its own Go module (`cmd/gen_simd/go.mod`) so root `go.mod` depends solely on `golang.org/x/sys v0.30.0` (dropping `github.com/mmcloughlin/avo` and `golang.org/x/tools` from downstream dependency graphs).
- Pruned zero-caller indirect SIMD assembly/codegen (-817 LOC) and wired `computeWeightedSumContiguous` (verified **3.39× AVX2 speedup**, `57.4 GB/s`, 0 allocs) directly into LightGBM's per-tree root weighted sum (`leafwise.go`).
- Eliminated all mutable package-global SIMD CPU flags in favor of immutable `hostHasAVX2`/`hostHasAVX512`/`hostSIMDMode` and stateless `computeWeightedSumContiguousWithMode`, enabling safe `t.Parallel()` execution that reduced `go test -race ./...` wall time from `186.5s` to **`12.6s`**.

---

## Breaking Changes & Invariants
- **100% Go API / Signature Backward Compatible with `v0.7.0`:** All exported types, methods, function signatures, and JSON model schemas are preserved (`TrainWorkspace.SplitBuf` is retained as a deprecated unallocated field for struct compatibility).
- **Stricter Validation & Bugfix Behavioral Notes:**
  - Invalid `LossFunction` strings (outside `""`, `"mse"`, `"pinball"`), negative/non-finite ensemble weights or learning rates, `SplitFeature < -1`, and non-divisible non-empty `PredictBatch` buffers now fail fast instead of silently coercing or misaligning data.
  - Corrected `P0-1`/`P0-2`/`P0-3` behavior fixes previously silent numerical bugs (e.g., early stopping now returns `0` trees when `bestIter == -1` instead of keeping worsening trees; disabling `ExtraTrees` on `DefaultEnsembleConfig()` no longer shrinks predictions by 33%). Downstream test fixtures that relied on pre-fix numerical outputs may need minor threshold updates upon upgrading.
- **Pure-Go, Zero-CGO (`CGO_ENABLED=0`):** Verified on Linux `amd64`, cross-compiled for `windows/amd64` and `linux/arm64`.
- **Zero-Allocation Inner Loops & Quantile Monotonicity:** Verified via `-gcflags='-m=2'`, `testing.AllocsPerRun == 0`, and `0 / 1000` quantile monotonicity violations (`Q10 <= Q50 <= Q90`).

---

## Testing & Verification Scorecard
- **License Headers:** Pass (`make check-license`).
- **Formatting & Static Analysis:** Clean (`gofmt -s -w .`, `go vet ./...`, `(cd cmd/gen_simd && go mod verify && go vet ./...)`).
- **Assembly Generation Parity:** Verified deterministic (`go generate ./... && git diff --exit-code weighted_sum_amd64.s`).
- **Full Race-Detector Test Suite:** 100% pass (`go test -v -race ./...` in **`12.56s`**, 0 data races).
- **Statement Coverage:** **`93.3%`** of statements (up from `84.4%` in `v0.7.0`; `100.0%` on `evaluateFeaturesParallel`, `evaluateFeaturesParallelFanout`, `validateColumnarDatasetErr`, and `prepareColumnarDataset`).
- **Adversarial Fuzz Testing (`make fuzz FUZZTIME=5s`):** All **16 / 16** fuzz targets passed cleanly across **25,803,943 total executions** (`0` failures, `0` panics), including `FuzzSIMDWeightedSumParity` (`2.27M` execs) and strengthened exact-parity `FuzzHistogramPartitionParity` (`505K` execs).
- **SIMD & CPU Cache Benchmarks (Xeon E5-2699 v3, median of 3):**
  - `BenchmarkDispatchedContiguous`: AVX2 `285.5 ns/op` (`57.4 GB/s`, `0 allocs`) vs. Scalar `967.2 ns/op` (`16.9 GB/s`) — **3.39× speedup**.
  - `BenchmarkGBDTTrainEnsemble`: `5,927 allocs/op` (**-66.0%** vs. `17,434` baseline).
  - `BenchmarkGBDTPredict`: `7.61 µs/op`, `0 B/op`, `0 allocs/op`.
- **Downstream Non-Regression Verification:**
  - `agilecast`: All 32 packages pass cleanly (`go test ./...`).
  - `optigrid`: All 17 packages pass cleanly (`go test ./...`).

---

## Installation
```bash
go get github.com/Noddy76/treeboost@v0.8.0
```
