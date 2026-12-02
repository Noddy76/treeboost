.PHONY: all test test-race bench generate vet check-license clean fuzz

FUZZTIME ?= 5s

all: check-license vet test

check-license:
	@echo "Checking license headers..."
	@missing=0; \
	for f in $$(git ls-files '*.go'); do \
		if ! grep -q "Licensed under the Apache License, Version 2.0" "$$f" || ! grep -q "Copyright 2026 James Grant" "$$f"; then \
			echo "Missing Apache 2.0 license header: $$f"; \
			missing=1; \
		fi; \
	done; \
	if [ $$missing -ne 0 ]; then \
		echo "License header check failed."; \
		exit 1; \
	fi; \
	echo "All Go source files contain valid license headers."

test:
	go test -v ./...

test-race:
	go test -v -race ./...

bench:
	go test -v -bench=. -benchmem ./...

fuzz:
	@echo "Running fuzz tests (fuzztime=$(FUZZTIME))..."
	go test -fuzz=FuzzFindBestHistogramSplit -fuzztime=$(FUZZTIME) .
	go test -fuzz=FuzzHistogramPartitionParity -fuzztime=$(FUZZTIME) .
	go test -fuzz=FuzzQuantizeDataset_SpecialFloats -fuzztime=$(FUZZTIME) .
	go test -fuzz=FuzzEvaluateTree -fuzztime=$(FUZZTIME) .
	go test -fuzz=FuzzModelDeserializationAndEvaluation -fuzztime=$(FUZZTIME) .
	go test -fuzz=FuzzTrainEnsembleWithWeights -fuzztime=$(FUZZTIME) .
	go test -fuzz=FuzzChronologicalCVWithOptions -fuzztime=$(FUZZTIME) .
	go test -fuzz=FuzzComputeSampleWeights -fuzztime=$(FUZZTIME) .
	go test -fuzz=FuzzHorizonBinAndIntervalPrediction -fuzztime=$(FUZZTIME) .
	go test -fuzz=FuzzSIMDWeightedSumParity -fuzztime=$(FUZZTIME) .
	go test -fuzz=FuzzWeightedQuantile -fuzztime=$(FUZZTIME) .
	go test -fuzz=FuzzPinballLoss -fuzztime=$(FUZZTIME) .
	go test -fuzz=FuzzTrainQuantileEnsemble -fuzztime=$(FUZZTIME) .
	go test -fuzz=FuzzQuantizeDataset_HistogramBinning -fuzztime=$(FUZZTIME) .
	go test -fuzz=FuzzEnsembleEarlyStopping -fuzztime=$(FUZZTIME) .
	go test -fuzz=FuzzColsampleFeatureSelection -fuzztime=$(FUZZTIME) .

generate:
	go generate ./...

vet:
	go vet ./...
	(cd cmd/gen_simd && go mod verify && go vet ./...)

clean:
	go clean -cache -testcache
