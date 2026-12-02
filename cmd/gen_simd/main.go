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

package main

import (
	. "github.com/mmcloughlin/avo/build"
	. "github.com/mmcloughlin/avo/operand"
)

func generateWeightedSumContiguousAVX2() {
	TEXT("computeWeightedSumContiguousAVX2", NOSPLIT, "func(W []float64, Y []float64) (sumW, sumWY float64)")
	Doc("computeWeightedSumContiguousAVX2 computes sumW and sumWY using AVX2 FMA 256-bit SIMD instructions over contiguous memory.")

	wPtr := Load(Param("W").Base(), GP64())
	yPtr := Load(Param("Y").Base(), GP64())
	wLen := Load(Param("W").Len(), GP64())
	yLen := Load(Param("Y").Len(), GP64())

	n := GP64()
	MOVQ(wLen, n)
	CMPQ(yLen, n)
	CMOVQLT(yLen, n)

	sumW0 := YMM()
	sumW1 := YMM()
	sumWY0 := YMM()
	sumWY1 := YMM()

	VZEROUPPER()
	VXORPD(sumW0, sumW0, sumW0)
	VXORPD(sumW1, sumW1, sumW1)
	VXORPD(sumWY0, sumWY0, sumWY0)
	VXORPD(sumWY1, sumWY1, sumWY1)

	idx := GP64()
	XORQ(idx, idx)

	rem8 := GP64()
	MOVQ(n, rem8)
	CMPQ(rem8, U8(8))
	JLT(LabelRef("loop4_check"))

	Label("loop8")
	wVec0 := YMM()
	yVec0 := YMM()
	wVec1 := YMM()
	yVec1 := YMM()

	VMOVUPD(Mem{Base: wPtr, Index: idx, Scale: 8, Disp: 0}, wVec0)
	VMOVUPD(Mem{Base: yPtr, Index: idx, Scale: 8, Disp: 0}, yVec0)
	VADDPD(wVec0, sumW0, sumW0)
	VFMADD231PD(yVec0, wVec0, sumWY0)

	VMOVUPD(Mem{Base: wPtr, Index: idx, Scale: 8, Disp: 32}, wVec1)
	VMOVUPD(Mem{Base: yPtr, Index: idx, Scale: 8, Disp: 32}, yVec1)
	VADDPD(wVec1, sumW1, sumW1)
	VFMADD231PD(yVec1, wVec1, sumWY1)

	ADDQ(U8(8), idx)
	rem8Check := GP64()
	MOVQ(n, rem8Check)
	SUBQ(idx, rem8Check)
	CMPQ(rem8Check, U8(8))
	JGE(LabelRef("loop8"))

	Label("loop4_check")
	rem4Check := GP64()
	MOVQ(n, rem4Check)
	SUBQ(idx, rem4Check)
	CMPQ(rem4Check, U8(4))
	JLT(LabelRef("tail_check"))

	Label("loop4")
	wVec4 := YMM()
	yVec4 := YMM()
	VMOVUPD(Mem{Base: wPtr, Index: idx, Scale: 8}, wVec4)
	VMOVUPD(Mem{Base: yPtr, Index: idx, Scale: 8}, yVec4)
	VADDPD(wVec4, sumW0, sumW0)
	VFMADD231PD(yVec4, wVec4, sumWY0)
	ADDQ(U8(4), idx)

	Label("tail_check")
	CMPQ(idx, n)
	JGE(LabelRef("reduce"))

	Label("tail_loop")
	wTailX := XMM()
	yTailX := XMM()
	VMOVSD(Mem{Base: wPtr, Index: idx, Scale: 8}, wTailX)
	VMOVSD(Mem{Base: yPtr, Index: idx, Scale: 8}, yTailX)
	wTailY := YMM()
	yTailY := YMM()
	VXORPD(wTailY, wTailY, wTailY)
	VXORPD(yTailY, yTailY, yTailY)
	VINSERTF128(U8(0), wTailX, wTailY, wTailY)
	VINSERTF128(U8(0), yTailX, yTailY, yTailY)
	VADDPD(wTailY, sumW0, sumW0)
	VFMADD231PD(yTailY, wTailY, sumWY0)
	INCQ(idx)
	CMPQ(idx, n)
	JLT(LabelRef("tail_loop"))

	Label("reduce")
	VADDPD(sumW1, sumW0, sumW0)
	VADDPD(sumWY1, sumWY0, sumWY0)

	wHi := XMM()
	yHi := XMM()
	VEXTRACTF128(U8(1), sumW0, wHi)
	VEXTRACTF128(U8(1), sumWY0, yHi)

	wLo := sumW0.AsX()
	yLo := sumWY0.AsX()
	VADDPD(wHi, wLo, wLo)
	VADDPD(yHi, yLo, yLo)

	wUpper := XMM()
	yUpper := XMM()
	VUNPCKHPD(wLo, wLo, wUpper)
	VUNPCKHPD(yLo, yLo, yUpper)

	VADDSD(wUpper, wLo, wLo)
	VADDSD(yUpper, yLo, yLo)

	Store(wLo, Return("sumW"))
	Store(yLo, Return("sumWY"))

	VZEROUPPER()
	RET()
}

func generateWeightedSumContiguousAVX512() {
	TEXT("computeWeightedSumContiguousAVX512", NOSPLIT, "func(W []float64, Y []float64) (sumW, sumWY float64)")
	Doc("computeWeightedSumContiguousAVX512 computes sumW and sumWY using AVX-512 512-bit SIMD instructions over contiguous memory.")

	wPtr := Load(Param("W").Base(), GP64())
	yPtr := Load(Param("Y").Base(), GP64())
	wLen := Load(Param("W").Len(), GP64())
	yLen := Load(Param("Y").Len(), GP64())

	n := GP64()
	MOVQ(wLen, n)
	CMPQ(yLen, n)
	CMOVQLT(yLen, n)

	sumW0 := ZMM()
	sumW1 := ZMM()
	sumWY0 := ZMM()
	sumWY1 := ZMM()

	VZEROUPPER()
	VPXORD(sumW0, sumW0, sumW0)
	VPXORD(sumW1, sumW1, sumW1)
	VPXORD(sumWY0, sumWY0, sumWY0)
	VPXORD(sumWY1, sumWY1, sumWY1)

	idx := GP64()
	XORQ(idx, idx)

	rem16 := GP64()
	MOVQ(n, rem16)
	CMPQ(rem16, U8(16))
	JLT(LabelRef("loop8_check"))

	Label("loop16")
	wVec0 := ZMM()
	yVec0 := ZMM()
	wVec1 := ZMM()
	yVec1 := ZMM()

	VMOVUPD(Mem{Base: wPtr, Index: idx, Scale: 8, Disp: 0}, wVec0)
	VMOVUPD(Mem{Base: yPtr, Index: idx, Scale: 8, Disp: 0}, yVec0)
	VADDPD(wVec0, sumW0, sumW0)
	VFMADD231PD(yVec0, wVec0, sumWY0)

	VMOVUPD(Mem{Base: wPtr, Index: idx, Scale: 8, Disp: 64}, wVec1)
	VMOVUPD(Mem{Base: yPtr, Index: idx, Scale: 8, Disp: 64}, yVec1)
	VADDPD(wVec1, sumW1, sumW1)
	VFMADD231PD(yVec1, wVec1, sumWY1)

	ADDQ(U8(16), idx)
	rem16Check := GP64()
	MOVQ(n, rem16Check)
	SUBQ(idx, rem16Check)
	CMPQ(rem16Check, U8(16))
	JGE(LabelRef("loop16"))

	Label("loop8_check")
	rem8Check := GP64()
	MOVQ(n, rem8Check)
	SUBQ(idx, rem8Check)
	CMPQ(rem8Check, U8(8))
	JLT(LabelRef("reduce"))

	Label("loop8")
	wVec8 := ZMM()
	yVec8 := ZMM()
	VMOVUPD(Mem{Base: wPtr, Index: idx, Scale: 8}, wVec8)
	VMOVUPD(Mem{Base: yPtr, Index: idx, Scale: 8}, yVec8)
	VADDPD(wVec8, sumW0, sumW0)
	VFMADD231PD(yVec8, wVec8, sumWY0)
	ADDQ(U8(8), idx)

	Label("reduce")
	VADDPD(sumW1, sumW0, sumW0)
	VADDPD(sumWY1, sumWY0, sumWY0)

	wHiY := YMM()
	yHiY := YMM()
	VEXTRACTF64X4(U8(1), sumW0, wHiY)
	VEXTRACTF64X4(U8(1), sumWY0, yHiY)

	wLoY := sumW0.AsY()
	yLoY := sumWY0.AsY()
	VADDPD(wHiY, wLoY, wLoY)
	VADDPD(yHiY, yLoY, yLoY)

	wHiX := XMM()
	yHiX := XMM()
	VEXTRACTF128(U8(1), wLoY, wHiX)
	VEXTRACTF128(U8(1), yLoY, yHiX)

	wLoX := sumW0.AsX()
	yLoX := sumWY0.AsX()
	VADDPD(wHiX, wLoX, wLoX)
	VADDPD(yHiX, yLoX, yLoX)

	wUpper := XMM()
	yUpper := XMM()
	VUNPCKHPD(wLoX, wLoX, wUpper)
	VUNPCKHPD(yLoX, yLoX, yUpper)

	VADDSD(wUpper, wLoX, wLoX)
	VADDSD(yUpper, yLoX, yLoX)

	Label("tail_check")
	CMPQ(idx, n)
	JGE(LabelRef("done"))

	Label("tail_loop")
	wTail := XMM()
	yTail := XMM()
	VMOVSD(Mem{Base: wPtr, Index: idx, Scale: 8}, wTail)
	VMOVSD(Mem{Base: yPtr, Index: idx, Scale: 8}, yTail)
	VADDSD(wTail, wLoX, wLoX)
	VFMADD231SD(yTail, wTail, yLoX)
	INCQ(idx)
	CMPQ(idx, n)
	JLT(LabelRef("tail_loop"))

	Label("done")
	Store(wLoX, Return("sumW"))
	Store(yLoX, Return("sumWY"))

	VZEROUPPER()
	RET()
}

func main() {
	generateWeightedSumContiguousAVX512()
	generateWeightedSumContiguousAVX2()
	Generate()
}
