//===- TensorViewOps.cpp - TensorView operations --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "triton-shared/Dialect/TensorView/IR/TensorViewBuilder.h"
#include "triton-shared/Dialect/TensorView/IR/TensorViewDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/APInt.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpImplementation.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::triton::tv;

//===----------------------------------------------------------------------===//
// ViewOpInterface
//===----------------------------------------------------------------------===//
#include "triton-shared/Dialect/TensorView/IR/TensorViewInterfaces.cpp.inc"

#define GET_OP_CLASSES
#include "triton-shared/Dialect/TensorView/IR/TensorViewOps.cpp.inc"

//===----------------------------------------------------------------------===//
// Shared helpers
//===----------------------------------------------------------------------===//

// Verify that `res` matches `src` in everything but the encoding, and that
// `src` itself is a base (encoding-free) view.
static LogicalResult verifyEncodingParent(Operation *op, TensorViewType src,
                                          TensorViewType res) {
  if (src.getEncoding())
    return op->emitOpError("source must be a base view (no encoding)");
  if (src.getShape() != res.getShape() ||
      src.getStrides() != res.getStrides() ||
      src.getElementType() != res.getElementType())
    return op->emitOpError("result must match source except for the encoding");
  if (getEncodingPaddingValue(res.getEncoding()) != PaddingValue::ZERO &&
      !isa<FloatType>(res.getElementType()))
    return op->emitOpError(
        "nan and infinity padding require a floating-point element type");
  return success();
}

//===----------------------------------------------------------------------===//
// make_tensor_view
//===----------------------------------------------------------------------===//

static std::optional<unsigned> getFoldIntegerWidth(Type type) {
  if (auto intTy = dyn_cast<IntegerType>(type))
    return intTy.getWidth();
  if (type.isIndex())
    return IndexType::kInternalStorageBitWidth;
  return std::nullopt;
}

static std::optional<APInt> foldConstantAPInt(Value value,
                                              unsigned depth = 0) {
  if (!value || depth > 8)
    return std::nullopt;
  if (auto constant = value.getDefiningOp<arith::ConstantOp>()) {
    if (auto intAttr = dyn_cast<IntegerAttr>(constant.getValue())) {
      APInt bits = intAttr.getValue();
      if (auto width = getFoldIntegerWidth(value.getType());
          width && bits.getBitWidth() != *width)
        bits = bits.sextOrTrunc(*width);
      return bits;
    }
  }
  Operation *def = value.getDefiningOp();
  if (!def || def->getNumOperands() != 1)
    return std::nullopt;
  StringRef name = def->getName().getStringRef();
  if (name != "arith.index_cast" && name != "arith.index_castui" &&
      name != "arith.extsi" && name != "arith.extui" &&
      name != "arith.trunci")
    return std::nullopt;
  auto operand = foldConstantAPInt(def->getOperand(0), depth + 1);
  auto width = getFoldIntegerWidth(value.getType());
  if (!operand || !width)
    return std::nullopt;
  if (name == "arith.trunci")
    return operand->trunc(*width);
  if (name == "arith.extsi" || name == "arith.index_cast")
    return operand->sextOrTrunc(*width);
  return operand->zextOrTrunc(*width);
}

static std::optional<int64_t> foldConstantInt(Value value) {
  auto bits = foldConstantAPInt(value);
  if (!bits)
    return std::nullopt;
  return bits->sextOrTrunc(64).getSExtValue();
}

LogicalResult MakeTensorViewOp::verify() {
  auto resTy = cast<TensorViewType>(getResult().getType());
  if (resTy.getEncoding())
    return emitOpError("result must be a base view (no encoding)");
  int64_t rank = resTy.getRank();
  if (static_cast<int64_t>(getSizes().size()) != rank)
    return emitOpError("expected ")
           << rank << " size operands but got " << getSizes().size();
  if (static_cast<int64_t>(getStrides().size()) != rank)
    return emitOpError("expected ")
           << rank << " stride operands but got " << getStrides().size();
  // The operand constraint already restricts the source to a tt.ptr.
  Type srcPointee = getPtrPointeeType(getSource().getType());
  if (resTy.getElementType() != srcPointee)
    return emitOpError("result element type must match source pointee type");
  for (Value size : getSizes()) {
    if (auto constant = foldConstantInt(size); constant && *constant <= 0)
      return emitOpError("tensor_view shape dimensions must be positive, got ")
             << *constant;
  }
  for (unsigned d = 0; d < static_cast<unsigned>(rank); ++d) {
    int64_t typeDim = resTy.getShape()[d];
    if (!ShapedType::isDynamic(typeDim)) {
      auto size = foldConstantInt(getSizes()[d]);
      if (!size)
        return emitOpError("static result shape dimension #")
               << d << " requires a constant size operand";
      if (*size != typeDim)
        return emitOpError("result type shape dimension #")
               << d << " (" << typeDim << ") does not match size operand ("
               << *size << ")";
    }
    int64_t typeStride = resTy.getStrides()[d];
    if (!ShapedType::isDynamic(typeStride)) {
      auto stride = foldConstantInt(getStrides()[d]);
      if (!stride)
        return emitOpError("static result stride #")
               << d << " requires a constant stride operand";
      if (*stride != typeStride)
        return emitOpError("result type stride #")
               << d << " (" << typeStride << ") does not match stride operand ("
               << *stride << ")";
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// make_partition_view / make_strided_view / make_gather_scatter_view
//===----------------------------------------------------------------------===//

TensorViewType MakePartitionViewOp::getEncodedView() {
  return cast<TensorViewType>(getResult().getType());
}
TensorViewType MakeStridedViewOp::getEncodedView() {
  return cast<TensorViewType>(getResult().getType());
}
TensorViewType MakeGatherScatterViewOp::getEncodedView() {
  return cast<TensorViewType>(getResult().getType());
}

static LogicalResult verifyDimMapPermutation(Operation *op,
                                             ArrayRef<int64_t> dimMap,
                                             int64_t rank,
                                             StringRef opName) {
  if (static_cast<int64_t>(dimMap.size()) != rank)
    return op->emitOpError()
           << opName << " dim_map must have exactly " << rank << " entries";
  SmallVector<bool> seen(rank, false);
  for (int64_t d : dimMap) {
    if (d < 0 || d >= rank)
      return op->emitOpError()
             << "dim_map entry " << d << " out of range [0, " << rank << ")";
    if (seen[d])
      return op->emitOpError() << "dim_map has duplicate entry " << d;
    seen[d] = true;
  }
  return success();
}

LogicalResult MakePartitionViewOp::verify() {
  auto src = cast<TensorViewType>(getSource().getType());
  auto res = cast<TensorViewType>(getResult().getType());
  if (failed(verifyEncodingParent(*this, src, res)))
    return failure();
  auto enc = dyn_cast_or_null<PartitionViewAttr>(res.getEncoding());
  if (!enc)
    return emitOpError("result must carry a #tv.partition_view encoding");
  int64_t rank = res.getRank();
  if (static_cast<int64_t>(enc.getTile().size()) != rank)
    return emitOpError("partition tile rank must match the view rank");
  if (failed(verifyDimMapPermutation(*this, enc.getDimMap(), rank,
                                     "partition view")))
    return failure();
  return success();
}

LogicalResult MakeStridedViewOp::verify() {
  auto src = cast<TensorViewType>(getSource().getType());
  auto res = cast<TensorViewType>(getResult().getType());
  if (failed(verifyEncodingParent(*this, src, res)))
    return failure();
  auto enc = dyn_cast_or_null<StridedViewAttr>(res.getEncoding());
  if (!enc)
    return emitOpError("result must carry a #tv.strided_view encoding");
  int64_t rank = res.getRank();
  if (static_cast<int64_t>(enc.getTile().size()) != rank)
    return emitOpError("strided tile rank must match the view rank");
  if (failed(verifyDimMapPermutation(*this, enc.getDimMap(), rank,
                                     "strided view")))
    return failure();
  return success();
}

LogicalResult MakeGatherScatterViewOp::verify() {
  auto src = cast<TensorViewType>(getSource().getType());
  auto res = cast<TensorViewType>(getResult().getType());
  if (failed(verifyEncodingParent(*this, src, res)))
    return failure();
  auto enc = dyn_cast_or_null<GatherScatterViewAttr>(res.getEncoding());
  if (!enc)
    return emitOpError("result must carry a #tv.gather_scatter_view encoding");
  int64_t rank = res.getRank();
  if (static_cast<int64_t>(enc.getTile().size()) != rank)
    return emitOpError("gather/scatter tile rank must match the view rank");
  for (int64_t d : enc.getSparseDim())
    if (d < 0 || d >= rank)
      return emitOpError("sparse_dim entry ")
             << d << " out of range [0, " << rank << ")";
  return success();
}
