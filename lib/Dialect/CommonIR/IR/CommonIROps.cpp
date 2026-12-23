//===- CommonIROps.cpp - CommonIR operation implementations -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements CommonIR operations with their verification logic.
//
//===----------------------------------------------------------------------===//

#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "triton-shared/Dialect/TensorView/IR/TensorViewDialect.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "triton/Tools/Sys/GetEnv.hpp"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include <cstdint>
#include <limits>

using namespace mlir;
using namespace mlir::triton::tile;

//===----------------------------------------------------------------------===//
// VLoadOp / VStoreOp
//===----------------------------------------------------------------------===//

/// Total bits of one SIMD vector register. Duplicated here on purpose: flir is
/// target-neutral and must not depend on the Ascend dialect.
static constexpr int64_t kVectorRegisterBits = 2048;

/// Distributions the Ascend lowering may be asked to force. Kept as strings so
/// this dialect does not mirror the target's enum; the lowering rejects the rest
/// and owns the semantics. A load distribution is only meaningful on a load and
/// a store distribution only on a store, so the two sets are checked separately.
static bool isKnownLoadDist(StringRef dist) {
  static constexpr StringLiteral kDists[] = {
      "NORM",      "BRC_B8",     "BRC_B16",    "BRC_B32",    "BRC_B64",
      "E2B_B16",   "E2B_B32",    "BLK",        "UNPK_B8",    "UNPK_B16",
      "UNPK_B32",  "UNPK4_B8",
      "BDINTLV",   "SPLT2CHN_B8", "SPLT2CHN_B16", "SPLT4CHN_B8",
      "US",        "DS",         "US_B8",      "US_B16",     "DS_B8",
      "DS_B16",    "PK",
  };
  return llvm::any_of(kDists, [&](StringLiteral known) { return known == dist; });
}

/// AVE's deinterleaving loads produce two destination registers, which the
/// current single-result hint path cannot represent yet.
static bool isMultiResultLoadDist(StringRef dist) {
  return dist == "DINTLV_B8" || dist == "DINTLV_B16" || dist == "DINTLV_B32";
}

static bool isKnownStoreDist(StringRef dist) {
  static constexpr StringLiteral kDists[] = {
      "NORM_B8",    "NORM_B16",   "NORM_B32",   "NORM_B64",   "ONEPT_B8",
      "ONEPT_B16",  "ONEPT_B32",  "ONEPT_B64",  "PK_B16",     "PK_B32",
      "PK_B64",     "PK4_B32",    "INTLV_B8",   "INTLV_B16",  "INTLV_B32",
      "MRG4CHN_B8", "MRG2CHN_B8", "MRG2CHN_B16",
  };
  return llvm::any_of(kDists, [&](StringLiteral known) { return known == dist; });
}

static LogicalResult verifyDist(Operation *op, StringAttr dist, bool isLoad) {
  if (!dist)
    return success();
  StringRef value = dist.getValue();
  if (isLoad && isMultiResultLoadDist(value))
    return op->emitOpError()
           << "dist hint '" << value
           << "' is a two-register deinterleaving load and is not supported by "
              "the single-result hint path";
  bool known = isLoad ? isKnownLoadDist(value) : isKnownStoreDist(value);
  if (known)
    return success();
  bool otherSide =
      isLoad ? isKnownStoreDist(value)
             : (isKnownLoadDist(value) || isMultiResultLoadDist(value));
  if (otherSide)
    return op->emitOpError()
           << "unknown dist hint '" << value << "' for "
           << (isLoad ? "tile.vload" : "tile.vstore")
           << "; it is a " << (isLoad ? "store" : "load")
           << " distribution, not a " << (isLoad ? "load" : "store")
           << " distribution";
  return op->emitOpError() << "unknown dist hint '" << value << "' for "
                           << (isLoad ? "tile.vload" : "tile.vstore");
}

static bool isPredicateTile(BufType buffer) {
  return buffer.getElementType().isInteger(1);
}

static bool isPredicateUBBuffer(Value value) {
  if (auto buffer = dyn_cast<BufType>(value.getType()))
    return buffer.getMemorySpace() == MemorySpace::UB &&
           isPredicateTile(buffer);
  if (auto tensor =
          dyn_cast<mlir::triton::tile::TensorType>(value.getType()))
    return tensor.getMemorySpace() == MemorySpace::UB &&
           tensor.getElementType().isInteger(1);
  return false;
}

static LogicalResult rejectPredicateBufferAccess(Operation *op, Value value,
                                                 StringRef role) {
  if (!isPredicateUBBuffer(value))
    return success();
  return op->emitOpError()
         << role
         << " cannot use a predicate (i1) UB buffer: predicate buffers are "
            "bit-packed and may only be accessed with tile.vload/tile.vstore, "
            "tile.alloc, and tile.subview";
}

static LogicalResult verifyVregAccess(Operation *op, BufType buffer,
                                      RankedTensorType tensor) {
  if (buffer.getMemorySpace() != MemorySpace::UB)
    return op->emitOpError("requires a UB buffer");
  if (buffer.getShape().empty() || tensor.getRank() == 0)
    return op->emitOpError("requires a rank >= 1 tile");
  if (llvm::any_of(buffer.getShape(),
                   [](int64_t dim) { return dim <= 0; }))
    return op->emitOpError("requires a non-empty tile (positive dimensions)");
  if (!tensor.hasStaticShape() || buffer.getShape() != tensor.getShape() ||
      buffer.getElementType() != tensor.getElementType())
    return op->emitOpError("expected a static tensor matching the buffer tile's "
                           "shape and element type");
  if (isPredicateTile(buffer)) {
    if (buffer.getShape().size() != 1)
      return op->emitOpError("predicate tiles must be rank-1");
    int64_t lanes = buffer.getShape()[0];
    if (lanes != 64 && lanes != 128 && lanes != 256)
      return op->emitOpError()
             << "predicate tile must have 64, 128, or 256 elements "
                "(pb32/pb16/pb8), got "
             << lanes;
  }
  int64_t bits = tensor.getNumElements() * tensor.getElementTypeBitWidth();
  if (bits > kVectorRegisterBits)
    return op->emitOpError() << "tile is " << bits << " bits, but one SIMD "
                             << "register holds " << kVectorRegisterBits
                             << "; write a loop over smaller subviews";
  return success();
}

/// An index is a per-lane coordinate vector, so it carries exactly the shape of
/// the result/value tensor. Matching the mask rule here catches a transposed
/// index tensor before it reaches the target lowering.
static LogicalResult verifyIndex(Operation *op, Value index,
                                 ArrayRef<int64_t> shape, StringRef role,
                                 bool allowI16) {
  auto indexType = dyn_cast<RankedTensorType>(index.getType());
  if (!indexType || !indexType.hasStaticShape() ||
      indexType.getShape() != shape)
    return op->emitOpError() << "expects one " << role
                             << " index per lane with the tile's shape";
  bool ok = indexType.getElementType().isInteger(32) ||
            (allowI16 && indexType.getElementType().isInteger(16));
  if (!ok)
    return op->emitOpError()
           << "expects " << (allowI16 ? "16- or 32-bit " : "32-bit ") << role
           << " indices";
  if (indexType.getNumElements() * indexType.getElementTypeBitWidth() >
      kVectorRegisterBits)
    return op->emitOpError() << "index vector is larger than one SIMD register";
  return success();
}

/// The scalar store is the ONEPT form. Its destination still goes through the
/// UB/static/width rules; only the value is a scalar instead of a tensor. Any
/// static one-element tile shape is accepted (`[1]`, `[1,1]`, ...).
static LogicalResult verifyScalarVregAccess(Operation *op, BufType buffer,
                                            Type valueType) {
  if (valueType != buffer.getElementType())
    return op->emitOpError("expects a tensor matching the tile, or a scalar "
                           "whose type matches a one-element tile");
  int64_t elements = 1;
  for (int64_t dim : buffer.getShape()) {
    if (ShapedType::isDynamic(dim))
      return op->emitOpError("expects a static one-element tile for a scalar store");
    elements *= dim;
    if (elements != 1)
      return op->emitOpError("expects a one-element tile for a scalar store");
  }
  auto asTensor = RankedTensorType::get(buffer.getShape(),
                                        buffer.getElementType());
  return verifyVregAccess(op, buffer, asTensor);
}

LogicalResult VLoadOp::verify() {
  if (failed(verifyDist(*this, getDistAttr(), /*isLoad=*/true)))
    return failure();
  if (failed(verifyVregAccess(*this, getSrc().getType(), getResult().getType())))
    return failure();
  if (isPredicateTile(getSrc().getType())) {
    if (getIndex())
      return emitOpError(
          "predicate tile load takes no index; pld is not a gather");
    if (StringAttr dist = getDistAttr()) {
      StringRef value = dist.getValue();
      if (value != "NORM" && value != "US" && value != "DS")
        return emitOpError()
               << "predicate tile load only supports NORM, US, or DS dist hints";
    }
    return success();
  }
  // A gather has one element index per result lane; the index tensor has the
  // same shape as the result (matching the mask rule).
  if (Value index = getIndex()) {
    if (getDistAttr())
      return emitOpError("a dist hint cannot be combined with an indexed load");
    auto resultType = getResult().getType();
    int64_t elemBits = resultType.getElementTypeBitWidth();
    if (elemBits != 16 && elemBits != 32)
      return emitOpError("gather supports 16- and 32-bit element types only");
    auto indexType = dyn_cast<RankedTensorType>(index.getType());
    if (indexType) {
      if (elemBits == 16 && !indexType.getElementType().isInteger(16))
        return emitOpError("16-bit gather results require i16 indices");
      if (elemBits == 32 && !indexType.getElementType().isInteger(32))
        return emitOpError("32-bit gather results require i32 indices");
    }
    if (failed(verifyIndex(*this, index, resultType.getShape(), "gather",
                           /*allowI16=*/true)))
      return failure();
  }
  return success();
}

LogicalResult VStoreOp::verify() {
  if (failed(verifyDist(*this, getDistAttr(), /*isLoad=*/false)))
    return failure();
  BufType dst = getDst().getType();
  auto tensor = dyn_cast<RankedTensorType>(getValue().getType());
  bool predicate = isPredicateTile(dst);
  if (!tensor) {
    // The scalar form: a whole-tile reduction read back into one lane.
    if (predicate)
      return emitOpError(
          "predicate tile store requires a predicate tensor value");
    if (failed(verifyScalarVregAccess(*this, dst, getValue().getType())))
      return failure();
  } else if (failed(verifyVregAccess(*this, dst, tensor))) {
    return failure();
  }
  if (predicate) {
    if (getIndex())
      return emitOpError("predicate tile store takes no index");
    if (getMask())
      return emitOpError(
          "predicate tile store is unmasked and takes no mask");
    if (StringAttr dist = getDistAttr()) {
      if (dist.getValue() != "NORM_B8")
        return emitOpError()
               << "predicate tile store only supports NORM_B8 or no dist hint";
    }
    return success();
  }
  // A scatter writes value lane i at element index[i] of the tile.
  if (Value index = getIndex()) {
    if (getDistAttr())
      return emitOpError("a dist hint cannot be combined with an indexed store");
    if (!tensor)
      return emitOpError("a scalar store has a single lane and takes no index");
    if (tensor.getElementTypeBitWidth() != 32)
      return emitOpError("scatter supports 32-bit element types only");
    if (failed(verifyIndex(*this, index, tensor.getShape(), "scatter",
                           /*allowI16=*/false)))
      return failure();
  }
  // A masked store writes lanes of the same tile, so the mask carries exactly one
  // predicate lane per value lane.
  if (Value mask = getMask()) {
    if (!tensor)
      return emitOpError("a scalar store has a single lane and takes no mask");
    auto maskType = dyn_cast<RankedTensorType>(mask.getType());
    if (!maskType || !maskType.getElementType().isInteger(1) ||
        maskType.getShape() != tensor.getShape())
      return emitOpError("expects a mask with one i1 lane per value lane");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// AllocOp
//===----------------------------------------------------------------------===//

LogicalResult AllocOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// SubViewOp
//===----------------------------------------------------------------------===//

LogicalResult SubViewOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// GmOffsetOp
//===----------------------------------------------------------------------===//

LogicalResult GmOffsetOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// CopyOp
//===----------------------------------------------------------------------===//

static bool isOnChipSpace(MemorySpace space) {
  switch (space) {
  case MemorySpace::L1:
  case MemorySpace::UB:
  case MemorySpace::L0A:
  case MemorySpace::L0B:
  case MemorySpace::L0C:
  case MemorySpace::BT:
  case MemorySpace::FB:
    return true;
  default:
    return false;
  }
}

static bool isBaseGMView(Type type) {
  auto view = dyn_cast<mlir::triton::tv::TensorViewType>(type);
  return view && !view.getEncoding();
}

static std::optional<MemorySpace> getEndpointSpace(Value value) {
  if (auto buf = dyn_cast<BufType>(value.getType()))
    return buf.getMemorySpace();
  if (isBaseGMView(value.getType()))
    return MemorySpace::GM;
  return std::nullopt;
}

static bool isBufferOrViewEndpoint(Value value) {
  if (auto buf = dyn_cast<BufType>(value.getType()))
    return isOnChipSpace(buf.getMemorySpace());
  return isa<mlir::triton::tv::TensorViewType>(value.getType());
}

static Type getEndpointElementType(Type type) {
  if (auto buf = dyn_cast<BufType>(type))
    return buf.getElementType();
  if (auto view = dyn_cast<mlir::triton::tv::TensorViewType>(type))
    return view.getElementType();
  if (auto shaped = dyn_cast<ShapedType>(type))
    return shaped.getElementType();
  return Type();
}

static std::optional<SmallVector<int64_t>> getEndpointShape(Value value);

static std::optional<unsigned> getFoldWidth(Type type) {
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
  Operation *def = value.getDefiningOp();
  if (!def)
    return std::nullopt;
  StringRef name = def->getName().getStringRef();
  if (name == "arith.constant") {
    if (auto intAttr = dyn_cast_or_null<IntegerAttr>(def->getAttr("value"))) {
      APInt bits = intAttr.getValue();
      if (auto width = getFoldWidth(value.getType());
          width && bits.getBitWidth() != *width)
        bits = bits.sextOrTrunc(*width);
      return bits;
    }
  }
  if (def->getNumOperands() != 1)
    return std::nullopt;
  if (name != "arith.index_cast" && name != "arith.index_castui" &&
      name != "arith.extsi" && name != "arith.extui" &&
      name != "arith.trunci")
    return std::nullopt;
  auto operand = foldConstantAPInt(def->getOperand(0), depth + 1);
  auto width = getFoldWidth(value.getType());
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

static std::optional<SmallVector<int64_t>> getEndpointShape(Value value) {
  Type type = value.getType();
  if (auto buf = dyn_cast<BufType>(type))
    return SmallVector<int64_t>(buf.getShape().begin(), buf.getShape().end());
  if (auto view = dyn_cast<mlir::triton::tv::TensorViewType>(type)) {
    SmallVector<int64_t> shape(view.getShape().begin(),
                               view.getShape().end());
    if (auto makeView =
            value.getDefiningOp<mlir::triton::tv::MakeTensorViewOp>()) {
      auto sizes = makeView.getSizes();
      if (sizes.size() == shape.size()) {
        for (unsigned d = 0; d < shape.size(); ++d) {
          if (!ShapedType::isDynamic(shape[d]))
            continue;
          if (auto constant = foldConstantInt(sizes[d]))
            shape[d] = *constant;
        }
      }
    }
    return shape;
  }
  if (auto shaped = dyn_cast<ShapedType>(type))
    if (shaped.hasRank())
      return SmallVector<int64_t>(shaped.getShape().begin(),
                                  shaped.getShape().end());
  return std::nullopt;
}

static std::optional<int64_t> checkedMulInt64(int64_t a, int64_t b) {
  __int128 product = static_cast<__int128>(a) * b;
  if (product < 0 ||
      product > std::numeric_limits<int64_t>::max())
    return std::nullopt;
  return static_cast<int64_t>(product);
}

static std::optional<int64_t> getStaticTensorViewStride(Value endpoint,
                                                         unsigned dim) {
  auto viewTy = dyn_cast<mlir::triton::tv::TensorViewType>(
      endpoint.getType());
  if (!viewTy)
    return std::nullopt;
  auto strides = viewTy.getStrides();
  if (dim < strides.size() && !ShapedType::isDynamic(strides[dim]))
    return strides[dim];
  if (auto makeView = endpoint.getDefiningOp<mlir::triton::tv::MakeTensorViewOp>()) {
    auto strideOperands = makeView.getStrides();
    if (dim < strideOperands.size())
      if (auto folded = foldConstantInt(strideOperands[dim]))
        return folded;
  }
  return std::nullopt;
}

static bool sameShape(ArrayRef<int64_t> a, ArrayRef<int64_t> b) {
  if (a.size() != b.size())
    return false;
  for (auto [lhs, rhs] : llvm::zip(a, b)) {
    if (ShapedType::isDynamic(lhs) || ShapedType::isDynamic(rhs))
      continue;
    if (lhs != rhs)
      return false;
  }
  return true;
}

static bool hasStaticShape(ArrayRef<int64_t> shape) {
  return llvm::none_of(shape, [](int64_t dim) {
    return ShapedType::isDynamic(dim);
  });
}

static bool isStaticPositiveShape(ArrayRef<int64_t> shape,
                                  unsigned minRank, unsigned maxRank) {
  if (shape.size() < minRank || shape.size() > maxRank ||
      !hasStaticShape(shape))
    return false;
  return llvm::all_of(shape, [](int64_t dim) { return dim > 0; });
}

static bool isF16OrBF16OrF32(Type type) {
  return type.isF16() || type.isBF16() || type.isF32();
}

static bool isNd2NzElementType(Type type) {
  if (isF16OrBF16OrF32(type))
    return true;
  if (auto floatTy = dyn_cast<FloatType>(type))
    return floatTy.getWidth() == 8;
  return false;
}

static std::optional<int64_t> getNd2NzC0(Type elementType) {
  if (elementType.isF32())
    return 8;
  if (elementType.isF16() || elementType.isBF16())
    return 16;
  if (auto floatTy = dyn_cast<FloatType>(elementType);
      floatTy && floatTy.getWidth() == 8)
    return 32;
  return std::nullopt;
}

static bool isBtConversionPair(Type src, Type dst) {
  return ((src.isF16() || src.isBF16()) && dst.isF32()) ||
         (src.isF32() && dst.isF32()) ||
         (src.isSignlessInteger(32) && dst.isSignlessInteger(32));
}

static bool isMxScaleElementType(Type type) {
  return type.isSignlessInteger(8) || type.isUnsignedInteger(8);
}

static std::optional<SmallVector<int64_t>>
getLogicalL0CShape(std::optional<ArrayRef<int64_t>> srcShape) {
  if (!srcShape || !hasStaticShape(*srcShape))
    return std::nullopt;
  if (srcShape->size() == 2)
    return SmallVector<int64_t>(srcShape->begin(), srcShape->end());
  if (srcShape->size() == 4 && (*srcShape)[2] == 16 &&
      (*srcShape)[3] == 16) {
    auto m = checkedMulInt64((*srcShape)[1], 16);
    auto n = checkedMulInt64((*srcShape)[0], 16);
    if (!m || !n)
      return std::nullopt;
    return SmallVector<int64_t>{*m, *n};
  }
  return std::nullopt;
}

static bool isValidL0CShape(ArrayRef<int64_t> shape) {
  if (!hasStaticShape(shape) || shape.empty())
    return false;
  if (llvm::any_of(shape, [](int64_t dim) { return dim <= 0; }))
    return false;
  if (shape.size() == 2)
    return true;
  return shape.size() == 4 && shape[2] == 16 && shape[3] == 16;
}

static bool isQFPreQuant(PreQuantMode mode) {
  return mode == PreQuantMode::QF322F16Pre ||
         mode == PreQuantMode::QF322BF16Pre ||
         mode == PreQuantMode::QF322F32Pre;
}

static bool preQuantMatchesDtypes(PreQuantMode mode, Type src, Type dst) {
  if (!src || !dst)
    return false;
  switch (mode) {
  case PreQuantMode::NoQuant:
    return (src.isF32() && dst.isF32()) ||
           (src.isSignlessInteger(32) &&
            (dst.isSignlessInteger(32) || dst.isSignlessInteger(16) ||
             dst.isF16())) ||
           (src.isF32() && (dst.isSignlessInteger(8) ||
                            dst.isUnsignedInteger(8)));
  case PreQuantMode::F322F16:
  case PreQuantMode::QF322F16Pre:
    return src.isF32() && dst.isF16();
  case PreQuantMode::F322BF16:
  case PreQuantMode::QF322BF16Pre:
    return src.isF32() && dst.isBF16();
  case PreQuantMode::S322I8:
    return src.isSignlessInteger(32) && dst.isSignlessInteger(8);
  case PreQuantMode::QF322F32Pre:
    return src.isF32() && dst.isF32();
  }
  return false;
}

static std::optional<PreQuantMode>
derivePreQuantFromDtypes(Type src, Type dst, bool hasQuantScale) {
  if (!src || !dst)
    return std::nullopt;
  if (hasQuantScale) {
    if (src.isF32() && dst.isF16())
      return PreQuantMode::QF322F16Pre;
    if (src.isF32() && dst.isBF16())
      return PreQuantMode::QF322BF16Pre;
    if (src.isF32() && dst.isF32())
      return PreQuantMode::QF322F32Pre;
    return std::nullopt;
  }
  if (src.isF32() && dst.isF16())
    return PreQuantMode::F322F16;
  if (src.isF32() && dst.isBF16())
    return PreQuantMode::F322BF16;
  if (src.isSignlessInteger(32) && dst.isSignlessInteger(8))
    return PreQuantMode::S322I8;
  if (preQuantMatchesDtypes(PreQuantMode::NoQuant, src, dst))
    return PreQuantMode::NoQuant;
  return std::nullopt;
}

static std::string spaceName(MemorySpace space) {
  return stringifyMemorySpace(space).str();
}

static bool supportedDmaRoute(MemorySpace src, MemorySpace dst) {
  if (src == MemorySpace::GM)
    return dst == MemorySpace::UB || dst == MemorySpace::L1;
  if (dst == MemorySpace::GM)
    return src == MemorySpace::UB || src == MemorySpace::L0C;
  if (src == MemorySpace::UB && dst == MemorySpace::L1)
    return true;
  if (src == MemorySpace::L1 &&
      (dst == MemorySpace::UB || dst == MemorySpace::L0A ||
       dst == MemorySpace::L0B || dst == MemorySpace::BT))
    return true;
  if (src == MemorySpace::L0C &&
      (dst == MemorySpace::UB || dst == MemorySpace::L1))
    return true;
  // Existing local copy compatibility.
  return src == MemorySpace::UB && dst == MemorySpace::UB;
}

static LogicalResult verifyDmaCopy(CopyOp op, MemorySpace srcSpace,
                                   MemorySpace dstSpace) {
  auto fail = [&](Twine msg) {
    return op.emitOpError() << msg;
  };
  if (!supportedDmaRoute(srcSpace, dstSpace))
    return fail("unsupported DMA copy route ")
           << spaceName(srcSpace) << " -> " << spaceName(dstSpace)
           << "; supported routes are GM->UB, GM->L1, UB->GM, UB->L1, "
              "L1->UB, L1->L0A/B, L1->BT, L0C->GM/UB/L1, and UB->UB";

  auto cachePolicyAttr = op.getCachePolicyAttr();
  auto mxScaleAttr = op.getMxScaleAttr();
  auto biasLenAttr = op.getBiasLenAttr();
  auto atomicAttr = op.getAtomicAttr();
  auto fixpipeAttr = op.getFixpipeAttr();
  Value quantScale = op.getQuantScale();

  if (!op.getPredication().empty())
    return fail("predication is only supported on the legacy pointer-tensor "
                "path, not on DMA buffer/view routes");

  const bool gmToL1 = srcSpace == MemorySpace::GM && dstSpace == MemorySpace::L1;
  const bool gmLoad = srcSpace == MemorySpace::GM &&
                      (dstSpace == MemorySpace::UB || dstSpace == MemorySpace::L1);

  if (cachePolicyAttr && !gmLoad)
    return fail("cache_policy applies only to GM->UB and GM->L1 nd2nz routes");
  if (mxScaleAttr && !gmToL1)
    return fail("mx_scale applies only to GM->L1");
  if (mxScaleAttr && cachePolicyAttr)
    return fail("mx_scale and cache_policy are mutually exclusive on GM->L1");
  if (cachePolicyAttr && srcSpace == MemorySpace::GM &&
      dstSpace == MemorySpace::UB &&
      cachePolicyAttr.getValue() == L2CachePolicy::NoAllocate)
    return fail("cache_policy=no_allocate is not supported on GM->UB");
  if (op.getTransposeAttr() &&
      !(srcSpace == MemorySpace::L1 &&
        (dstSpace == MemorySpace::L0A || dstSpace == MemorySpace::L0B)))
    return fail("transpose applies only to L1->L0A/B");
  if (biasLenAttr && !(srcSpace == MemorySpace::L1 && dstSpace == MemorySpace::BT))
    return fail("bias_len applies only to L1->BT");
  if (srcSpace == MemorySpace::L1 && dstSpace == MemorySpace::BT) {
    if (!biasLenAttr)
      return fail("L1->BT requires a static bias_len attribute");
    int64_t n = biasLenAttr.getInt();
    if (n < 1 || n > 1024)
      return fail("bias_len must be in [1, 1024]");
  }
  if (atomicAttr && !(srcSpace == MemorySpace::UB && dstSpace == MemorySpace::GM))
    return fail("atomic applies only to UB->GM");

  const bool fixpipeRoute = srcSpace == MemorySpace::L0C &&
                            (dstSpace == MemorySpace::GM ||
                             dstSpace == MemorySpace::UB ||
                             dstSpace == MemorySpace::L1);
  if ((fixpipeAttr || quantScale) && !fixpipeRoute)
    return fail("fixpipe parameters and quant_scale apply only to "
                "L0C->GM/UB/L1");

  Type srcElem = getEndpointElementType(op.getSrc().getType());
  Type dstElem = getEndpointElementType(op.getDst().getType());
  auto srcShape = getEndpointShape(op.getSrc());
  auto dstShape = getEndpointShape(op.getDst());
  const bool btConversion = srcSpace == MemorySpace::L1 &&
                            dstSpace == MemorySpace::BT;
  if (quantScale && !quantScale.getType().isF32())
    return fail("quant_scale must have f32 type");
  const bool mxScaleRoute = gmToL1 && static_cast<bool>(mxScaleAttr);
  if (btConversion) {
    if (!srcElem || !dstElem || !isBtConversionPair(srcElem, dstElem))
      return fail("L1->BT requires f16/bf16/f32->f32 or i32->i32 element "
                  "types");
  } else if (!fixpipeRoute && !mxScaleRoute && srcElem != dstElem) {
    return fail("source and destination element types must match for this route");
  }

  auto requireMatchingShape = [&](StringRef route) -> LogicalResult {
    if (!srcShape || !dstShape)
      return fail("DMA copy endpoints must have ranked shapes for ") << route;
    if (!sameShape(*srcShape, *dstShape))
      return fail("source and destination shapes must match for ") << route;
    return success();
  };

  auto requireContiguousLastDim = [&](Value endpoint,
                                      StringRef route) -> LogicalResult {
    auto viewTy = dyn_cast<mlir::triton::tv::TensorViewType>(
        endpoint.getType());
    if (!viewTy || viewTy.getShape().empty())
      return success();
    unsigned lastDim = viewTy.getShape().size() - 1;
    auto stride = getStaticTensorViewStride(endpoint, lastDim);
    if (stride && *stride != 1)
      return fail(route) << " requires a contiguous last dimension (stride 1) "
                             "on the GM tensor_view, got stride "
                          << *stride;
    return success();
  };
  if (srcSpace == MemorySpace::GM && dstSpace == MemorySpace::UB) {
    if (failed(requireContiguousLastDim(op.getSrc(), "GM->UB")))
      return failure();
  } else if (srcSpace == MemorySpace::UB && dstSpace == MemorySpace::GM) {
    if (failed(requireContiguousLastDim(op.getDst(), "UB->GM")))
      return failure();
  } else if (srcSpace == MemorySpace::GM && dstSpace == MemorySpace::L1) {
    if (failed(requireContiguousLastDim(op.getSrc(), "GM->L1")))
      return failure();
  }

  if ((srcSpace == MemorySpace::GM && dstSpace == MemorySpace::UB) ||
      (srcSpace == MemorySpace::UB && dstSpace == MemorySpace::GM) ||
      (srcSpace == MemorySpace::UB && dstSpace == MemorySpace::L1) ||
      (srcSpace == MemorySpace::L1 && dstSpace == MemorySpace::UB) ||
      (srcSpace == MemorySpace::UB && dstSpace == MemorySpace::UB)) {
    if (failed(requireMatchingShape(
            (spaceName(srcSpace) + " -> " + spaceName(dstSpace)).c_str())))
      return failure();
  }

  if ((srcSpace == MemorySpace::UB && dstSpace == MemorySpace::L1) ||
      (srcSpace == MemorySpace::L1 && dstSpace == MemorySpace::UB)) {
    if (!srcElem || !dstElem || !isF16OrBF16OrF32(srcElem))
      return fail("UB<->L1 copies require f16, bf16, or f32 element types");
  }

  if (srcSpace == MemorySpace::GM && dstSpace == MemorySpace::L1) {
    if (!srcShape || !dstShape)
      return fail("GM->L1 requires ranked source and destination shapes");
    if (mxScaleAttr) {
      if (!srcElem || !dstElem || !isMxScaleElementType(srcElem) ||
          !isMxScaleElementType(dstElem) || srcElem != dstElem)
        return fail("mx_scale requires int8 or uint8 source and destination "
                    "element types");
      if (srcShape->size() != 2)
        return fail("mx_scale requires a rank-2 GM source view");
      if (srcShape->back() != ShapedType::kDynamic &&
          (srcShape->back() <= 0 || srcShape->back() % 2 != 0))
        return fail("mx_scale requires a static positive even last source "
                    "dimension");
      if (dstShape->size() != 4 ||
          !isStaticPositiveShape(*dstShape, 4, 4))
        return fail("mx_scale requires a static positive rank-4 fractal L1 "
                    "destination");
      if ((*dstShape)[2] != 16 || (*dstShape)[3] != 2)
        return fail("mx_scale destination fractal shape must end in 16x2");
    } else {
      if (!srcElem || !isNd2NzElementType(srcElem))
        return fail("GM->L1 nd2nz requires f16, bf16, f32, or fp8 element types");
      if (srcShape->size() != 2)
        return fail("GM->L1 nd2nz requires a rank-2 GM source view");
      bool dstOk = false;
      if (dstShape->size() == 2) {
        dstOk = sameShape(*srcShape, *dstShape);
      } else if (dstShape->size() == 4) {
        auto c0 = getNd2NzC0(srcElem);
        dstOk = c0 && isStaticPositiveShape(*dstShape, 4, 4) &&
                (*dstShape)[2] == 16 && (*dstShape)[3] == *c0;
      }
      if (!dstOk)
        return fail("GM->L1 nd2nz requires a matching rank-2 logical "
                    "destination or a rank-4 fractal destination with inner "
                    "shape 16xC0 for the element type");
    }
  }

  if (srcSpace == MemorySpace::L1 &&
      (dstSpace == MemorySpace::L0A || dstSpace == MemorySpace::L0B)) {
    if (!srcElem || !isF16OrBF16OrF32(srcElem))
      return fail("L1->L0A/B copies require f16, bf16, or f32 element types");
    auto c0 = getNd2NzC0(srcElem);
    auto isL12L0Shape = [&](ArrayRef<int64_t> shape) {
      if ((shape.size() != 2 && shape.size() != 4) ||
          !isStaticPositiveShape(shape, 2, 4))
        return false;
      if (shape.size() == 4)
        return c0 && shape[2] == 16 && shape[3] == *c0;
      return true;
    };
    if (!srcShape || !dstShape || !isL12L0Shape(*srcShape) ||
        !isL12L0Shape(*dstShape))
      return fail("L1->L0A/B requires static positive rank-2 or rank-4 source "
                  "and destination shapes with (16, C0) inner dimensions for "
                  "rank-4 views");
    int64_t mn = 0, k = 0;
    if (dstShape->size() == 4) {
      auto mnOr = checkedMulInt64((*dstShape)[1], (*dstShape)[2]);
      auto kOr = checkedMulInt64((*dstShape)[0], (*dstShape)[3]);
      if (!mnOr || !kOr)
        return fail("L1->L0A/B K and M/N extents overflow int64_t");
      mn = *mnOr;
      k = *kOr;
    } else if (dstSpace == MemorySpace::L0A) {
      mn = (*dstShape)[0];
      k = (*dstShape)[1];
    } else {
      mn = (*dstShape)[1];
      k = (*dstShape)[0];
    }
    if (k % 16 != 0 || mn % 16 != 0)
      return fail("L1->L0A/B K and M/N must be multiples of 16");
  }

  if (srcSpace == MemorySpace::L1 && dstSpace == MemorySpace::BT) {
    if (!srcElem || !dstElem || !isBtConversionPair(srcElem, dstElem))
      return fail("L1->BT requires f16/bf16/f32->f32 or i32->i32 element "
                  "types");
    if (!srcShape || srcShape->empty() ||
        srcShape->back() == ShapedType::kDynamic || srcShape->back() <= 0)
      return fail("L1->BT requires a static positive source last dimension");
    if (!dstShape || dstShape->size() != 1)
      return fail("L1->BT requires a rank-1 BT destination");
  }

  if (fixpipeRoute) {
    if (!srcElem || !(srcElem.isF32() || srcElem.isSignlessInteger(32)))
      return fail("L0C fixpipe source must be f32 or i32");
    if (!srcShape || !isValidL0CShape(*srcShape))
      return fail("L0C fixpipe source must have a static positive rank-2 shape "
                  "or a rank-4 fractal shape ending in 16x16");
    if (!dstElem)
      return fail("L0C fixpipe destination element type is unavailable");

    DmaMode mode;
    if (auto fp = fixpipeAttr) {
      if (fp.getDmaMode()) {
        mode = fp.getDmaMode().getValue();
      } else {
        if (!dstShape)
          return fail("cannot derive fixpipe dma_mode without a destination "
                      "shape; provide an explicit dma_mode");
        if (dstShape->size() == 4) {
          mode = DmaMode::NZ2NZ;
        } else if (dstShape->size() == 2) {
          if (!hasStaticShape(*dstShape))
            return fail("cannot derive fixpipe dma_mode from a dynamic "
                        "destination shape; provide an explicit dma_mode");
          auto logical = getLogicalL0CShape(srcShape);
          if (!logical)
            return fail("cannot derive fixpipe dma_mode because the L0C source "
                        "logical shape is unavailable; provide an explicit "
                        "dma_mode");
          if (sameShape(*dstShape,
                        SmallVector<int64_t>{(*logical)[0], (*logical)[1]})) {
            if ((*logical)[0] == (*logical)[1])
              return fail("square rank-2 fixpipe destination is ambiguous "
                          "between NZ2ND and NZ2DN; provide an explicit "
                          "dma_mode");
            mode = DmaMode::NZ2ND;
          } else if ((*logical)[0] != (*logical)[1] &&
                     sameShape(*dstShape,
                               SmallVector<int64_t>{(*logical)[1],
                                                    (*logical)[0]})) {
            mode = DmaMode::NZ2DN;
          } else {
            return fail("cannot derive fixpipe dma_mode: destination shape "
                        "matches neither the source logical [M,N] nor "
                        "non-square [N,M]; provide an explicit dma_mode");
          }
        } else {
          return fail("cannot derive fixpipe dma_mode for destination rank ")
                 << dstShape->size();
        }
      }
    } else {
      if (!dstShape)
        return fail("cannot derive fixpipe dma_mode without a destination "
                    "shape; provide an explicit dma_mode");
      if (dstShape->size() == 4) {
        mode = DmaMode::NZ2NZ;
      } else if (dstShape->size() == 2) {
        if (!hasStaticShape(*dstShape))
          return fail("cannot derive fixpipe dma_mode from a dynamic "
                      "destination shape; provide an explicit dma_mode");
        auto logical = getLogicalL0CShape(srcShape);
        if (!logical)
          return fail("cannot derive fixpipe dma_mode because the L0C source "
                      "logical shape is unavailable; provide an explicit "
                      "dma_mode");
        if (sameShape(*dstShape,
                      SmallVector<int64_t>{(*logical)[0], (*logical)[1]})) {
          if ((*logical)[0] == (*logical)[1])
            return fail("square rank-2 fixpipe destination is ambiguous "
                        "between NZ2ND and NZ2DN; provide an explicit "
                        "dma_mode");
          mode = DmaMode::NZ2ND;
        } else if ((*logical)[0] != (*logical)[1] &&
                   sameShape(*dstShape,
                             SmallVector<int64_t>{(*logical)[1],
                                                  (*logical)[0]})) {
          mode = DmaMode::NZ2DN;
        } else {
          return fail("cannot derive fixpipe dma_mode: destination shape "
                      "matches neither the source logical [M,N] nor "
                      "non-square [N,M]; provide an explicit dma_mode");
        }
      } else {
        return fail("cannot derive fixpipe dma_mode for destination rank ")
               << dstShape->size();
      }
    }

    if (mode == DmaMode::NZ2NZ) {
      if (!dstShape || dstShape->size() != 4)
        return fail("dma_mode=Nz2NZ requires a rank-4 fractal destination");
      if (hasStaticShape(*dstShape)) {
        if (!isStaticPositiveShape(*dstShape, 4, 4))
          return fail("dma_mode=Nz2NZ requires positive static destination "
                      "dimensions");
        if (dstSpace == MemorySpace::UB) {
          __int128 blockStride =
              static_cast<__int128>((*dstShape)[1]) * (*dstShape)[2] * 16;
          if (blockStride > 65535)
            return fail("NZ2NZ UB destination block stride exceeds 65535 "
                        "elements");
        }
      }
    } else {
      if (!dstShape || dstShape->size() != 2)
        return fail("dma_mode=Nz2ND/Nz2DN requires a rank-2 destination");
      auto logical = getLogicalL0CShape(srcShape);
      if (!logical)
        return fail("cannot validate fixpipe dma_mode because the L0C source "
                    "logical shape is unavailable or overflows int64_t");
      if (hasStaticShape(*dstShape)) {
        SmallVector<int64_t> expected =
            mode == DmaMode::NZ2ND
                ? *logical
                : SmallVector<int64_t>{(*logical)[1], (*logical)[0]};
        if (!sameShape(*dstShape, expected))
          return fail("fixpipe dma_mode destination shape does not match its "
                      "rank-2 layout");
      }
    }

    if (auto fp = fixpipeAttr) {
      bool isL0CToL1 = dstSpace == MemorySpace::L1;
      bool isL0CToUB = dstSpace == MemorySpace::UB;
      if ((fp.getSplitChannels() || fp.getPadC0()) && !isL0CToL1)
        return fail("split_channels and pad_c0 apply only to L0C->L1");
      if ((fp.getUbSplit() || fp.getUbSubBlock()) && !isL0CToUB)
        return fail("ub_split and ub_sub_block apply only to L0C->UB");
      if (fp.getUbSplit() && fp.getUbSubBlock() &&
          fp.getUbSplit().getValue() != UBSplitMode::Single)
        return fail("ub_sub_block cannot be combined with a split ub_split");
    }

    const bool hasQuantScale = static_cast<bool>(quantScale);
    if (auto fp = fixpipeAttr; fp && fp.getPreQuant()) {
      auto pq = fp.getPreQuant().getValue();
      if (!preQuantMatchesDtypes(pq, srcElem, dstElem))
        return fail("fixpipe pre_quant mode is incompatible with source and "
                    "destination element types");
      if (hasQuantScale && !isQFPreQuant(pq))
        return fail("quant_scale in v1 requires a QF* pre_quant mode");
      if (!hasQuantScale && isQFPreQuant(pq))
        return fail("QF* pre_quant modes require a quant_scale operand");
    } else {
      auto derived = derivePreQuantFromDtypes(srcElem, dstElem, hasQuantScale);
      if (!derived) {
        if (hasQuantScale)
          return fail("quant_scale is not supported for this "
                      "source/destination dtype pair");
        return fail("unsupported fixpipe source/destination dtype pair");
      }
    }
  }

  return success();
}

LogicalResult CopyOp::verify() {
  if (failed(rejectPredicateBufferAccess(*this, getSrc(), "source")) ||
      failed(rejectPredicateBufferAccess(*this, getDst(), "destination")))
    return failure();

  if (auto view = dyn_cast<mlir::triton::tv::TensorViewType>(
          getSrc().getType());
      view && view.getEncoding())
    return emitOpError("DMA copy source tensor_view must be a base unencoded "
                       "view; encoded views are only supported by "
                       "tile.load/tile.store");
  if (auto view = dyn_cast<mlir::triton::tv::TensorViewType>(
          getDst().getType());
      view && view.getEncoding())
    return emitOpError("DMA copy destination tensor_view must be a base "
                       "unencoded view; encoded views are only supported by "
                       "tile.load/tile.store");

  if (getPredication().size() > 2)
    return emitOpError("expected at most a mask and a fill value");
  {
    auto extra = getExtra();
    unsigned predCount = 0;
    bool sawScalar = false;
    for (unsigned i = 0; i < extra.size(); ++i) {
      Type ty = extra[i].getType();
      if (ty.isF32()) {
        if (i + 1 != extra.size())
          return emitOpError("quant_scale must be the last operand");
        sawScalar = true;
      } else if (isa<RankedTensorType>(ty)) {
        if (sawScalar)
          return emitOpError("quant_scale must be the last operand");
        ++predCount;
      } else {
        return emitOpError("tile.copy optional operands must be ranked tensor "
                           "predication operands or a trailing f32 "
                           "quant_scale");
      }
    }
    if (predCount > 2)
      return emitOpError("expected at most a mask and a fill value");
  }

  auto isGMBuffer = [](Value v) {
    auto buf = dyn_cast<BufType>(v.getType());
    return buf && buf.getMemorySpace() == MemorySpace::GM;
  };
  if (isGMBuffer(getSrc()) || isGMBuffer(getDst()))
    return emitOpError("GM copy endpoint must be a base !tv.tensor_view, not a "
                       "GM !tile.buf; GM buffers cannot be tile.alloc'd");
  bool srcDma = isBufferOrViewEndpoint(getSrc());
  bool dstDma = isBufferOrViewEndpoint(getDst());
  auto isTypedEndpoint = [](Value value) {
    return isa<BufType, mlir::triton::tv::TensorViewType>(value.getType());
  };
  bool srcIsView = isa<mlir::triton::tv::TensorViewType>(getSrc().getType());
  bool dstIsView = isa<mlir::triton::tv::TensorViewType>(getDst().getType());
  if ((srcIsView && !isTypedEndpoint(getDst())) ||
      (dstIsView && !isTypedEndpoint(getSrc())))
    return emitOpError("tile.copy cannot mix a tensor_view endpoint with a "
                       "legacy pointer/pointer-tensor endpoint");
  if (isTypedEndpoint(getSrc()) && isTypedEndpoint(getDst())) {
    if (srcDma && dstDma) {
      auto srcSpace = getEndpointSpace(getSrc());
      auto dstSpace = getEndpointSpace(getDst());
      if (!srcSpace || !dstSpace)
        return emitOpError("DMA copy requires a local !tile.buf endpoint or a "
                           "base !tv.tensor_view GM endpoint");
      if (auto res = verifyDmaCopy(*this, *srcSpace, *dstSpace); failed(res))
        return failure();
      return success();
    }
    auto srcBuf = dyn_cast<BufType>(getSrc().getType());
    auto dstBuf = dyn_cast<BufType>(getDst().getType());
    bool legacyGenericCrossSpace =
        srcBuf && dstBuf && !isOnChipSpace(srcBuf.getMemorySpace()) &&
        !isOnChipSpace(dstBuf.getMemorySpace()) &&
        srcBuf.getMemorySpace() != dstBuf.getMemorySpace() &&
        getPredication().empty() && !getCachePolicyAttr() &&
        !getMxScaleAttr() && !getBiasLenAttr() && !getAtomicAttr() &&
        !getFixpipeAttr() && !getQuantScale();
    if (!legacyGenericCrossSpace)
      return emitOpError("unsupported mixed, same-space, or non-on-chip buffer "
                         "copy endpoints; DMA copy requires on-chip !tile.buf "
                         "endpoints or a base !tv.tensor_view GM endpoint");
    return success();
  }

  // DMA-only attributes are not valid on the legacy pointer paths.
  if (getCachePolicyAttr() || getMxScaleAttr() || getBiasLenAttr() ||
      getAtomicAttr() || getFixpipeAttr() || getQuantScale())
    return emitOpError("DMA copy attributes/operands require buffer or "
                       "base tensor_view endpoints");

  if (!getMask())
    return success();
  auto src = dyn_cast<BufType>(getSrc().getType());
  auto dst = dyn_cast<BufType>(getDst().getType());
  if (bool(src) == bool(dst))
    return emitOpError("masked copy requires exactly one buffer");
  auto buffer = src ? src : dst;
  auto mask = cast<RankedTensorType>(getMask().getType());
  if (!mask.getElementType().isInteger(1) || mask.getShape() != buffer.getShape())
    return emitOpError("mask must be an i1 tensor with the buffer shape");
  auto pointers = dyn_cast<RankedTensorType>((src ? getDst() : getSrc()).getType());
  auto ptr = pointers ? dyn_cast<mlir::triton::PointerType>(pointers.getElementType())
                      : mlir::triton::PointerType();
  if (!ptr || pointers.getShape() != buffer.getShape() ||
      ptr.getPointeeType() != buffer.getElementType())
    return emitOpError("pointer tensor must match the buffer shape and element type");
  if (auto other = getOther()) {
    if (!dst)
      return emitOpError("other requires a buffer destination");
    auto fill = cast<RankedTensorType>(other.getType());
    if (fill.getShape() != buffer.getShape() || fill.getElementType() != buffer.getElementType())
      return emitOpError("other must match the buffer shape and element type");
  }
  return success();
}

// Custom assembly format preserves the legacy tile.copy syntax and adds an
// optional quant_scale(%q : f32) group for fixpipe routes.
ParseResult CopyOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand src, dst;
  if (parser.parseOperand(src) || parser.parseArrow() ||
      parser.parseOperand(dst))
    return failure();

  SmallVector<OpAsmParser::UnresolvedOperand, 2> predOperands;
  SmallVector<Type, 2> predTypes;
  if (succeeded(parser.parseOptionalKeyword("mask"))) {
    OpAsmParser::UnresolvedOperand mask;
    Type maskTy;
    if (parser.parseOperand(mask) || parser.parseColonType(maskTy))
      return failure();
    predOperands.push_back(mask);
    predTypes.push_back(maskTy);
    if (succeeded(parser.parseOptionalKeyword("other"))) {
      OpAsmParser::UnresolvedOperand other;
      Type otherTy;
      if (parser.parseOperand(other) || parser.parseColonType(otherTy))
        return failure();
      predOperands.push_back(other);
      predTypes.push_back(otherTy);
    }
  }

  OpAsmParser::UnresolvedOperand quantScale;
  Type quantScaleTy;
  bool hasQuantScale = succeeded(parser.parseOptionalKeyword("quant_scale"));
  if (hasQuantScale) {
    if (parser.parseLParen() || parser.parseOperand(quantScale) ||
        parser.parseColonType(quantScaleTy) || parser.parseRParen())
      return failure();
    if (!quantScaleTy.isF32()) {
      parser.emitError(parser.getCurrentLocation(),
                       "quant_scale operand must have f32 type");
      return failure();
    }
  }

  SMLoc attrLoc = parser.getCurrentLocation();
  NamedAttrList attrs;
  if (parser.parseOptionalAttrDict(attrs) || parser.parseColon())
    return failure();
  Type srcTy, dstTy;
  if (parser.parseType(srcTy) || parser.parseComma() || parser.parseType(dstTy))
    return failure();

  if (parser.resolveOperand(src, srcTy, result.operands) ||
      parser.resolveOperand(dst, dstTy, result.operands) ||
      parser.resolveOperands(predOperands, predTypes,
                             parser.getCurrentLocation(), result.operands))
    return failure();
  if (hasQuantScale &&
      parser.resolveOperand(quantScale, quantScaleTy, result.operands))
    return failure();

  DictionaryAttr attrDict = parser.getBuilder().getDictionaryAttr(attrs);
  auto &props = result.getOrAddProperties<CopyOp::Properties>();
  if (failed(CopyOp::setPropertiesFromAttr(
          props, attrDict, [&]() { return parser.emitError(attrLoc); })))
    return failure();
  for (StringRef name : CopyOp::getAttributeNames())
    attrs.erase(name);
  result.attributes.append(attrs);
  return success();
}

void CopyOp::print(OpAsmPrinter &p) {
  p << ' ' << getSrc() << " -> " << getDst();
  if (Value mask = getMask())
    p << " mask " << mask << " : " << mask.getType();
  if (Value other = getOther())
    p << " other " << other << " : " << other.getType();
  if (Value qs = getQuantScale())
    p << " quant_scale(" << qs << " : " << qs.getType() << ")";
  p.printOptionalAttrDict((*this)->getAttrs());
  p << " : " << getSrc().getType() << ", " << getDst().getType();
}

//===----------------------------------------------------------------------===//
// LoadOp
//===----------------------------------------------------------------------===//

static LogicalResult verifyTensorViewAccess(Operation *op, Value view,
                                            Type payloadType,
                                            ValueRange indices,
                                            StringRef opName,
                                            StringRef payloadRole) {
  auto viewTy =
      dyn_cast<mlir::triton::tv::TensorViewType>(view.getType());
  if (!viewTy)
    return success();
  Attribute encoding = viewTy.getEncoding();
  if (!encoding)
    return op->emitOpError()
           << opName << " TensorView endpoint must carry an encoding";
  SmallVector<int64_t> tile;
  SmallVector<int64_t> sparseDims;
  if (auto pv = dyn_cast<mlir::triton::tv::PartitionViewAttr>(encoding)) {
    tile.assign(pv.getTile().begin(), pv.getTile().end());
  } else if (auto sv =
                 dyn_cast<mlir::triton::tv::StridedViewAttr>(encoding)) {
    tile.assign(sv.getTile().begin(), sv.getTile().end());
  } else if (auto gs =
                 dyn_cast<mlir::triton::tv::GatherScatterViewAttr>(encoding)) {
    tile.assign(gs.getTile().begin(), gs.getTile().end());
    sparseDims.assign(gs.getSparseDim().begin(), gs.getSparseDim().end());
  } else {
    return op->emitOpError()
           << opName << " TensorView endpoint has an unsupported encoding";
  }
  if (tile.size() != viewTy.getRank())
    return op->emitOpError()
           << opName << " TensorView encoding tile rank must match view rank";
  if (indices.size() != tile.size())
    return op->emitOpError()
           << opName << " expects " << tile.size()
           << " TensorView indices but got " << indices.size();
  for (unsigned dim = 0; dim < indices.size(); ++dim) {
    bool sparse = llvm::is_contained(sparseDims, static_cast<int64_t>(dim));
    Type idxTy = indices[dim].getType();
    if (sparse) {
      auto idxTensor = dyn_cast<RankedTensorType>(idxTy);
      if (!idxTensor || idxTensor.getRank() != 1)
        return op->emitOpError()
               << opName << " sparse index for dimension " << dim
               << " must be a rank-1 tensor";
      Type elemTy = idxTensor.getElementType();
      if (!elemTy.isIntOrIndex())
        return op->emitOpError()
               << opName << " sparse index for dimension " << dim
               << " must have an integer element type";
      if (!idxTensor.hasStaticShape() || idxTensor.getDimSize(0) != tile[dim])
        return op->emitOpError()
               << opName << " sparse index for dimension " << dim
               << " must have static shape [" << tile[dim] << "]";
    } else if (!idxTy.isIndex()) {
      return op->emitOpError()
             << opName << " dense index for dimension " << dim
             << " must be a scalar index";
    }
  }
  auto payload = dyn_cast<RankedTensorType>(payloadType);
  if (!payload)
    return op->emitOpError()
           << opName << " TensorView " << payloadRole
           << " must be a ranked tensor";
  if (payload.getRank() != static_cast<int64_t>(tile.size()) ||
      !llvm::equal(payload.getShape(), ArrayRef<int64_t>(tile)))
    return op->emitOpError()
           << opName << " TensorView " << payloadRole
           << " shape must match the view tile shape";
  if (payload.getElementType() != viewTy.getElementType())
    return op->emitOpError()
           << opName << " TensorView " << payloadRole
           << " element type must match the view element type";
  return success();
}

LogicalResult LoadOp::verify() {
  if (failed(rejectPredicateBufferAccess(*this, getSrc(), "load source")) ||
      failed(rejectPredicateBufferAccess(*this, getResult(), "load result")))
    return failure();
  if (failed(verifyTensorViewAccess(*this, getSrc(), getResult().getType(),
                                    getIndices(), "tile.load", "result")))
    return failure();
  return success();
}

// tile.load %src attr-dict : type($src) -> type($result)
// tile.load %src [%i0, %i1] attr-dict : type($src) -> type($result)
void LoadOp::print(OpAsmPrinter &p) {
  p << ' ' << getSrc();
  auto indices = getIndices();
  if (!indices.empty()) {
    p << " [";
    llvm::interleaveComma(indices, p,
                          [&](Value v) { p.printOperand(v); });
    p << "]";
  }
  p.printOptionalAttrDict((*this)->getAttrs());
  p << " : " << getSrc().getType();
  for (Value index : indices)
    p << ", " << index.getType();
  p << " -> " << getResult().getType();
}

ParseResult LoadOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand src;
  SmallVector<OpAsmParser::UnresolvedOperand, 4> indices;
  Type srcType, resultType;

  if (parser.parseOperand(src))
    return failure();

  // Optional [indices]
  if (succeeded(parser.parseOptionalLSquare())) {
    if (parser.parseOperandList(indices) || parser.parseRSquare())
      return failure();
  }

  if (parser.parseOptionalAttrDict(result.attributes) || parser.parseColon() ||
      parser.parseType(srcType))
    return failure();

  SmallVector<Type, 4> indexTypes;
  for (unsigned i = 0, e = indices.size(); i < e; ++i)
    if (parser.parseComma() || parser.parseType(indexTypes.emplace_back()))
      return failure();

  if (parser.parseArrow() || parser.parseType(resultType))
    return failure();

  if (parser.resolveOperand(src, srcType, result.operands) ||
      parser.resolveOperands(indices, indexTypes, parser.getCurrentLocation(),
                             result.operands))
    return failure();

  result.addTypes(resultType);
  return success();
}

//===----------------------------------------------------------------------===//
// StoreOp
//===----------------------------------------------------------------------===//

LogicalResult StoreOp::verify() {
  if (failed(rejectPredicateBufferAccess(*this, getSrc(), "store source")) ||
      failed(rejectPredicateBufferAccess(*this, getDst(), "store destination")))
    return failure();
  if (failed(verifyTensorViewAccess(*this, getDst(), getSrc().getType(),
                                    getIndices(), "tile.store", "source")))
    return failure();
  return success();
}

// tile.store %src -> %dst attr-dict : type($src), type($dst)
// tile.store %src -> %dst [%i0, %i1] attr-dict : type($src), type($dst)
void StoreOp::print(OpAsmPrinter &p) {
  p << ' ' << getSrc() << " -> " << getDst();
  auto indices = getIndices();
  if (!indices.empty()) {
    p << " [";
    llvm::interleaveComma(indices, p,
                          [&](Value v) { p.printOperand(v); });
    p << "]";
  }
  p.printOptionalAttrDict((*this)->getAttrs());
  p << " : " << getSrc().getType() << ", " << getDst().getType();
  for (Value index : indices)
    p << ", " << index.getType();
}

ParseResult StoreOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand src, dst;
  SmallVector<OpAsmParser::UnresolvedOperand, 4> indices;
  Type srcType, dstType;

  if (parser.parseOperand(src) || parser.parseArrow() ||
      parser.parseOperand(dst))
    return failure();

  // Optional [indices]
  if (succeeded(parser.parseOptionalLSquare())) {
    if (parser.parseOperandList(indices) || parser.parseRSquare())
      return failure();
  }

  if (parser.parseOptionalAttrDict(result.attributes) || parser.parseColon() ||
      parser.parseType(srcType) || parser.parseComma() ||
      parser.parseType(dstType))
    return failure();

  SmallVector<Type, 4> indexTypes;
  for (unsigned i = 0, e = indices.size(); i < e; ++i)
    if (parser.parseComma() || parser.parseType(indexTypes.emplace_back()))
      return failure();

  if (parser.resolveOperand(src, srcType, result.operands) ||
      parser.resolveOperand(dst, dstType, result.operands) ||
      parser.resolveOperands(indices, indexTypes, parser.getCurrentLocation(),
                             result.operands))
    return failure();

  return success();
}

//===----------------------------------------------------------------------===//
// VecFillOp
//===----------------------------------------------------------------------===//

LogicalResult VecFillOp::verify() {
  return rejectPredicateBufferAccess(*this, getBuf(), "vec_fill destination");
}

//===----------------------------------------------------------------------===//
// CubeLaunchOp
//===----------------------------------------------------------------------===//

LogicalResult CubeLaunchOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// CubeWaitOp
//===----------------------------------------------------------------------===//

LogicalResult CubeWaitOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// ReduceOp
//===----------------------------------------------------------------------===//

LogicalResult ReduceOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// ElemwiseOp
//===----------------------------------------------------------------------===//

LogicalResult ElemwiseOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// BroadcastOp
//===----------------------------------------------------------------------===//

LogicalResult BroadcastOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// CastOp
//===----------------------------------------------------------------------===//

LogicalResult CastOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// ToTensorOp
//===----------------------------------------------------------------------===//

LogicalResult ToTensorOp::verify() {
  if (failed(rejectPredicateBufferAccess(*this, getSrc(), "to_tensor source")))
    return failure();
  auto result = cast<ShapedType>(getResult().getType());
  if (isa<RankedTensorType>(result))
    return success();
  auto source = cast<BufType>(getSrc().getType());
  if (!result.hasRank() ||
      result.getShape() != source.getShape() ||
      result.getElementType() != source.getElementType())
    return emitOpError("storage view must preserve source shape and element type");
  return success();
}

//===----------------------------------------------------------------------===//
// StoreTensorOp
//===----------------------------------------------------------------------===//

LogicalResult StoreTensorOp::verify() {
  return rejectPredicateBufferAccess(*this, getDst(), "store_tensor destination");
}

//===----------------------------------------------------------------------===//
// SetFlagOp
//===----------------------------------------------------------------------===//

LogicalResult SetFlagOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// WaitFlagOp
//===----------------------------------------------------------------------===//

LogicalResult WaitFlagOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// PipeBarrierOp
//===----------------------------------------------------------------------===//

LogicalResult PipeBarrierOp::verify() {
  return success();
}
