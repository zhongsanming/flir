//===- CommonIRDialect.cpp - CommonIR Dialect registration --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the CommonIR dialect, registering all operations,
// attributes, and types.
//
//===----------------------------------------------------------------------===//

#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "triton-shared/Dialect/TensorView/IR/TensorViewDialect.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/Transforms/InliningUtils.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/SourceMgr.h"
#include "mlir/IR/DialectImplementation.h"

using namespace mlir;
using namespace mlir::triton::tile;

namespace {
struct CommonIRInlinerInterface : public DialectInlinerInterface {
  using DialectInlinerInterface::DialectInlinerInterface;

  // The call dialect enforces call-site restrictions such as noinline.
  bool isLegalToInline(Operation *, Region *, bool,
                       IRMapping &) const final {
    return true;
  }
};
} // namespace

void CommonIRDialect::initialize() {
  addInterfaces<CommonIRInlinerInterface>();
  addOperations<
#define GET_OP_LIST
#include "mlir-ext/Dialect/CommonIR/IR/CommonIROps.cpp.inc"
      >();
  addAttributes<
#define GET_ATTRDEF_LIST
#include "mlir-ext/Dialect/CommonIR/IR/CommonIROpsAttrDefs.cpp.inc"
      >();
  addTypes<
#define GET_TYPEDEF_LIST
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRTypes.cpp.inc"
      >();
}

#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.cpp.inc"
#include "mlir-ext/Dialect/CommonIR/IR/CommonIREnums.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "mlir-ext/Dialect/CommonIR/IR/CommonIROpsAttrDefs.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRTypes.cpp.inc"
// The operands are a single ordered variadic group so that generic two-operand
// copies defined before predication remain valid.
static ParseResult parseCopyPredication(
    OpAsmParser &parser, SmallVectorImpl<OpAsmParser::UnresolvedOperand> &values,
    SmallVectorImpl<Type> &types) {
  if (failed(parser.parseOptionalKeyword("mask")))
    return success();
  if (parser.parseOperand(values.emplace_back()) ||
      parser.parseColonType(types.emplace_back()))
    return failure();
  if (succeeded(parser.parseOptionalKeyword("other")))
    return failure(parser.parseOperand(values.emplace_back()) ||
                   parser.parseColonType(types.emplace_back()));
  return success();
}

static void printCopyPredication(OpAsmPrinter &printer, Operation *,
                                 OperandRange values, TypeRange types) {
  if (!values.empty())
    printer << "mask " << values[0] << " : " << types[0];
  if (values.size() > 1)
    printer << " other " << values[1] << " : " << types[1];
}

#define GET_OP_CLASSES
#include "mlir-ext/Dialect/CommonIR/IR/CommonIROps.cpp.inc"

namespace {

template <typename AttrTy, typename EnumTy>
static ParseResult parseEnumKeywordOrString(AsmParser &parser,
                                            AttrTy &out,
                                            StringRef key,
                                            StringRef what) {
  std::string word;
  if (parser.parseKeywordOrString(&word))
    return failure();
  std::optional<EnumTy> value;
  if constexpr (std::is_same_v<EnumTy, L2CachePolicy>)
    value = symbolizeL2CachePolicy(word);
  else if constexpr (std::is_same_v<EnumTy, DmaMode>)
    value = symbolizeDmaMode(word);
  else if constexpr (std::is_same_v<EnumTy, PreQuantMode>)
    value = symbolizePreQuantMode(word);
  else if constexpr (std::is_same_v<EnumTy, ReluMode>)
    value = symbolizeReluMode(word);
  else if constexpr (std::is_same_v<EnumTy, UBSplitMode>)
    value = symbolizeUBSplitMode(word);
  else if constexpr (std::is_same_v<EnumTy, SubBlock>)
    value = symbolizeSubBlock(word);
  if (!value)
    return parser.emitError(parser.getCurrentLocation())
           << "unknown " << what << " '" << word << "'";
  out = AttrTy::get(parser.getContext(), *value);
  (void)key;
  return success();
}

static ParseResult parseBoolValue(AsmParser &parser, BoolAttr &out) {
  if (succeeded(parser.parseOptionalKeyword("true"))) {
    out = BoolAttr::get(parser.getContext(), true);
    return success();
  }
  if (succeeded(parser.parseOptionalKeyword("false"))) {
    out = BoolAttr::get(parser.getContext(), false);
    return success();
  }
  return parser.emitError(parser.getCurrentLocation())
         << "expected true or false";
}

template <typename EnumTy, typename AttrTy>
static void printEnumAttr(AsmPrinter &p, StringRef key, AttrTy attr,
                          llvm::StringRef (*stringify)(EnumTy), bool &first) {
  if (!attr)
    return;
  if (!first)
    p << ", ";
  first = false;
  p << key << " = " << stringify(attr.getValue());
}

static void printBoolAttr(AsmPrinter &p, StringRef key, BoolAttr attr,
                          bool &first) {
  if (!attr)
    return;
  if (!first)
    p << ", ";
  first = false;
  p << key << " = " << (attr.getValue() ? "true" : "false");
}

} // namespace

//===----------------------------------------------------------------------===//
// FixpipeParamsAttr
//===----------------------------------------------------------------------===//

Attribute FixpipeParamsAttr::parse(AsmParser &parser, Type) {
  llvm::SMLoc loc = parser.getCurrentLocation();
  if (parser.parseLess())
    return {};
  DmaModeAttr dmaMode;
  PreQuantModeAttr preQuant;
  ReluModeAttr relu;
  BoolAttr splitChannels;
  BoolAttr padC0;
  UBSplitModeAttr ubSplit;
  SubBlockAttr ubSubBlock;
  if (!succeeded(parser.parseOptionalGreater())) {
    SmallVector<std::string, 8> seenKeys;
    while (true) {
      std::string key;
      if (parser.parseKeywordOrString(&key) || parser.parseEqual())
        return {};
      if (llvm::is_contained(seenKeys, key)) {
        parser.emitError(parser.getCurrentLocation(),
                         "duplicate fixpipe parameter '" + key + "'");
        return {};
      }
      seenKeys.push_back(key);
      ParseResult status = success();
      if (key == "dma_mode")
        status = parseEnumKeywordOrString<DmaModeAttr, DmaMode>(
            parser, dmaMode, key, "fixpipe dma_mode");
      else if (key == "pre_quant")
        status = parseEnumKeywordOrString<PreQuantModeAttr, PreQuantMode>(
            parser, preQuant, key, "fixpipe pre_quant");
      else if (key == "relu")
        status = parseEnumKeywordOrString<ReluModeAttr, ReluMode>(
            parser, relu, key, "fixpipe relu");
      else if (key == "split_channels")
        status = parseBoolValue(parser, splitChannels);
      else if (key == "pad_c0")
        status = parseBoolValue(parser, padC0);
      else if (key == "ub_split")
        status = parseEnumKeywordOrString<UBSplitModeAttr, UBSplitMode>(
            parser, ubSplit, key, "fixpipe ub_split");
      else if (key == "ub_sub_block")
        status = parseEnumKeywordOrString<SubBlockAttr, SubBlock>(
            parser, ubSubBlock, key, "fixpipe ub_sub_block");
      else
        status = parser.emitError(parser.getCurrentLocation(),
                                  "unknown fixpipe parameter '" + key + "'");
      if (failed(status))
        return {};
      if (succeeded(parser.parseOptionalGreater()))
        break;
      if (parser.parseComma())
        return {};
    }
  }
  return getChecked([&] { return parser.emitError(loc); }, parser.getContext(),
                    dmaMode, preQuant, relu, splitChannels, padC0, ubSplit,
                    ubSubBlock);
}

void FixpipeParamsAttr::print(AsmPrinter &p) const {
  p << "<";
  bool first = true;
  printEnumAttr(p, "dma_mode", getDmaMode(), stringifyDmaMode, first);
  printEnumAttr(p, "pre_quant", getPreQuant(), stringifyPreQuantMode, first);
  printEnumAttr(p, "relu", getRelu(), stringifyReluMode, first);
  printBoolAttr(p, "split_channels", getSplitChannels(), first);
  printBoolAttr(p, "pad_c0", getPadC0(), first);
  printEnumAttr(p, "ub_split", getUbSplit(), stringifyUBSplitMode, first);
  printEnumAttr(p, "ub_sub_block", getUbSubBlock(), stringifySubBlock, first);
  p << ">";
}
