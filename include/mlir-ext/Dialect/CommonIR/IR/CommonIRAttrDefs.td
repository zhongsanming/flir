//===-- CommonIRAttrDefs.td - CommonIR attribute definitions -----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines CommonIR attributes: memory space, data layout, buffer policy,
// pipe types, event IDs, and engine attributes. These are used as operands /
// attributes on CommonIR ops to encode explicit hardware control.
//
//===----------------------------------------------------------------------===//

#ifndef TILE_IR_ATTRDEFS
#define TILE_IR_ATTRDEFS

include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.td"

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"

//===----------------------------------------------------------------------===//
// Attribute base class
//===----------------------------------------------------------------------===//

class CommonIR_Attr<string name, string attrMnemonic, list<Trait> traits = []>
    : AttrDef<CommonIR_Dialect, name, traits> {
  let mnemonic = attrMnemonic;
}

//===----------------------------------------------------------------------===//
// Memory Space Enum
//===----------------------------------------------------------------------===//

def CommonIR_MemorySpace : I64EnumAttr<
  "MemorySpace", "CommonIR memory space", [
    I64EnumAttrCase<"GM",  0, "gm">,
    I64EnumAttrCase<"L1",  1, "l1">,
    I64EnumAttrCase<"L0A", 2, "l0a">,
    I64EnumAttrCase<"L0B", 3, "l0b">,
    I64EnumAttrCase<"L0C", 4, "l0c">,
    I64EnumAttrCase<"UB",  5, "ub">,
    I64EnumAttrCase<"Global",   6, "global">,
    I64EnumAttrCase<"Shared",   7, "shared">,
    I64EnumAttrCase<"Local",    8, "local">,
    I64EnumAttrCase<"Register", 9, "register">,
    I64EnumAttrCase<"BT",      10, "bt">,
    I64EnumAttrCase<"FB",      11, "fb">,
  ]> {
  let cppNamespace = "::mlir::triton::tile";
}

//===----------------------------------------------------------------------===//
// DMA copy route enums
//===----------------------------------------------------------------------===//

def CommonIR_L2CachePolicy : I64EnumAttr<
  "L2CachePolicy", "CommonIR GM L2 cache policy", [
    I64EnumAttrCase<"Default",     0, "default">,
    I64EnumAttrCase<"EvictFirst",  1, "evict_first">,
    I64EnumAttrCase<"EvictLast",   2, "evict_last">,
    I64EnumAttrCase<"NoAllocate",  3, "no_allocate">,
  ]> {
  let cppNamespace = "::mlir::triton::tile";
}

def CommonIR_DmaMode : I64EnumAttr<
  "DmaMode", "CommonIR fixpipe DMA mode", [
    I64EnumAttrCase<"NZ2NZ", 0, "nz2nz">,
    I64EnumAttrCase<"NZ2ND", 1, "nz2nd">,
    I64EnumAttrCase<"NZ2DN", 2, "nz2dn">,
  ]> {
  let cppNamespace = "::mlir::triton::tile";
}

def CommonIR_PreQuantMode : I64EnumAttr<
  "PreQuantMode", "CommonIR fixpipe pre-quant mode", [
    I64EnumAttrCase<"NoQuant",       0, "no_quant">,
    I64EnumAttrCase<"F322F16",       1, "f322f16">,
    I64EnumAttrCase<"F322BF16",      2, "f322bf16">,
    I64EnumAttrCase<"S322I8",        3, "s322i8">,
    I64EnumAttrCase<"QF322F16Pre",   4, "qf322f16_pre">,
    I64EnumAttrCase<"QF322BF16Pre",  5, "qf322bf16_pre">,
    I64EnumAttrCase<"QF322F32Pre",   6, "qf322f32_pre">,
  ]> {
  let cppNamespace = "::mlir::triton::tile";
}

def CommonIR_ReluMode : I64EnumAttr<
  "ReluMode", "CommonIR fixpipe relu mode", [
    I64EnumAttrCase<"None",      0, "none">,
    I64EnumAttrCase<"Relu",      1, "relu">,
    I64EnumAttrCase<"LeakyRelu", 2, "leaky_relu">,
    I64EnumAttrCase<"Prelu",     3, "prelu">,
  ]> {
  let cppNamespace = "::mlir::triton::tile";
}

def CommonIR_UBSplitMode : I64EnumAttr<
  "UBSplitMode", "CommonIR fixpipe UB split mode", [
    I64EnumAttrCase<"Single",      0, "single">,
    I64EnumAttrCase<"RowSplit",    1, "row_split">,
    I64EnumAttrCase<"ColumnSplit", 2, "column_split">,
  ]> {
  let cppNamespace = "::mlir::triton::tile";
}

def CommonIR_SubBlock : I64EnumAttr<
  "SubBlock", "CommonIR fixpipe UB sub-block", [
    I64EnumAttrCase<"Sub0", 0, "sub0">,
    I64EnumAttrCase<"Sub1", 1, "sub1">,
  ]> {
  let cppNamespace = "::mlir::triton::tile";
}

def CommonIR_AtomicKind : I64EnumAttr<
  "AtomicKind", "CommonIR store atomic kind", [
    I64EnumAttrCase<"None", 0, "none">,
    I64EnumAttrCase<"Add",  1, "add">,
    I64EnumAttrCase<"Max",  2, "max">,
    I64EnumAttrCase<"Min",  3, "min">,
  ]> {
  let cppNamespace = "::mlir::triton::tile";
}

// #tile.fixpipe<dma_mode = nz2nz, pre_quant = no_quant, relu = none,
//               split_channels = false, pad_c0 = true,
//               ub_split = single, ub_sub_block = sub0>
def CommonIR_FixpipeParamsAttr : CommonIR_Attr<"FixpipeParams", "fixpipe"> {
  let summary = "Fixpipe route parameters grouped on tile.copy";
  let parameters = (ins
    OptionalParameter<"::mlir::triton::tile::DmaModeAttr">:$dma_mode,
    OptionalParameter<"::mlir::triton::tile::PreQuantModeAttr">:$pre_quant,
    OptionalParameter<"::mlir::triton::tile::ReluModeAttr">:$relu,
    OptionalParameter<"::mlir::BoolAttr">:$split_channels,
    OptionalParameter<"::mlir::BoolAttr">:$pad_c0,
    OptionalParameter<"::mlir::triton::tile::UBSplitModeAttr">:$ub_split,
    OptionalParameter<"::mlir::triton::tile::SubBlockAttr">:$ub_sub_block);
  let hasCustomAssemblyFormat = 1;
}

//===----------------------------------------------------------------------===//
// Data Layout Enum
//===----------------------------------------------------------------------===//

def CommonIR_Layout : I64EnumAttr<
  "Layout", "CommonIR data layout format", [
    I64EnumAttrCase<"ND",  0, "nd">,
    I64EnumAttrCase<"NZ",  1, "nz">,
  ]> {
  let cppNamespace = "::mlir::triton::tile";
}

//===----------------------------------------------------------------------===//
// Buffer Policy Enum
//===----------------------------------------------------------------------===//

def CommonIR_Policy : I64EnumAttr<
  "Policy", "CommonIR buffer policy", [
    I64EnumAttrCase<"SingleBuffer", 0, "single_buffer">,
    I64EnumAttrCase<"DoubleBuffer", 1, "double_buffer">,
  ]> {
  let cppNamespace = "::mlir::triton::tile";
}

//===----------------------------------------------------------------------===//
// Engine Enum
//===----------------------------------------------------------------------===//

def CommonIR_Engine : I64EnumAttr<
  "Engine", "CommonIR engine type", [
    I64EnumAttrCase<"Cube",    0, "cube">,
    I64EnumAttrCase<"Vector",  1, "vector">,
    I64EnumAttrCase<"MTE2",    2, "mte2">,
    I64EnumAttrCase<"MTE3",    3, "mte3">,
    I64EnumAttrCase<"MTE1",    4, "mte1">,
    I64EnumAttrCase<"FixPipe", 5, "fixpipe">,
  ]> {
  let cppNamespace = "::mlir::triton::tile";
}

//===----------------------------------------------------------------------===//
// Pipe Enum (for set_flag / wait_flag / pipe_barrier)
//===----------------------------------------------------------------------===//

def CommonIR_Pipe : I64EnumAttr<
  "Pipe", "CommonIR pipe type for cross-engine synchronization", [
    I64EnumAttrCase<"PIPE_M",    0, "PIPE_M">,
    I64EnumAttrCase<"PIPE_V",    1, "PIPE_V">,
    I64EnumAttrCase<"PIPE_MTE1", 2, "PIPE_MTE1">,
    I64EnumAttrCase<"PIPE_MTE2", 3, "PIPE_MTE2">,
    I64EnumAttrCase<"PIPE_MTE3", 4, "PIPE_MTE3">,
    I64EnumAttrCase<"PIPE_FIX",  5, "PIPE_FIX">,
    I64EnumAttrCase<"PIPE_S",    6, "PIPE_S">,
  ]> {
  let cppNamespace = "::mlir::triton::tile";
}

//===----------------------------------------------------------------------===//
// Event ID Enum
//===----------------------------------------------------------------------===//

def CommonIR_EventID : I64EnumAttr<
  "EventID", "CommonIR hardware event IDs for cross-engine synchronization", [
    I64EnumAttrCase<"EVENT_ID0", 0, "EVENT_ID0">,
    I64EnumAttrCase<"EVENT_ID1", 1, "EVENT_ID1">,
    I64EnumAttrCase<"EVENT_ID2", 2, "EVENT_ID2">,
    I64EnumAttrCase<"EVENT_ID3", 3, "EVENT_ID3">,
    I64EnumAttrCase<"EVENT_ID4", 4, "EVENT_ID4">,
    I64EnumAttrCase<"EVENT_ID5", 5, "EVENT_ID5">,
  ]> {
  let cppNamespace = "::mlir::triton::tile";
}

//===----------------------------------------------------------------------===//
// NZ Fractal Layout Attribute (for Cube operands)
//===----------------------------------------------------------------------===//

def CommonIR_NZLayoutAttr : CommonIR_Attr<"NZLayout", "nz"> {
  let summary = "NZ fractal layout attribute for Cube operands";
  let description = [{
    Specifies the NZ (Z-order) fractal layout used for Cube MMA operands.
    The fractal_h and fractal_w parameters define the fractal tile size
    (typically 16x16 for Ascend 910B).
  }];
  let parameters = (ins
    "int64_t":$fractal_h,
    "int64_t":$fractal_w
  );
  let assemblyFormat = "`<` $fractal_h `x` $fractal_w `>`";
}

//===----------------------------------------------------------------------===//
// Alloc lifetime attribute
//===----------------------------------------------------------------------===//

def CommonIR_Lifetime : I64EnumAttr<
  "Lifetime", "CommonIR buffer lifetime policy", [
    I64EnumAttrCase<"Default",      0, "default">,
    I64EnumAttrCase<"LoopCarried",  1, "loop_carried">,
  ]> {
  let cppNamespace = "::mlir::triton::tile";
}

#endif // TILE_IR_ATTRDEFS
