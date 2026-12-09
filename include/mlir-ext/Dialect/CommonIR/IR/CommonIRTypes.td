//===-- CommonIRTypes.td - CommonIR type definitions ------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines CommonIR types: !tile.buf (mutable buffer) and
// !tile.tensor (immutable tensor view), both parameterized by shape,
// element type, and memory space.
//
//===----------------------------------------------------------------------===//

#ifndef TILE_IR_TYPES
#define TILE_IR_TYPES

include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.td"
include "mlir-ext/Dialect/CommonIR/IR/CommonIRAttrDefs.td"

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"

//===----------------------------------------------------------------------===//
// Type base class
//===----------------------------------------------------------------------===//

class CommonIR_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<CommonIR_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

//===----------------------------------------------------------------------===//
// !tile.buf<[shape], dtype, space> — mutable buffer type
//===----------------------------------------------------------------------===//

def CommonIR_BufType : CommonIR_Type<"Buf", "buf"> {
  let summary = "CommonIR mutable buffer type";
  let description = [{
    A !tile.buf represents a mutable buffer allocated in a specific memory space
    (GM, L1, L0A, L0B, L0C, UB, or a GPU space such as global/shared/local/register).
    It carries shape, element type, and memory space — enabling the IR to track
    physical buffer locations.

    Example:
    ```mlir
    !tile.buf<[128,128], f16, #tile.L1>
    !tile.buf<[2,128,128], f16, #tile.L0A>
    !tile.buf<[128,128], f16, #tile.shared>
    ```
  }];

  let parameters = (ins
    ArrayRefParameter<"int64_t">:$shape,
    "mlir::Type":$elementType,
    EnumParameter<CommonIR_MemorySpace>:$memorySpace
  );

  let assemblyFormat = "`<` `[` $shape `]` `,` $elementType `,` $memorySpace `>`";
}

//===----------------------------------------------------------------------===//
// !tile.tensor<[shape], dtype, space> — immutable tensor view type
//===----------------------------------------------------------------------===//

def CommonIR_TensorType : CommonIR_Type<"Tensor", "tensor"> {
  let summary = "CommonIR immutable tensor view type";
  let description = [{
    A !tile.tensor represents an immutable view of data in a specific memory
    space, typically used as the result of tile.to_tensor or tile.load.
    Unlike !tile.buf, it is read-only and is used as input to element-wise
    and reduce operations.

    Example:
    ```mlir
    !tile.tensor<[128,128], f32, #tile.UB>
    ```
  }];

  let parameters = (ins
    ArrayRefParameter<"int64_t">:$shape,
    "mlir::Type":$elementType,
    EnumParameter<CommonIR_MemorySpace>:$memorySpace
  );

  let assemblyFormat = "`<` `[` $shape `]` `,` $elementType `,` $memorySpace `>`";
}

//===----------------------------------------------------------------------===//
// !tile.vreg<64xf32> — vector-register value
//===----------------------------------------------------------------------===//

def CommonIR_VRegType : CommonIR_Type<"VReg", "vreg"> {
  let summary = "CommonIR vector-register value type";
  let description = [{
    A !tile.vreg represents a value held in a hardware vector register.  It
    carries only the register lane count and the element type; the storage
    location is implicitly the register file of the executing vector core.

    The lane count is normally the full register width divided by the element
    bit width (for example 64 lanes for f32 on a 2048-bit register).  A
    !tile.vreg value is produced by tile.vload and consumed by tile.vstore or
    tile.vop.  It is deliberately not a memory-backed type: use tile.to_tensor
    or tile.vreg_to_tensor when a value must participate in the regular
    Triton/linalg compute pipeline.

    Example:
    ```mlir
    !tile.vreg<64xf32>
    !tile.vreg<128xbf16>
    ```
  }];

  let parameters = (ins
    "int64_t":$lanes,
    "mlir::Type":$elementType
  );

  let assemblyFormat = "`<` $lanes `x` $elementType `>`";

  let extraClassDeclaration = [{
    /// Total number of bits occupied by one register value.
    int64_t getBitWidth() {
      return getLanes() * getElementType().getIntOrFloatBitWidth();
    }
  }];
}

#endif // TILE_IR_TYPES
