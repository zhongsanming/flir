//===-- CommonIROps.td - CommonIR operation definitions --------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines all CommonIR operations. CommonIR ops explicitly encode memory
// hierarchy, engine binding, data layout, synchronization, and async compute —
// enabling deterministic 1:1 lowering to HIVM (Ascend NPU).
//
//===----------------------------------------------------------------------===//

#ifndef TILE_IR_OPS
#define TILE_IR_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"

include "triton/Dialect/Triton/IR/TritonTypes.td"
include "triton/Dialect/Triton/IR/TritonInterfaces.td"

include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.td"
include "mlir-ext/Dialect/CommonIR/IR/CommonIRAttrDefs.td"
include "mlir-ext/Dialect/CommonIR/IR/CommonIRTypes.td"

//===----------------------------------------------------------------------===//
// Index operand constraint
//===----------------------------------------------------------------------===//
// An index operand of tile.load / tile.store selecting a position in a
// tensor_view. A scalar `index` selects a contiguous tile coordinate; a
// rank-1 integer tensor supplies the per-lane coordinates of a gather_scatter
// view sparse dimension.
def CommonIR_ViewIndex : AnyTypeOf<[Index, RankedTensorOf<[Index, I32, I64]>]>;

//===----------------------------------------------------------------------===//
// Op Base
//===----------------------------------------------------------------------===//

class CommonIR_Op<string mnemonic, list<Trait> traits = []> :
    Op<CommonIR_Dialect, mnemonic, traits> {
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Memory Operations
//===----------------------------------------------------------------------===//

// ---------------------------------------------------------------------------
// tile.alloc — Allocate a buffer in a specific memory space
// ---------------------------------------------------------------------------
def CommonIR_AllocOp : CommonIR_Op<"alloc", []> {
  let summary = "Allocate a buffer in a specific memory space";
  let description = [{
    Allocates a buffer with given shape, dtype, and memory space attributes.
    Returns a !tile.buf value that can be used by copy/subview/cube_launch ops.

    Example:
    ```mlir
    %buf = tile.alloc {space=#tile.UB, shape=[128,128], dtype=f32,
                       policy=#tile.single_buffer, layout=#tile.nd,
                       lifetime="loop_carried"}
             : !tile.buf<[128,128], f32, #tile.UB>
    ```
  }];

  let arguments = (ins
    CommonIR_MemorySpace:$space,
    OptionalAttr<I64ArrayAttr>:$shape,
    OptionalAttr<TypeAttr>:$dtype,
    OptionalAttr<CommonIR_Policy>:$policy,
    OptionalAttr<CommonIR_Layout>:$layout,
    OptionalAttr<CommonIR_Lifetime>:$lifetime,
    OptionalAttr<StrAttr>:$comment
  );

  let results = (outs Res<CommonIR_BufType, "", [MemAlloc]>:$result);

  let assemblyFormat = "attr-dict `:` type($result)";
}

// ---------------------------------------------------------------------------
// tile.subview — Extract a sub-view (slice) from a buffer
// ---------------------------------------------------------------------------
def CommonIR_SubViewOp : CommonIR_Op<"subview", [Pure]> {
  let summary = "Extract a sub-view (slice) from a buffer";
  let description = [{
    Creates a zero-copy view into a portion of a buffer. Used for slot
    selection from multi-buffered buffers (e.g., ping-pong slot extraction).

    Example:
    ```mlir
    %slot = tile.subview %buf[%off, %c0, %c0] [1, 128, 128] [1, 1, 1]
              : !tile.buf<[2,128,128],f16,#tile.L0A> -> !tile.buf<[128,128],f16,#tile.L0A>
    ```
  }];

  let arguments = (ins
    CommonIR_BufType:$source,
    Variadic<Index>:$offsets,
    I64ArrayAttr:$sizes,
    I64ArrayAttr:$strides
  );

  let results = (outs CommonIR_BufType:$result);

  let assemblyFormat = [{
    $source `[` $offsets `]` `[` $sizes `]` `[` $strides `]`
    attr-dict `:` type($source) `->` type($result)
  }];
}

// ---------------------------------------------------------------------------
// tile.gm_offset — Compute global memory address with strides
// ---------------------------------------------------------------------------
def CommonIR_GmOffsetOp : CommonIR_Op<"gm_offset", [Pure, SameVariadicOperandSize]> {
  let summary = "Compute global memory offset with multi-dimensional strides";
  let description = [{
    Computes a GM pointer from a base pointer and multi-dimensional indices
    with explicit strides. Replaces raw pointer arithmetic. Each index is
    paired with a stride, so `indices` and `strides` must have the same arity.

    Example:
    ```mlir
    %off = tile.gm_offset %Q [%bz, %by, %row, %c0] strides [%sQb, %sQh, %sQs, %sQd]
             : !tt.ptr<f16> -> !tt.ptr<f16>
    ```
  }];

  let arguments = (ins
    TT_Ptr:$base,
    Variadic<Index>:$indices,
    Variadic<Index>:$strides
  );

  let results = (outs TT_Ptr:$result);

  let assemblyFormat = [{
    $base `[` $indices `]` `strides` `[` $strides `]` attr-dict
    `:` type($base) `->` type($result)
  }];
}

// ---------------------------------------------------------------------------
// tile.copy — Copy data between memory regions with layout conversion
// ---------------------------------------------------------------------------
def CommonIR_CopyOp : CommonIR_Op<"copy", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Copy data between memory regions with optional layout conversion";
  let description = [{
    Copies data from source to destination, optionally performing layout
    conversion (e.g., ND→NZ for Cube operands) and transpose. A pointer-tensor
    copy can supply a per-element i1 mask. A masked read fills excluded
    lanes with other (zero by default); a masked write leaves them untouched.

    Example:
    ```mlir
    tile.copy %src → %dst {engine=#tile.mte2, src_layout=#tile.nd,
               dst_layout=#tile.nz<16,16>, transpose=true}
    ```
  }];

  let arguments = (ins
    AnyType:$src,
    AnyType:$dst,
    Variadic<TT_Tensor>:$predication,
    OptionalAttr<CommonIR_Engine>:$engine,
    OptionalAttr<CommonIR_Layout>:$src_layout,
    OptionalAttr<CommonIR_NZLayoutAttr>:$dst_nz_layout,
    OptionalAttr<UnitAttr>:$transpose,
    OptionalAttr<StrAttr>:$comment
  );

  // The trailing values are ordered as [mask, fill]; old generic IR with
  // just src and dst needs no operand-segment attribute.
  let extraClassDeclaration = [{
    ::mlir::Value getMask() {
      return getPredication().empty() ? ::mlir::Value() : getPredication().front();
    }
    ::mlir::Value getOther() {
      return getPredication().size() < 2 ? ::mlir::Value() : getPredication()[1];
    }
  }];
  // Keep builders for the original unpredicated operation source compatible.
  let builders = [OpBuilder<(ins "Value":$src, "Value":$dst,
      "EngineAttr":$engine, "LayoutAttr":$srcLayout, "NZLayoutAttr":$dstLayout,
      "UnitAttr":$transpose, "StringAttr":$comment), [{
    build($_builder, $_state, src, dst, ValueRange{}, engine, srcLayout,
          dstLayout, transpose, comment);
  }]>];

  let assemblyFormat = [{
    $src `->` $dst custom<CopyPredication>($predication, type($predication)) attr-dict `:` type($src) `,` type($dst)
  }];
}

// ---------------------------------------------------------------------------
// tile.load — Load data from GM to local memory
// ---------------------------------------------------------------------------
def CommonIR_LoadOp : CommonIR_Op<"load", [MemoryEffects<[MemRead]>]> {
  let summary = "Load data from global memory to local memory";
  let description = [{
    Loads a tensor from a GM pointer (or tensor_view with indices) into the
    specified destination memory space (typically UB for Vector compute).

    Examples:
    ```mlir
    // Pointer path:
    %t = tile.load %ptr {engine=#tile.mte2, dst_space=#tile.UB}
          : !tt.ptr<f32> -> !tile.tensor<[128,128],f32,#tile.UB>
    // TensorView path:
    %t = tile.load %view [%i0, %i1] : !tv.tensor_view<...> -> tensor<128x128xf16>
    ```
  }];

  let arguments = (ins
    AnyType:$src,
    Variadic<CommonIR_ViewIndex>:$indices,
    OptionalAttr<CommonIR_Engine>:$engine,
    OptionalAttr<CommonIR_MemorySpace>:$dst_space
  );

  let results = (outs AnyTypeOf<[CommonIR_TensorType, AnyRankedTensor]>:$result);

  let hasCustomAssemblyFormat = 1;
}

// ---------------------------------------------------------------------------
// tile.store — Store data from local memory to GM
// ---------------------------------------------------------------------------
def CommonIR_StoreOp : CommonIR_Op<"store", [MemoryEffects<[MemWrite]>]> {
  let summary = "Store data from local memory to global memory";
  let description = [{
    Stores a tensor from local memory (e.g., UB) to a GM pointer (or
    tensor_view with indices) destination.

    Examples:
    ```mlir
    // Pointer path:
    tile.store %tensor → %ptr {engine=#tile.mte3, src_layout=#tile.nd,
               dst_layout=#tile.nd}
    // TensorView path:
    tile.store %tensor -> %view [%i0, %i1] : tensor<128x128xf16>, !tv.tensor_view<...>
    ```
  }];

  let arguments = (ins
    AnyType:$src,
    AnyType:$dst,
    Variadic<CommonIR_ViewIndex>:$indices,
    OptionalAttr<CommonIR_Engine>:$engine,
    OptionalAttr<CommonIR_Layout>:$src_layout,
    OptionalAttr<CommonIR_Layout>:$dst_layout,
    OptionalAttr<StrAttr>:$comment,
    OptionalAttr<CommonIR_MemorySpace>:$src_space
  );

  let hasCustomAssemblyFormat = 1;
}

// ---------------------------------------------------------------------------
// tile.vec_fill — Fill a buffer with a scalar value (Vector engine)
// ---------------------------------------------------------------------------
def CommonIR_VecFillOp : CommonIR_Op<"vec_fill", [MemoryEffects<[MemWrite]>]> {
  let summary = "Fill a buffer with a scalar value on the Vector engine";
  let description = [{
    Initializes a buffer by broadcasting a scalar value. Typically used to
    reset running max/sum states or zero-fill accumulators.

    Example:
    ```mlir
    tile.vec_fill %buf, %ZERO_F32 {compute_unit=#tile.vector_core}
    ```
  }];

  let arguments = (ins
    AnyType:$buf,
    AnyType:$value,
    OptionalAttr<CommonIR_Engine>:$compute_unit
  );

  let assemblyFormat = "$buf `,` $value attr-dict `:` type($buf) `,` type($value)";
}

//===----------------------------------------------------------------------===//
// Compute Operations
//===----------------------------------------------------------------------===//

// ---------------------------------------------------------------------------
// tile.cube_launch — Async matrix multiply on Cube engine
// ---------------------------------------------------------------------------
def CommonIR_CubeLaunchOp : CommonIR_Op<"cube_launch", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Launch async matrix multiply on the Cube engine";
  let description = [{
    Asynchronously launches a matrix multiplication on the Cube engine.
    The operands a/b are from L1, acc from L0C, stage_a/stage_b from L0A/L0B
    (data staging), and dst is the GM output pointer.

    Returns a token that can be used with tile.cube_wait to synchronize.

    Example:
    ```mlir
    tile.cube_launch a(%q_l1) b(%k_l1) acc(%l0c0)
      stage_a(%l0a0) stage_b(%l0b0) dst(%m1_slot)
      {transpose_b=true, init=true, mma="128x128x128_f32_f16_f16"}
      : (!tile.buf<...>, !tile.buf<...>, ..., !tt.ptr<f32>)
    ```
  }];

  let arguments = (ins
    AnyType:$a,
    AnyType:$b,
    AnyType:$acc,
    AnyType:$stage_a,
    AnyType:$stage_b,
    TT_Ptr:$dst,
    OptionalAttr<UnitAttr>:$transpose_a,
    OptionalAttr<UnitAttr>:$transpose_b,
    OptionalAttr<UnitAttr>:$init,
    OptionalAttr<StrAttr>:$mma,
    OptionalAttr<StrAttr>:$comment
  );

  let assemblyFormat = [{
    `a` `(` $a `)` `b` `(` $b `)` `acc` `(` $acc `)`
    `stage_a` `(` $stage_a `)` `stage_b` `(` $stage_b `)` `dst` `(` $dst `)`
    attr-dict `:` `(` type($a) `,` type($b) `,` type($acc) `,`
    type($stage_a) `,` type($stage_b) `,` type($dst) `)`
  }];
}

// ---------------------------------------------------------------------------
// tile.cube_wait — Wait for Cube async operation completion
// ---------------------------------------------------------------------------
def CommonIR_CubeWaitOp : CommonIR_Op<"cube_wait", []> {
  let summary = "Wait for a Cube async operation to complete";
  let description = [{
    Blocks until the Cube async operation identified by the token completes.
    Used to drain the pipeline after cube_launch.

    Example:
    ```mlir
    tile.cube_wait %token
    ```
  }];

  let arguments = (ins);

  let assemblyFormat = "attr-dict";
}

// ---------------------------------------------------------------------------
// tile.reduce — Reduce a tensor along an axis
// ---------------------------------------------------------------------------
def CommonIR_ReduceOp : CommonIR_Op<"reduce", [Pure]> {
  let summary = "Reduce a tensor along a specified axis";
  let description = [{
    Performs a reduction along a given axis using the specified arithmetic
    operation. The scope attribute specifies which engine performs the reduce.

    Example:
    ```mlir
    %res = tile.reduce %tensor {axis=1, op=@arith.maximumf, scope=#tile.vector}
             : !tile.tensor<[128,128],f32,#tile.UB> -> !tile.tensor<[128,1],f32,#tile.UB>
    ```
  }];

  let arguments = (ins
    CommonIR_TensorType:$src,
    I64Attr:$axis,
    FlatSymbolRefAttr:$op,
    OptionalAttr<CommonIR_Engine>:$scope
  );

  let results = (outs CommonIR_TensorType:$result);

  let assemblyFormat = [{
    $src attr-dict `:` type($src) `->` type($result)
  }];
}

// ---------------------------------------------------------------------------
// tile.elemwise — Element-wise operation
// ---------------------------------------------------------------------------
def CommonIR_ElemwiseOp : CommonIR_Op<"elemwise", [Pure]> {
  let summary = "Element-wise operation (math function applied to tensor)";
  let description = [{
    Applies an element-wise operation (e.g., @math.exp) to input tensors.
    The function symbol references an MLIR standard function.

    Example:
    ```mlir
    %res = tile.elemwise @math.exp(%arg)
    ```
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$func,
    Variadic<CommonIR_TensorType>:$inputs
  );

  let results = (outs CommonIR_TensorType:$result);

  let assemblyFormat = "$func `(` $inputs `)` attr-dict `:` functional-type($inputs, $result)";
}

// ---------------------------------------------------------------------------
// tile.broadcast — Broadcast a tensor to a larger shape
// ---------------------------------------------------------------------------
def CommonIR_BroadcastOp : CommonIR_Op<"broadcast", [Pure]> {
  let summary = "Broadcast a tensor to a larger shape along an axis";
  let description = [{
    Broadcasts a tensor along a specified axis to match a target shape.
    Used to expand (e.g., [128,1] → [128,128]) for element-wise operations.

    Example:
    ```mlir
    %bc = tile.broadcast %tensor {axis=1, shape=[128,128]}
            : !tile.tensor<[128,1],f32,#tile.UB> -> !tile.tensor<[128,128],f32,#tile.UB>
    ```
  }];

  let arguments = (ins
    CommonIR_TensorType:$src,
    I64Attr:$axis,
    I64ArrayAttr:$shape
  );

  let results = (outs CommonIR_TensorType:$result);

  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
}

// ---------------------------------------------------------------------------
// tile.cast — Type conversion (e.g., f32 → f16)
// ---------------------------------------------------------------------------
def CommonIR_CastOp : CommonIR_Op<"cast", [Pure]> {
  let summary = "Type conversion between element types";
  let description = [{
    Converts element types of a tensor (e.g., f32 → f16 for GM write).

    Example:
    ```mlir
    %f16 = tile.cast %f32 : !tile.tensor<[128,128],f32,#tile.UB>
               -> !tile.tensor<[128,128],f16,#tile.UB>
    ```
  }];

  let arguments = (ins
    CommonIR_TensorType:$src
  );

  let results = (outs CommonIR_TensorType:$result);

  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
}

//===----------------------------------------------------------------------===//
// Tensor Conversion Operations
//===----------------------------------------------------------------------===//

// ---------------------------------------------------------------------------
// tile.to_tensor — Convert a buffer to an immutable tensor view
// ---------------------------------------------------------------------------
def CommonIR_ToTensorOp : CommonIR_Op<"to_tensor", [MemoryEffects<[MemRead]>]> {
  let summary = "Convert a buffer to a ranked tensor value";
  let description = [{
    Materializes a buffer as a standard ranked tensor so it can feed Triton
    compute ops (tt.dot, arith.*, math.*, reduce, ...). The result is a builtin
    RankedTensorType for computation. With a storage descriptor result, the
    operation exposes the same backing allocation for address-taking and
    aliases. The latter form must not materialize the buffer contents.

    Example:
    ```mlir
    %t = tile.to_tensor %buf : !tile.buf<[128,128],f16,l0a> -> tensor<128x128xf16>
    ```
  }];

  let arguments = (ins
    CommonIR_BufType:$src
  );

  // A storage view is a ranked memory descriptor with the source shape and
  // element type. A ranked tensor result still materializes the element values.
  let results = (outs AnyTypeOf<[TT_Tensor, Type<CPred<
    "::llvm::isa<::mlir::ShapedType>($_self) && "
    "!::llvm::isa<::mlir::TensorType, ::mlir::VectorType>($_self)">,
    "storage descriptor">], "ranked tensor or storage descriptor",
    "::mlir::ShapedType">:$result);

  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
}

// ---------------------------------------------------------------------------
// tile.store_tensor — Store a tensor into a buffer
// ---------------------------------------------------------------------------
def CommonIR_StoreTensorOp : CommonIR_Op<"store_tensor", [MemoryEffects<[MemWrite]>]> {
  let summary = "Store a tensor value into a buffer";
  let description = [{
    Writes a tensor value back into a mutable buffer. Inverse of
    tile.to_tensor.

    Example:
    ```mlir
    tile.store_tensor %tensor → %buf : !tile.tensor<[128,128],f32,#tile.UB>
    ```
  }];

  let arguments = (ins
    AnyTypeOf<[CommonIR_TensorType, AnyRankedTensor]>:$src,
    CommonIR_BufType:$dst
  );

  let assemblyFormat = "$src `->` $dst attr-dict `:` type($src) `,` type($dst)";
}

//===----------------------------------------------------------------------===//
// Synchronization Operations
//===----------------------------------------------------------------------===//

// ---------------------------------------------------------------------------
// tile.set_flag — Set a cross-engine synchronization flag
// ---------------------------------------------------------------------------
def CommonIR_SetFlagOp : CommonIR_Op<"set_flag", []> {
  let summary = "Set a cross-engine synchronization flag";
  let description = [{
    Signals that a producer pipe has completed its work, enabling the
    consumer pipe to proceed. Maps to AscendC SetFlag<HardEvent::X>().

    Example:
    ```mlir
    tile.set_flag [producer=PIPE_MTE3, consumer=PIPE_MTE2, event=EVENT_ID2]
    ```
  }];

  let arguments = (ins
    CommonIR_Pipe:$producer,
    CommonIR_Pipe:$consumer,
    CommonIR_EventID:$event
  );

  let assemblyFormat = [{
    `[` $producer `,` $consumer `,` $event `]` attr-dict
  }];
}

// ---------------------------------------------------------------------------
// tile.wait_flag — Wait for a cross-engine synchronization flag
// ---------------------------------------------------------------------------
def CommonIR_WaitFlagOp : CommonIR_Op<"wait_flag", []> {
  let summary = "Wait for a cross-engine synchronization flag";
  let description = [{
    Blocks until the specified producer pipe has set the event flag.
    Maps to AscendC WaitFlag<HardEvent::X>().

    Example:
    ```mlir
    tile.wait_flag [producer=PIPE_MTE2, consumer=PIPE_V, event=EVENT_ID3]
    ```
  }];

  let arguments = (ins
    CommonIR_Pipe:$producer,
    CommonIR_Pipe:$consumer,
    CommonIR_EventID:$event
  );

  let assemblyFormat = [{
    `[` $producer `,` $consumer `,` $event `]` attr-dict
  }];
}

// ---------------------------------------------------------------------------
// tile.pipe_barrier — Intra-engine pipeline barrier
// ---------------------------------------------------------------------------
def CommonIR_PipeBarrierOp : CommonIR_Op<"pipe_barrier", []> {
  let summary = "Intra-engine pipeline barrier (RAW hazard)";
  let description = [{
    Inserts a barrier within a single pipe/engine to ensure read-after-write
    hazards are resolved. Maps to AscendC PipeBarrier<PIPE_X>().

    Example:
    ```mlir
    tile.pipe_barrier [PIPE_V]
    ```
  }];

  let arguments = (ins
    CommonIR_Pipe:$pipe
  );

  let assemblyFormat = "`[` $pipe `]` attr-dict";
}

//===----------------------------------------------------------------------===//
// Tensor Layout
//===----------------------------------------------------------------------===//

def CommonIR_SetLayoutOp
    : CommonIR_Op<"set_layout", [Pure, SameOperandsAndResultShape,
                                SameOperandsAndResultElementType]> {
  let summary = "Require a layout for a tensor value";
  let description = [{
    Returns the same logical tensor with an explicit layout requirement.
    Shape and element type are unchanged. The layout is carried as an
    attribute; the tensor types may remain unencoded before layout assignment.

    Layout assignment uses the result as an anchor and may propagate the
    requirement to surrounding operations. If the source cannot adopt that
    layout, lowering must materialize a conversion. The target interprets and
    validates the layout attribute; CommonIR does not prescribe its format.
  }];

  let arguments = (ins TT_Tensor:$source, AnyAttr:$layout);
  let results = (outs TT_Tensor:$result);
  let hasVerifier = 0;
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

//===----------------------------------------------------------------------===//
// Explicit DMA routes
//===----------------------------------------------------------------------===//
//
// tile.dma is the unified spelling for the TLA DMA surface.  ``route`` names
// the source/destination memory-space pair (for example ``gm2ub``, ``gm2l1``,
// ``ub2l1``, ``l1tol0``, ``l0ctoub``); ``params`` carries the route-specific
// compile-time knobs (cache policy, layout mode, quantization, ...).  The
// Ascend lowering maps each route to the corresponding HIVM DMA operation.
def CommonIR_DmaOp : CommonIR_Op<"dma", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Explicit DMA transfer between memory spaces";
  let description = [{
    Copies data along an explicit hardware DMA route.  Both operands are
    buffers or shaped values; the route determines the pipe (MTE2/MTE3/FIX)
    and the optional layout conversion.

    Example:
    ```mlir
    tile.dma "gm2l1" %gm -> %l1 {params = {l2_cache_ctrl = 1 : i64}}
         : !tile.buf<[16,32], f16, #tile.GM>, !tile.buf<[16,32], f16, #tile.L1>
    ```
  }];

  let arguments = (ins
    AnyType:$src,
    AnyType:$dst,
    StrAttr:$route,
    OptionalAttr<DictionaryAttr>:$params
  );

  let assemblyFormat = "$route $src `->` $dst attr-dict `:` type($src) `,` type($dst)";
}

//===----------------------------------------------------------------------===//
// Vector-register (SIMD) operations
//===----------------------------------------------------------------------===//
//
// These operations form the register-level tier of CommonIR.  A tile.vreg is a
// pure value in the vector register file; the only memory traffic is explicit
// tile.vload / tile.vstore.  Arithmetic is expressed with tile.vop, which maps
// 1:1 onto the AVE vector instructions (ave.hir.*) on Ascend.
//
// They are intentionally separate from tile.load/tile.store: those move data
// between global memory and a memory space, whereas vload/vstore move data
// between a UB buffer and the register file of the executing vector core.

// ---------------------------------------------------------------------------
// tile.simd_scope — region executed by the vector (SIMD/VF) core
// ---------------------------------------------------------------------------
def CommonIR_SimdScopeOp : CommonIR_Op<"simd_scope",
    [SingleBlockImplicitTerminator<"YieldOp">]> {
  let summary = "Region of register-level SIMD operations";
  let description = [{
    Marks a region whose operations execute as a vector function (VF) on the
    vector core.  Register loads/stores and tile.vop arithmetic must be nested
    inside this scope; the Ascend lowering materializes it as a scope.scope
    carrying the HIVM vector-function markers.

    Example:
    ```mlir
    tile.simd_scope {
      %r = tile.vload %ub : !tile.buf<[64], f32, #tile.UB> -> !tile.vreg<64xf32>
      %s = tile.vop "abs" (%r) : (!tile.vreg<64xf32>) -> !tile.vreg<64xf32>
      tile.vstore %ub, %s : !tile.buf<[64], f32, #tile.UB>, !tile.vreg<64xf32>
      tile.yield
    }
    ```
  }];

  let regions = (region AnyRegion:$body);

  let assemblyFormat = "$body attr-dict";
}

def CommonIR_YieldOp : CommonIR_Op<"yield",
    [Pure, Terminator, HasParent<"SimdScopeOp">]> {
  let summary = "Terminator for tile.simd_scope";
  let arguments = (ins);
  let assemblyFormat = "attr-dict";
}

// ---------------------------------------------------------------------------
// tile.vload — UB buffer -> vector register
// ---------------------------------------------------------------------------
def CommonIR_VLoadOp : CommonIR_Op<"vload", [MemoryEffects<[MemRead]>]> {
  let summary = "Load a full vector register from a UB buffer";
  let description = [{
    Loads one vector register from a contiguous UB buffer (or subview).  The
    result lane count is carried by the !tile.vreg type.  ``dist`` selects the
    AVE load distribution and defaults to ``NORM``.

    Example:
    ```mlir
    %r = tile.vload %ub {dist = "NORM"}
         : !tile.buf<[64], f32, #tile.UB> -> !tile.vreg<64xf32>
    ```
  }];

  let arguments = (ins
    CommonIR_BufType:$src,
    OptionalAttr<StrAttr>:$dist
  );

  let results = (outs CommonIR_VRegType:$result);

  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
}

// ---------------------------------------------------------------------------
// tile.vstore — vector register -> UB buffer
// ---------------------------------------------------------------------------
def CommonIR_VStoreOp : CommonIR_Op<"vstore", [MemoryEffects<[MemWrite]>]> {
  let summary = "Store a full vector register into a UB buffer";
  let description = [{
    Stores one vector register to a contiguous UB buffer (or subview).
    ``dist`` selects the AVE store distribution and defaults to the element
    width (for example ``NORM_B32``).

    Example:
    ```mlir
    tile.vstore %ub, %r
         : !tile.buf<[64], f32, #tile.UB>, !tile.vreg<64xf32>
    ```
  }];

  let arguments = (ins
    CommonIR_BufType:$dst,
    CommonIR_VRegType:$value,
    OptionalAttr<StrAttr>:$dist
  );

  let assemblyFormat = "$dst `,` $value attr-dict `:` type($dst) `,` type($value)";
}

// ---------------------------------------------------------------------------
// tile.vstore_mask — predicated vector register store
// ---------------------------------------------------------------------------
def CommonIR_VStoreMaskOp : CommonIR_Op<"vstore_mask",
    [MemoryEffects<[MemWrite]>]> {
  let summary = "Predicated store of a vector register into a UB buffer";
  let description = [{
    Stores a vector register to UB under a predicate register.  The mask is a
    !tile.vreg with i1 element type and the same lane count as the value.

    Example:
    ```mlir
    tile.vstore_mask %ub, %r, %m
         : !tile.buf<[64], f32, #tile.UB>, !tile.vreg<64xf32>, !tile.vreg<64xi1>
    ```
  }];

  let arguments = (ins
    CommonIR_BufType:$dst,
    CommonIR_VRegType:$value,
    CommonIR_VRegType:$mask,
    OptionalAttr<StrAttr>:$dist
  );

  let assemblyFormat = [{
    $dst `,` $value `,` $mask attr-dict `:` type($dst) `,` type($value) `,` type($mask)
  }];
}

// ---------------------------------------------------------------------------
// tile.vop — register-level arithmetic
// ---------------------------------------------------------------------------
def CommonIR_VOp : CommonIR_Op<"vop", [Pure]> {
  let summary = "Element-wise vector-register operation";
  let description = [{
    Applies an element-wise operation to vector-register operands.  ``kind`` is
    a stable mnemonic (``add``, ``sub``, ``mul``, ``div``, ``max``, ``min``,
    ``and``, ``or``, ``xor``, ``abs``, ``neg``, ``not``, ``relu``, ``sqrt``,
    ``adds``, ``muls``, ``maxs``, ``mins``).  ``scalar_imms`` supplies the
    compile-time scalar operand for the vector-scalar forms; it is interpreted
    in the result element type.

    Example:
    ```mlir
    %c = tile.vop "add" (%a, %b) : (!tile.vreg<64xf32>, !tile.vreg<64xf32>)
                               -> !tile.vreg<64xf32>
    %d = tile.vop "muls" (%c) {scalar_imms = [2]} : (!tile.vreg<64xf32>)
                               -> !tile.vreg<64xf32>
    ```
  }];

  let arguments = (ins
    StrAttr:$kind,
    Variadic<CommonIR_VRegType>:$inputs,
    OptionalAttr<DenseI64ArrayAttr>:$scalar_imms,
    OptionalAttr<StrAttr>:$mode
  );

  let results = (outs CommonIR_VRegType:$result);

  let assemblyFormat = [{
    $kind `(` $inputs `)` attr-dict `:` type($inputs) `->` type($result)
  }];
}

#endif // TILE_IR_OPS
