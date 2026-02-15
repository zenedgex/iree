// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Codegen/Common/GPU/Passes.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::iree_compiler {

#define GEN_PASS_DEF_GPUCANONICALIZEIDSPASS
#include "iree/compiler/Codegen/Common/GPU/Passes.h.inc"

namespace {

/// Get workgroup size, trying translation info first, then
/// hal.executable.export fallback if it's already been sent to the export.
static std::optional<SmallVector<int64_t>>
getWorkgroupSizeWithFallback(FunctionOpInterface funcOp) {
  // Try translation info first.
  std::optional<SmallVector<int64_t>> result = getWorkgroupSize(funcOp);
  if (result) {
    return result;
  }
  // Fall back to hal.executable.export attributes.
  std::optional<IREE::HAL::ExecutableExportOp> exportOp = getEntryPoint(funcOp);
  if (!exportOp) {
    return std::nullopt;
  }
  std::optional<ArrayAttr> wgSize = exportOp->getWorkgroupSize();
  if (!wgSize) {
    return std::nullopt;
  }
  SmallVector<int64_t> sizes;
  for (Attribute attr : *wgSize) {
    sizes.push_back(cast<IntegerAttr>(attr).getInt());
  }
  return sizes;
}

/// Get subgroup size, trying translation info first, then
/// hal.executable.export.
static std::optional<int64_t>
getSubgroupSizeWithFallback(FunctionOpInterface funcOp) {
  // Try translation info first.
  std::optional<int64_t> result = getSubgroupSize(funcOp);
  if (result) {
    return result;
  }
  // Fall back to hal.executable.export attributes.
  std::optional<IREE::HAL::ExecutableExportOp> exportOp = getEntryPoint(funcOp);
  if (!exportOp) {
    return std::nullopt;
  }
  std::optional<IntegerAttr> sgSize = exportOp->getSubgroupSizeAttr();
  if (!sgSize) {
    return std::nullopt;
  }
  return sgSize->getInt();
}

/// Helper to get workgroup size from the enclosing function.
static std::optional<SmallVector<int64_t>> getFuncWorkgroupSize(Operation *op) {
  auto funcOp = op->getParentOfType<FunctionOpInterface>();
  if (!funcOp) {
    return std::nullopt;
  }
  return getWorkgroupSizeWithFallback(funcOp);
}

/// Helper to get subgroup size from the enclosing function.
static std::optional<int64_t> getFuncSubgroupSize(Operation *op) {
  auto funcOp = op->getParentOfType<FunctionOpInterface>();
  if (!funcOp) {
    return std::nullopt;
  }
  return getSubgroupSizeWithFallback(funcOp);
}

/// Helper to compute the linear thread ID from the 3D thread IDs and workgroup
/// sizes:
///   linear = tid.x + wgSize.x * (tid.y + wgSize.y * tid.z)
static Value createLinearThreadId(OpBuilder &builder, Location loc,
                                  ArrayRef<int64_t> workgroupSize) {
  // Start from the innermost dimension (z) and work outward.
  Value result;
  if (workgroupSize[2] != 1) {
    result = gpu::ThreadIdOp::create(builder, loc, gpu::Dimension::z);
  }
  if (workgroupSize[1] != 1) {
    Value tidY = gpu::ThreadIdOp::create(builder, loc, gpu::Dimension::y);
    if (result) {
      Value dimY =
          arith::ConstantIndexOp::create(builder, loc, workgroupSize[1]);
      result = arith::MulIOp::create(builder, loc, result, dimY);
      result = arith::AddIOp::create(builder, loc, tidY, result);
    } else {
      result = tidY;
    }
  }
  // X dimension is always present.
  Value tidX = gpu::ThreadIdOp::create(builder, loc, gpu::Dimension::x);
  if (result) {
    Value dimX = arith::ConstantIndexOp::create(builder, loc, workgroupSize[0]);
    result = arith::MulIOp::create(builder, loc, result, dimX);
    result = arith::AddIOp::create(builder, loc, tidX, result);
  } else {
    result = tidX;
  }
  return result;
}

//===----------------------------------------------------------------------===//
// Fold gpu.subgroup_size to a constant.
//===----------------------------------------------------------------------===//

struct FoldSubgroupSize final : OpRewritePattern<gpu::SubgroupSizeOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(gpu::SubgroupSizeOp op,
                                PatternRewriter &rewriter) const override {
    std::optional<int64_t> subgroupSize = getFuncSubgroupSize(op);
    if (!subgroupSize) {
      return rewriter.notifyMatchFailure(op, "no subgroup size in "
                                             "translation info");
    }
    rewriter.replaceOpWithNewOp<arith::ConstantIndexOp>(op, *subgroupSize);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Fold gpu.block_dim to a constant.
//===----------------------------------------------------------------------===//

struct FoldBlockDim final : OpRewritePattern<gpu::BlockDimOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(gpu::BlockDimOp op,
                                PatternRewriter &rewriter) const override {
    std::optional<SmallVector<int64_t>> workgroupSize =
        getFuncWorkgroupSize(op);
    if (!workgroupSize) {
      return rewriter.notifyMatchFailure(op, "no workgroup size in "
                                             "translation info");
    }
    int64_t dimIndex = static_cast<int64_t>(op.getDimension());
    if (dimIndex >= static_cast<int64_t>(workgroupSize->size())) {
      return rewriter.notifyMatchFailure(op, "dimension out of range");
    }
    rewriter.replaceOpWithNewOp<arith::ConstantIndexOp>(
        op, (*workgroupSize)[dimIndex]);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Fold gpu.thread_id to zero when the dimension has size 1.
//===----------------------------------------------------------------------===//

struct FoldThreadIdToZero final : OpRewritePattern<gpu::ThreadIdOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(gpu::ThreadIdOp op,
                                PatternRewriter &rewriter) const override {
    std::optional<SmallVector<int64_t>> workgroupSize =
        getFuncWorkgroupSize(op);
    if (!workgroupSize) {
      return rewriter.notifyMatchFailure(op, "no workgroup size in "
                                             "translation info");
    }
    int64_t dimIndex = static_cast<int64_t>(op.getDimension());
    if (dimIndex >= static_cast<int64_t>(workgroupSize->size())) {
      return rewriter.notifyMatchFailure(op, "dimension out of range");
    }
    if ((*workgroupSize)[dimIndex] != 1) {
      return rewriter.notifyMatchFailure(op, "workgroup dimension is not 1");
    }
    rewriter.replaceOpWithNewOp<arith::ConstantIndexOp>(op, 0);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Rewrite gpu.subgroup_id using thread_id linearization.
//===----------------------------------------------------------------------===//

struct RewriteSubgroupId final : OpRewritePattern<gpu::SubgroupIdOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(gpu::SubgroupIdOp op,
                                PatternRewriter &rewriter) const override {
    std::optional<SmallVector<int64_t>> workgroupSize =
        getFuncWorkgroupSize(op);
    std::optional<int64_t> subgroupSize = getFuncSubgroupSize(op);
    if (!workgroupSize || !subgroupSize) {
      return rewriter.notifyMatchFailure(
          op, "missing workgroup or subgroup size in translation info");
    }

    Location loc = op.getLoc();
    Value linear = createLinearThreadId(rewriter, loc, *workgroupSize);
    Value sgSize = arith::ConstantIndexOp::create(rewriter, loc, *subgroupSize);
    rewriter.replaceOpWithNewOp<arith::DivUIOp>(op, linear, sgSize);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Rewrite gpu.lane_id using thread_id linearization.
//===----------------------------------------------------------------------===//

struct RewriteLaneId final : OpRewritePattern<gpu::LaneIdOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(gpu::LaneIdOp op,
                                PatternRewriter &rewriter) const override {
    std::optional<SmallVector<int64_t>> workgroupSize =
        getFuncWorkgroupSize(op);
    std::optional<int64_t> subgroupSize = getFuncSubgroupSize(op);
    if (!workgroupSize || !subgroupSize) {
      return rewriter.notifyMatchFailure(
          op, "missing workgroup or subgroup size in translation info");
    }

    Location loc = op.getLoc();
    Value linear = createLinearThreadId(rewriter, loc, *workgroupSize);
    Value sgSize = arith::ConstantIndexOp::create(rewriter, loc, *subgroupSize);
    rewriter.replaceOpWithNewOp<arith::RemUIOp>(op, linear, sgSize);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Fold gpu.num_subgroups to a constant.
//===----------------------------------------------------------------------===//

struct FoldNumSubgroups final : OpRewritePattern<gpu::NumSubgroupsOp> {
  using Base::Base;

  LogicalResult matchAndRewrite(gpu::NumSubgroupsOp op,
                                PatternRewriter &rewriter) const override {
    std::optional<SmallVector<int64_t>> workgroupSize =
        getFuncWorkgroupSize(op);
    std::optional<int64_t> subgroupSize = getFuncSubgroupSize(op);
    if (!workgroupSize || !subgroupSize) {
      return rewriter.notifyMatchFailure(
          op, "missing workgroup or subgroup size in translation info");
    }

    int64_t totalThreads = 1;
    for (int64_t dim : *workgroupSize) {
      totalThreads *= dim;
    }
    int64_t numSubgroups = totalThreads / *subgroupSize;
    rewriter.replaceOpWithNewOp<arith::ConstantIndexOp>(op, numSubgroups);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pass implementation.
//===----------------------------------------------------------------------===//

struct GPUCanonicalizeIDsPass final
    : impl::GPUCanonicalizeIDsPassBase<GPUCanonicalizeIDsPass> {
  void runOnOperation() override {
    FunctionOpInterface funcOp = getOperation();
    std::optional<SmallVector<int64_t>> workgroupSize =
        getWorkgroupSizeWithFallback(funcOp);
    std::optional<int64_t> subgroupSize = getSubgroupSizeWithFallback(funcOp);
    // Both are needed. Bail gracefully if missing (not an error).
    if (!workgroupSize || !subgroupSize) {
      return;
    }
    MLIRContext *ctx = &getContext();
    RewritePatternSet patterns(ctx);
    patterns.add<FoldSubgroupSize, FoldBlockDim, FoldThreadIdToZero,
                 RewriteSubgroupId, RewriteLaneId, FoldNumSubgroups>(ctx);
    if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::iree_compiler
