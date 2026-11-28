#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

// ggml_mul_mat_id_set_negative_ids: zero the rows of dst, the result of mm or of a fusion that ends with it, whose id is
// negative (defined in ggml-cuda.cu)
void ggml_cuda_mul_mat_id_zero_negative(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * dst);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);
