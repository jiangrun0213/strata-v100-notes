// attn_part_wmma_sm70_kernel skeleton — engine/src/kernels/cuda/dflash2.cu
// Volta WMMA attention partial kernel for the DFlash2 drafter (sm_70, opt-in).
//
// Mirrors 1Cat-vLLM csrc/attention/sm70_grouped_long (fused_mma.h, flash_v100_traits.cuh):
//   - WMMA fragments 16x16x16 fp16 (mma.m8n8k4 under the hood), fp32 accumulator
//   - row-major q [rows][q_heads][128]; ring is head-major [head][slot][128] fp32 (cast to fp16 per chunk)
//   - online softmax over chunks of 128 keys, block-local keys appended after the ring
//
// Status: SKELETON — the fragment plumbing and the online-softmax loop must be
// filled in against the existing attn_part_kernel (same file, ~line 481) so the
// numerics match bit-for-bit. The f32 attn_part_kernel already runs on sm_70;
// this kernel is the speed path only.
#pragma once

#include "strata/kernels/dflash2.hpp"

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)

#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

__device__ __forceinline__ float df2_wmma_cast(float v) { return __half2float(__float2half(v)); }

template <bool BF16>
__global__ void attn_part_wmma_sm70_kernel(const float* q, const float* kring, const float* vring,
                                           const float* kblk, const float* vblk,
                                           const int32_t* anchor_pos, int ring_slots, int window,
                                           int kv_heads, int groups_per_kv, float* part,
                                           int variant, const int64_t* tag, const int32_t* epoch, bool causal) {
    // per (group, chunk) block: 128 threads = 4 warps; each warp owns one 16x16 tile
    const int group = blockIdx.x;
    const int chunk = blockIdx.y;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    // --- WMMA fragments (16x16x16, fp16 in / fp32 acc) ---
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    // TODO(port): load q tile (16 rows x 16 dims) as fp16 via df2_wmma_cast,
    // load k tile (16 keys x 16 dims) from the head-major ring / block-local keys,
    // wmma::mma_sync(acc, a_frag, b_frag, acc). Online softmax over the 128-key
    // chunk: per-lane partial max/sum kept in registers, row sums reduced with
    // df2_wave_sum / df2_wave_max (bit-exact butterfly, same as attn_part_kernel).

    // TODO(port): write partial scores into part[group][chunk][...] in the same
    // layout the existing attn_part_kernel uses (attn_merge_kernel<true> consumes
    // it unchanged).
}

#endif  // __CUDA_ARCH__ == 700