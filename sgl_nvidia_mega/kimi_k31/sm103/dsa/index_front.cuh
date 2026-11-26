// SPDX-License-Identifier: Apache-2.0
// K3.1 sparse verify index front for 1-64 rows, as one PDL kernel over the folded MLA projection.
//
// The verify's packed projection carries the indexer's wk and weights_proj rows after [qkv-a | gate], so its
// output row holds q_a ([0, 1536)), the pre-LayerNorm index key ([key_col, key_col + 128)) and the head gate
// ([gate_col, gate_col + 32)), each one BF16 rounding of an FP32-accumulated BF16 GEMM, as stock's separate GEMMs.
// This kernel replaces the rest of stock's index chain (LayerNorm -> fused_store_index_k_cache; rmsnorm -> wq_b mm ->
// act_quant + bf16 head gate) with the same method and rounding points:
//   key   = bf16(LayerNorm128(k) * w + b)                    (FP32 math, FP32 affine)
//   kscale = max(amax(key), 1e-4) / 448; cache = e4m3_rn(clamp(key * (1/kscale), +-448)), kscale stored FP32
//   xn    = bf16(x * rsqrt(mean(x^2) + eps) * w_qa)          (x = q_a)
//   q     = bf16(xn @ wq_b^T)                                (FP32 accumulation; one BF16 rounding)
//   scale = max(amax_128(q), 1e-4) * (1/448);  q8 = e4m3_rn(clamp(q / scale, +-448))   (per row and head)
//   w     = float(bf16(gate * 32^-0.5)) * scale * 128^-0.5
// Only FP32 summation orders differ from stock (and the GEMM producing key/gate: the packed split-K projection).
//
// The index-K store is written before this grid completes; the scoring kernel that reads the cache is launched after
// it on the same stream (DeepGEMM: no programmatic launch), so it reads this step's keys.
//
// Grid: 32 index heads x kSplit CTAs (one cluster per head). Up to 16 rows each CTA owns 16 rows of its head's wq_b
// block (staged into SMEM before griddepcontrol.wait: weights only) and walks the verify rows in tiles of 16; wider
// steps split K over the cluster instead (index_front_wide_kernel). The head's amax meets through DSMEM with one
// cluster barrier. CTA c (< rows) also normalizes and stores row c's index key.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cstdint>

namespace k31_index_front {

constexpr int kHeads = 32, kDim = 128, kLora = 1536, kMaxRows = 64, kTile = 16;
constexpr int kThreads = 256, kWarps = kThreads / 32, kSplit = 8, kOwn = kDim / kSplit;
constexpr int kStride = kLora * 2 + 16;  // padded SMEM row (bytes): conflict-free fragment loads
constexpr int kKeyDim = 128, kPageBits = 6, kPageTokens = 1 << kPageBits;
constexpr int kScaleOffset = kKeyDim << kPageBits;  // planar page: 64 x 128 FP8 bytes, then 64 FP32 scales

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cluster_arrive_release() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_wait_acquire() {
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void st_peer_f32(const void* p, uint32_t rank, float v) {
  uint32_t a;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(a) : "r"(smem_addr(p)), "r"(rank));
  asm volatile("st.relaxed.cluster.shared::cluster.f32 [%0], %1;\n" ::"r"(a), "f"(v) : "memory");
}
__device__ __forceinline__ float ld_peer_f32(const void* p, uint32_t rank) {
  uint32_t a;
  float v;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(a) : "r"(smem_addr(p)), "r"(rank));
  asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  uint16_t pair;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(pair) : "f"(0.f), "f"(x));
  return static_cast<uint8_t>(pair & 0xff);
}
__device__ __forceinline__ float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int d = 16; d; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
  return v;
}

struct Params {
  const __nv_bfloat16* projected;  // [rows, pitch]: q_a [0, 1536), key [key_col, +128), gate [gate_col, +32)
  const __nv_bfloat16* w_qa;       // [1536] q_a RMSNorm weight
  const __nv_bfloat16* wq_b;       // [4096, 1536]
  uint8_t* q8;                     // [rows, 32, 128] FP8 E4M3
  float* w;                        // [rows, 32]
  const float* key_w;              // [128] index-K LayerNorm weight (FP32)
  const float* key_b;              // [128] index-K LayerNorm bias (FP32)
  uint8_t* cache;                  // index-K pages [pages, page_stride] (64 x 128 FP8, then 64 FP32 scales)
  const int64_t* slots;            // [rows] this rank's cache slot per row, -1: not stored here
  int64_t pitch, key_col, gate_col, page_stride;
  int rows;
  float eps, key_eps;
};

struct Smem {
  alignas(16) uint8_t wq[kOwn][kStride];
  alignas(16) uint8_t x[kTile][kStride];  // the tile's normalized q_a; then the per-warp K-slice partials
  alignas(16) __nv_bfloat16 wqa[kLora];
  float val[kOwn][kMaxRows];
  float ex_amax[kSplit][kMaxRows];
  float scale[kMaxRows];
};
static_assert(sizeof(float) * kWarps * kOwn * kTile <= sizeof(uint8_t) * kTile * kStride, "partials fit in x");

// One warp: LayerNorm + FP8 quantization of row ``row``'s index key and its store at ``slot`` (stock
// fused_store_index_k_cache's layout and scale rule). Lane l owns columns [4 l, 4 l + 4).
__device__ __forceinline__ void store_index_key(const Params& p, int row, int lane, const float (&kw)[4],
                                                const float (&kb)[4]) {
  const int64_t slot = p.slots[row];
  if (slot < 0) return;  // another DCP rank owns this token (or a padding row)
  const uint2 raw =
      *reinterpret_cast<const uint2*>(p.projected + static_cast<int64_t>(row) * p.pitch + p.key_col + lane * 4);
  const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&raw);
  float v[4];
  float total = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = __bfloat162float(e[i]);
    total += v[i];
  }
  const float mean = warp_sum(total) * (1.0f / kKeyDim);
  float variance = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] -= mean;
    variance += v[i] * v[i];
  }
  variance = warp_sum(variance) * (1.0f / kKeyDim);
  const float inv_std = rsqrtf(variance + p.key_eps);
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = bf16_round(v[i] * inv_std * kw[i] + kb[i]);  // stock LayerNorm returns BF16
    amax = fmaxf(amax, fabsf(v[i]));
  }
  amax = warp_max(amax);
  const float scale = fmaxf(1e-4f, amax) / 448.f;
  const float inv_scale = 1.0f / scale;
  uint32_t packed = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    packed |= static_cast<uint32_t>(to_e4m3(fmaxf(fminf(v[i] * inv_scale, 448.f), -448.f))) << (8 * i);
  uint8_t* page = p.cache + (slot >> kPageBits) * p.page_stride;
  const int offset = static_cast<int>(slot & (kPageTokens - 1));
  *reinterpret_cast<uint32_t*>(page + offset * kKeyDim + lane * 4) = packed;
  if (lane == 0) *reinterpret_cast<float*>(page + kScaleOffset + offset * 4) = scale;
}

__global__ void __launch_bounds__(kThreads, 2) index_front_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  Smem& s = *reinterpret_cast<Smem*>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, qd = lane & 3;
  const int head = blockIdx.x / kSplit;
  const uint32_t rank = cluster_rank();
  const int row0 = head * kDim + static_cast<int>(rank) * kOwn;  // first wq_b row of this CTA
  const bool keys = static_cast<int>(blockIdx.x) < p.rows && warp == kWarps - 1;

  // Every peer has started (its shared memory exists) before anyone stores into it.
  cluster_arrive_relaxed();
  // Weights only before the wait.
  for (int i = tid; i < kOwn * (kLora / 8); i += kThreads) {
    const int r = i / (kLora / 8), c = i % (kLora / 8);
    cp_async16(&s.wq[r][c * 16], p.wq_b + static_cast<int64_t>(row0 + r) * kLora + c * 8);
  }
  for (int i = tid; i < kLora / 8; i += kThreads) cp_async16(&s.wqa[i * 8], p.w_qa + i * 8);
  cp_async_commit();
  float kw[4] = {0.f, 0.f, 0.f, 0.f}, kb[4] = {0.f, 0.f, 0.f, 0.f};
  if (keys) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      kw[i] = p.key_w[lane * 4 + i];
      kb[i] = p.key_b[lane * 4 + i];
    }
  }
  pdl_wait();
  pdl_trigger();

  if (keys) store_index_key(p, blockIdx.x, lane, kw, kb);

  constexpr int kQaChunks = kLora / 8 / 32;  // 16-B chunks per lane and row
  const int tiles = (p.rows + kTile - 1) / kTile;
  for (int t = 0; t < tiles; ++t) {
    const int base = t * kTile;
    // Warp w normalizes the tile's rows w and w + 8 (rows past p.rows are zero).
    uint4 xa[2][kQaChunks];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = base + warp + h * 8;
      const uint4* src = reinterpret_cast<const uint4*>(p.projected + static_cast<int64_t>(r) * p.pitch);
#pragma unroll
      for (int i = 0; i < kQaChunks; ++i) xa[h][i] = r < p.rows ? src[i * 32 + lane] : make_uint4(0, 0, 0, 0);
    }
    if (t == 0) {
      cp_async_wait_all();
      __syncthreads();  // w_qa and wq_b staged
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int local = warp + h * 8, r = base + local;
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < kQaChunks; ++i) {
        const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&xa[h][i]);
#pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(__bfloat162float(e[j]), __bfloat162float(e[j]), ss);
      }
      ss = warp_sum(ss);
      const float rr = rsqrtf(ss / static_cast<float>(kLora) + p.eps);
#pragma unroll
      for (int i = 0; i < kQaChunks; ++i) {
        const int k0 = (i * 32 + lane) * 8;
        const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&xa[h][i]);
        __align__(16) __nv_bfloat16 o[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
          o[j] = r < p.rows ? __float2bfloat16_rn(__bfloat162float(e[j]) * rr * __bfloat162float(s.wqa[k0 + j]))
                            : __float2bfloat16_rn(0.f);
        *reinterpret_cast<uint4*>(&s.x[local][k0 * 2]) = *reinterpret_cast<const uint4*>(o);
      }
    }
    __syncthreads();
    // Warp w reduces K columns [192 w, 192 w + 192) of the 16 (wq_b rows) x 16 (tile rows) product.
    float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ks = 0; ks < kLora / kWarps / 16; ++ks) {
      const int k0 = warp * (kLora / kWarps) + ks * 16;
      auto wq = [&](int r, int k) { return *reinterpret_cast<const uint32_t*>(&s.wq[r][k * 2]); };
      auto xs = [&](int r, int k) { return *reinterpret_cast<const uint32_t*>(&s.x[r][k * 2]); };
      const uint32_t a0 = wq(g, k0 + 2 * qd), a1 = wq(g + 8, k0 + 2 * qd);
      const uint32_t a2 = wq(g, k0 + 8 + 2 * qd), a3 = wq(g + 8, k0 + 8 + 2 * qd);
      mma_bf16(d0, a0, a1, a2, a3, xs(g, k0 + 2 * qd), xs(g, k0 + 8 + 2 * qd));
      mma_bf16(d1, a0, a1, a2, a3, xs(g + 8, k0 + 2 * qd), xs(g + 8, k0 + 8 + 2 * qd));
    }
    __syncthreads();  // every warp has read the tile: its buffer now holds the partials
    float* part = reinterpret_cast<float*>(&s.x[0][0]);  // [warp][wq row][tile row]
    auto at = [&](int w8, int r, int b) -> float& { return part[(w8 * kOwn + r) * kTile + b]; };
    at(warp, g, 2 * qd) = d0[0];
    at(warp, g, 2 * qd + 1) = d0[1];
    at(warp, g + 8, 2 * qd) = d0[2];
    at(warp, g + 8, 2 * qd + 1) = d0[3];
    at(warp, g, 8 + 2 * qd) = d1[0];
    at(warp, g, 8 + 2 * qd + 1) = d1[1];
    at(warp, g + 8, 8 + 2 * qd) = d1[2];
    at(warp, g + 8, 8 + 2 * qd + 1) = d1[3];
    __syncthreads();
    {  // fixed-order sum over the 8 K slices, one BF16 rounding
      const int r = tid / kTile, b = tid % kTile;
      float acc = 0.f;
#pragma unroll
      for (int w8 = 0; w8 < kWarps; ++w8) acc += at(w8, r, b);
      s.val[r][base + b] = bf16_round(acc);
    }
    __syncthreads();  // the next tile rewrites the buffer
  }

  cluster_wait_acquire();  // pairs with the arrive at kernel start: every peer is running
  for (int b = tid; b < p.rows; b += kThreads) {  // this CTA's 16-row amax, to every CTA of the head's cluster
    float amax = 0.f;
#pragma unroll
    for (int r = 0; r < kOwn; ++r) amax = fmaxf(amax, fabsf(s.val[r][b]));
#pragma unroll
    for (int c = 0; c < kSplit; ++c) st_peer_f32(&s.ex_amax[rank][b], c, amax);
  }
  cluster_arrive_release();
  cluster_wait_acquire();
  for (int b = tid; b < p.rows; b += kThreads) {
    float amax = 0.f;
#pragma unroll
    for (int c = 0; c < kSplit; ++c) amax = fmaxf(amax, s.ex_amax[c][b]);
    s.scale[b] = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    if (rank == 0) {
      const float gate = __bfloat162float(p.projected[static_cast<int64_t>(b) * p.pitch + p.gate_col + head]);
      const float g2 = bf16_round(gate * 0.17677669529663687f);         // 32^-0.5
      p.w[b * kHeads + head] = g2 * s.scale[b] * 0.08838834764831845f;  // 128^-0.5
    }
  }
  __syncthreads();
  for (int i = tid; i < kOwn * p.rows; i += kThreads) {
    const int r = i % kOwn, b = i / kOwn;
    const float y = fminf(fmaxf(__fdiv_rn(s.val[r][b], s.scale[b]), -448.f), 448.f);
    p.q8[(static_cast<int64_t>(b) * kHeads + head) * kDim + rank * kOwn + r] = to_e4m3(y);
  }
}

// Rows 17-64: the cluster splits K instead of the wq_b rows, so every row is in one pass (no row-tile loop). CTA r
// holds K columns [192 r, 192 r + 192) of the head's 128 wq_b rows and of every q_a row; the RMSNorm's sum of squares
// and the 128 x rows partial products meet through DSMEM, and CTA r then owns wq_b rows [16 r, 16 r + 16) as above.
// Same arithmetic as index_front_kernel: per K slice 12 chained MMAs, slices summed in order 0..7, one BF16 rounding.
constexpr int kKs = kLora / kSplit;     // 192 K columns per CTA
constexpr int kWideStride = kKs * 2 + 16;  // 400 B: conflict-free fragment loads (100 words: rows 4 banks apart)

struct WideSmem {
  // The head's wq_b K slice; after the MMA, the [128 wq_b rows][64 rows] FP32 partials the peers read.
  alignas(16) uint8_t wq[kDim][kWideStride];
  alignas(16) uint8_t x[kMaxRows][kWideStride];
  alignas(16) __nv_bfloat16 wqa[kKs];
  float ex_ss[kSplit][kMaxRows];
  float rr[kMaxRows];
  float val[kOwn][kMaxRows];
  float ex_amax[kSplit][kMaxRows];
  float scale[kMaxRows];
};
static_assert(sizeof(float) * kDim * kMaxRows <= sizeof(uint8_t) * kDim * kWideStride, "partials fit in wq");

__global__ void __launch_bounds__(kThreads, 2) index_front_wide_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  WideSmem& s = *reinterpret_cast<WideSmem*>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, qd = lane & 3;
  const int head = blockIdx.x / kSplit;
  const uint32_t rank = cluster_rank();
  const int k_base = static_cast<int>(rank) * kKs;
  const bool keys = static_cast<int>(blockIdx.x) < p.rows && warp == kWarps - 1;
  constexpr int kChunks = kKs / 8;  // 16-B chunks per row slice

  cluster_arrive_relaxed();
  for (int i = tid; i < kDim * kChunks; i += kThreads) {  // weights only before the wait
    const int r = i / kChunks, c = i % kChunks;
    cp_async16(&s.wq[r][c * 16], p.wq_b + static_cast<int64_t>(head * kDim + r) * kLora + k_base + c * 8);
  }
  for (int i = tid; i < kChunks; i += kThreads) cp_async16(&s.wqa[i * 8], p.w_qa + k_base + i * 8);
  cp_async_commit();
  float kw[4] = {0.f, 0.f, 0.f, 0.f}, kb[4] = {0.f, 0.f, 0.f, 0.f};
  if (keys) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      kw[i] = p.key_w[lane * 4 + i];
      kb[i] = p.key_b[lane * 4 + i];
    }
  }
  pdl_wait();
  pdl_trigger();
  for (int i = tid; i < p.rows * kChunks; i += kThreads) {
    const int r = i / kChunks, c = i % kChunks;
    cp_async16(&s.x[r][c * 16], p.projected + static_cast<int64_t>(r) * p.pitch + k_base + c * 8);
  }
  cp_async_commit();
  if (keys) store_index_key(p, blockIdx.x, lane, kw, kb);
  cp_async_wait_all();
  __syncthreads();
  // Partial sum of squares of each row's K slice: warp w takes rows w, w + 8, ...; lane l columns [6 l, 6 l + 6).
  float ss[kMaxRows / kWarps];
#pragma unroll
  for (int j = 0; j < kMaxRows / kWarps; ++j) {
    const int r = warp + j * kWarps;
    float acc = 0.f;
    if (r < p.rows) {
#pragma unroll
      for (int h = 0; h < 3; ++h) {
        const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&s.x[r][lane * 12 + h * 4]);
        const float a = __low2float(v), b = __high2float(v);
        acc = fmaf(a, a, acc);
        acc = fmaf(b, b, acc);
      }
    }
    ss[j] = warp_sum(acc);
  }
  cluster_wait_acquire();  // pairs with the arrive at kernel start: every peer is running
  if (lane < kSplit) {
#pragma unroll
    for (int j = 0; j < kMaxRows / kWarps; ++j) {
      const int r = warp + j * kWarps;
      if (r < p.rows) st_peer_f32(&s.ex_ss[rank][r], lane, ss[j]);
    }
  }
  cluster_arrive_release();
  cluster_wait_acquire();
  for (int r = tid; r < p.rows; r += kThreads) {
    float total = 0.f;
#pragma unroll
    for (int c = 0; c < kSplit; ++c) total += s.ex_ss[c][r];
    s.rr[r] = rsqrtf(total / static_cast<float>(kLora) + p.eps);
  }
  __syncthreads();
  for (int i = tid; i < p.rows * (kKs / 2); i += kThreads) {  // normalize the slice in place
    const int r = i / (kKs / 2), k = (i % (kKs / 2)) * 2;
    __nv_bfloat162* e = reinterpret_cast<__nv_bfloat162*>(&s.x[r][k * 2]);
    const float rr = s.rr[r];
    const float a = __low2float(*e) * rr * __bfloat162float(s.wqa[k]);
    const float b = __high2float(*e) * rr * __bfloat162float(s.wqa[k + 1]);
    *e = __halves2bfloat162(__float2bfloat16_rn(a), __float2bfloat16_rn(b));
  }
  __syncthreads();
  // Warp w: wq_b rows [16 w, 16 w + 16) x every 8-row N tile, over this CTA's K slice.
  const int tiles = (p.rows + 7) / 8;
  float acc[kMaxRows / 8][4];
#pragma unroll
  for (int n = 0; n < kMaxRows / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
  auto wq = [&](int r, int k) { return *reinterpret_cast<const uint32_t*>(&s.wq[r][k * 2]); };
  auto xs = [&](int r, int k) { return *reinterpret_cast<const uint32_t*>(&s.x[r][k * 2]); };
  const int m0 = warp * 16;
#pragma unroll
  for (int ks = 0; ks < kKs / 16; ++ks) {
    const int k0 = ks * 16;
    const uint32_t a0 = wq(m0 + g, k0 + 2 * qd), a1 = wq(m0 + g + 8, k0 + 2 * qd);
    const uint32_t a2 = wq(m0 + g, k0 + 8 + 2 * qd), a3 = wq(m0 + g + 8, k0 + 8 + 2 * qd);
#pragma unroll
    for (int n = 0; n < kMaxRows / 8; ++n)
      if (n < tiles) mma_bf16(acc[n], a0, a1, a2, a3, xs(8 * n + g, k0 + 2 * qd), xs(8 * n + g, k0 + 8 + 2 * qd));
  }
  __syncthreads();  // every warp has read the weights: their buffer now holds the partials
  float* part = reinterpret_cast<float*>(&s.wq[0][0]);  // [wq_b row][row]
#pragma unroll
  for (int n = 0; n < kMaxRows / 8; ++n) {
    if (n < tiles) {
      part[(m0 + g) * kMaxRows + 8 * n + 2 * qd] = acc[n][0];
      part[(m0 + g) * kMaxRows + 8 * n + 2 * qd + 1] = acc[n][1];
      part[(m0 + g + 8) * kMaxRows + 8 * n + 2 * qd] = acc[n][2];
      part[(m0 + g + 8) * kMaxRows + 8 * n + 2 * qd + 1] = acc[n][3];
    }
  }
  cluster_arrive_release();  // this CTA's partials are complete
  cluster_wait_acquire();    // and every peer's
  for (int i = tid; i < kOwn * p.rows; i += kThreads) {  // this CTA's 16 wq_b rows: K slices summed in order 0..7
    const int r = i % kOwn, b = i / kOwn;
    const float* src = &part[(static_cast<int>(rank) * kOwn + r) * kMaxRows + b];
    float total = 0.f;
#pragma unroll
    for (int c = 0; c < kSplit; ++c) total += ld_peer_f32(src, c);
    s.val[r][b] = bf16_round(total);
  }
  __syncthreads();
  for (int b = tid; b < p.rows; b += kThreads) {
    float amax = 0.f;
#pragma unroll
    for (int r = 0; r < kOwn; ++r) amax = fmaxf(amax, fabsf(s.val[r][b]));
#pragma unroll
    for (int c = 0; c < kSplit; ++c) st_peer_f32(&s.ex_amax[rank][b], c, amax);
  }
  cluster_arrive_release();  // also: this CTA has finished reading the peers' partials
  cluster_wait_acquire();
  for (int b = tid; b < p.rows; b += kThreads) {
    float amax = 0.f;
#pragma unroll
    for (int c = 0; c < kSplit; ++c) amax = fmaxf(amax, s.ex_amax[c][b]);
    s.scale[b] = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    if (rank == 0) {
      const float gate = __bfloat162float(p.projected[static_cast<int64_t>(b) * p.pitch + p.gate_col + head]);
      const float g2 = bf16_round(gate * 0.17677669529663687f);         // 32^-0.5
      p.w[b * kHeads + head] = g2 * s.scale[b] * 0.08838834764831845f;  // 128^-0.5
    }
  }
  __syncthreads();
  for (int i = tid; i < kOwn * p.rows; i += kThreads) {
    const int r = i % kOwn, b = i / kOwn;
    const float y = fminf(fmaxf(__fdiv_rn(s.val[r][b], s.scale[b]), -448.f), 448.f);
    p.q8[(static_cast<int64_t>(b) * kHeads + head) * kDim + rank * kOwn + r] = to_e4m3(y);
  }
}

// Row-tile kernel up to this many rows, the K-split one above (measured on GB300).
constexpr int kTileMaxRows = 16;

struct Binding {
  static void run(const tvm::ffi::TensorView projected, const tvm::ffi::TensorView w_qa,
                  const tvm::ffi::TensorView wq_b, const tvm::ffi::TensorView q8, const tvm::ffi::TensorView w,
                  const double eps, const int64_t key_col, const int64_t gate_col, const tvm::ffi::TensorView key_w,
                  const tvm::ffi::TensorView key_b, const double key_eps, const tvm::ffi::TensorView cache,
                  const tvm::ffi::TensorView slots) {
    using namespace sglang::host;
    const int64_t rows = projected.size(0);
    RuntimeCheck(rows >= 1 && rows <= kMaxRows, "index front serves 1-64 rows");
    RuntimeCheck(projected.stride(1) == 1 && projected.stride(0) % 8 == 0, "16-byte aligned projected rows");
    RuntimeCheck(key_col % 4 == 0 && key_col + kKeyDim <= projected.size(1), "index key columns");
    RuntimeCheck(gate_col >= 0 && gate_col + kHeads <= projected.size(1), "head gate columns");
    RuntimeCheck(wq_b.size(0) == kHeads * kDim && wq_b.size(1) == kLora && wq_b.stride(0) == kLora, "wq_b");
    RuntimeCheck(w_qa.size(0) == kLora, "w_qa");
    RuntimeCheck(key_w.size(0) == kKeyDim && key_b.size(0) == kKeyDim, "index-K LayerNorm parameters");
    RuntimeCheck(q8.size(0) >= rows && w.size(0) >= rows, "outputs");
    RuntimeCheck(slots.size(0) >= rows, "one slot per row");
    RuntimeCheck(cache.dim() == 2 && cache.size(1) == kPageTokens * (kKeyDim + 4) && cache.stride(1) == 1,
                 "uint8 index-K pages [pages, 64 * 132]");
    const int64_t page_stride = cache.size(0) > 1 ? cache.stride(0) : cache.size(1);
    RuntimeCheck(page_stride % 4 == 0, "index-K page stride");
    Params p{static_cast<const __nv_bfloat16*>(projected.data_ptr()),
             static_cast<const __nv_bfloat16*>(w_qa.data_ptr()),
             static_cast<const __nv_bfloat16*>(wq_b.data_ptr()),
             static_cast<uint8_t*>(q8.data_ptr()),
             static_cast<float*>(w.data_ptr()),
             static_cast<const float*>(key_w.data_ptr()),
             static_cast<const float*>(key_b.data_ptr()),
             static_cast<uint8_t*>(cache.data_ptr()),
             static_cast<const int64_t*>(slots.data_ptr()),
             projected.stride(0),
             key_col,
             gate_col,
             page_stride,
             static_cast<int>(rows),
             static_cast<float>(eps),
             static_cast<float>(key_eps)};
    const bool wide = rows > kTileMaxRows;
    auto kernel = wide ? &index_front_wide_kernel : &index_front_kernel;
    const size_t bytes = wide ? sizeof(WideSmem) : sizeof(Smem);
    CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
    LaunchKernel(kHeads * kSplit, kThreads, projected.device(), bytes)
        .config({.use_pdl = true, .cluster_dim = dim3(kSplit, 1, 1)})(kernel, p);
  }
};

}  // namespace k31_index_front
