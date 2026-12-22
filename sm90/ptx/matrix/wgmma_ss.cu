/* demo-meta
{
  "id": "sm90.ptx.matrix.wgmma_ss",
  "title": "WGMMA shared/shared",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_90a",
  "learned": false,
  "primitives": [
    "wgmma.mma_async.ss",
    "wgmma.fence",
    "wgmma.commit_group",
    "wgmma.wait_group"
  ],
  "variants": [
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16",
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16",
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16",
    "wgmma.fence.sync.aligned",
    "wgmma.commit_group.sync.aligned",
    "wgmma.wait_group.sync.aligned"
  ],
  "knowledge_points": [
    "All 128 warpgroup lanes participate; all accumulator values match 16*1*2+1.",
    "Fence, group commit and wait establish the async register lifetime."
  ],
  "prerequisites": [
    "sm80.ptx.matrix.mma_sync_f32",
    "sm90.ptx.async.bulk_store"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ],
  "warp_reason": "WGMMA requires one 128-thread warpgroup."
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda_fp16.h>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// fence.proxy.async.shared::cta 将 generic proxy 的 shared 写入发布给 WGMMA 使用的 async proxy.
// wgmma.fence.sync.aligned 排序先前的寄存器访问与后续 WGMMA; 空 asm 的 "+f" 防止编译器重排累加器访问.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define WGMMA_FENCE_ACCUMULATORS(C0, C1, C2, C3) asm volatile("" : "+f"(C0), "+f"(C1), "+f"(C2), "+f"(C3))
#define WGMMA_FENCE() asm volatile("wgmma.fence.sync.aligned;" ::: "memory")
// wgmma.mma_async.sync.aligned.m64n8k16: 四个连续 warp (128 线程) 共同计算 D=A*B+C.
// A 为 64x16, B 为 16x8, 输入类型为 FP16, C/D 为 64x8 FP32.
// 每线程 4 个 "+f" 累加器, p=true 表示保留 C, 后两个立即数 1,1 表示不缩放/取反 A,B.
// A/B 均使用 64 位 "l" shared descriptor.
// 末尾 imm-trans-a/b=0,0 指定 A/B 均为 K-major.
#define WGMMA_M64N8K16_F32_SS(C0, C1, C2, C3, desc_a, desc_b) \
    asm volatile(                                             \
        "{ .reg .pred p; setp.ne.u32 p, 1, 0;"                \
        " wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16"  \
        " {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0; }"            \
        : "+f"(C0), "+f"(C1), "+f"(C2), "+f"(C3)              \
        : "l"(desc_a), "l"(desc_b)                            \
        : "memory")
// commit_group 提交未分组的异步 WGMMA; wait_group 0 等所有已提交组完成后才可读取 FP32 结果.
#define WGMMA_COMMIT_GROUP() asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory")
#define WGMMA_WAIT_GROUP(n) asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(n) : "memory")

// 64 位 matrix descriptor: bits[13:0] 为 shared 基址>>4, [29:16] 为 leading byte offset>>4,
// [45:32] 为 stride byte offset>>4, 这里分别为 128 和 256 字节; 高位 swizzle=0 (无 swizzle).
__device__ unsigned long long descriptor(const void* p) {
    unsigned long long address = __cvta_generic_to_shared(p);
    return (address >> 4) | (8ull << 16) | (16ull << 32);
}
__global__ void wgmma_ss_kernel(int* out) {
    __shared__ __align__(128) __half sa[64 * 16], sb[8 * 16];
    // K-major 无 swizzle 布局, 以 8 个元素 (16 字节) 为单位交错存储 A 的 8 行.
    for (int i = threadIdx.x; i < 64 * 16; i += 128) {
        int st_smem_A_r = (i / 128) * 8 + (i / 8) % 8;
        int st_smem_A_c = ((i / 64) % 2) * 8 + i % 8;
        int st_smem_A_offset = (st_smem_A_r / 8) * 128 + (st_smem_A_c / 8) * 64 + (st_smem_A_r % 8) * 8 + st_smem_A_c % 8;
        sa[st_smem_A_offset] = __float2half(1);
    }
    // B 为 16x8, K-major 布局每列连续存储 8 个 K 元素, 8 列交错排列.
    for (int i = threadIdx.x; i < 8 * 16; i += 128) {
        int st_smem_B_r = (i / 64) * 8 + i % 8;
        int st_smem_B_c = (i / 8) % 8;
        int st_smem_B_offset = (st_smem_B_r / 8) * 64 + st_smem_B_c * 8 + st_smem_B_r % 8;
        sb[st_smem_B_offset] = __float2half(2);
    }
    FENCE_PROXY_ASYNC_SHARED();
    __syncthreads();
    float c0 = 1, c1 = 1, c2 = 1, c3 = 1;
    unsigned long long db = descriptor(sb);
    WGMMA_FENCE_ACCUMULATORS(c0, c1, c2, c3);
    WGMMA_FENCE();

    unsigned long long da = descriptor(sa);
    // warpgroup 的片段按 16 行一 warp 分布, w=warp_id (0~3), Tn 为 warp 内 lane n.
    // 实际线程号为 32*w+n; 坐标表的行号均加 16*w, 因此覆盖整个 64 行矩阵.
    // C/D (64x8) 片段, 每格列对的两个独立 FP32 寄存器: 前半 8 行 c0,c1; 后半 8 行 c2,c3.
    // r / r+8 | col0,1     col2,3     col4,5     col6,7
    //   0/ 8  | T00       T01       T02       T03
    //   1/ 9  | T04       T05       T06       T07
    //   2/10  | T08       T09       T10       T11
    //   3/11  | T12       T13       T14       T15
    //   4/12  | T16       T17       T18       T19
    //   5/13  | T20       T21       T22       T23
    //   6/14  | T24       T25       T26       T27
    //   7/15  | T28       T29       T30       T31
    // 例如 w=1,T0 对应全局线程 32, C/D[16][0:1] 为 c0,c1, C/D[24][0:1] 为 c2,c3.
    // 输入 C 的每个寄存器初始为 1; 同一寄存器在 wait 后持有输出 D.
    // A/B 输入由 shared descriptor 寻址, 每个 16 字节块的连续元素沿 K 维排列.
    // A 一个 8 行 x 16 列 tile 的两个 K 块相距 128 字节, B 同样按 8 列组织.
    // 本例每个输出寄存器 = 1 + 16*1*2 = 33.
    WGMMA_M64N8K16_F32_SS(c0, c1, c2, c3, da, db);

    WGMMA_COMMIT_GROUP();
    WGMMA_WAIT_GROUP(0);
    WGMMA_FENCE_ACCUMULATORS(c0, c1, c2, c3);
    out[threadIdx.x] = c0 == 33 && c1 == 33 && c2 == 33 && c3 == 33;
}
int main() {
    int *device = nullptr, host[128]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    wgmma_ss_kernel<<<1, 128>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
