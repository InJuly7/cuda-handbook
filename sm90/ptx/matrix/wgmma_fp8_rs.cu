/* demo-meta
{
  "id": "sm90.ptx.matrix.wgmma_fp8_rs",
  "title": "Register/shared WGMMA e4m3.e4m3",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_90a",
  "learned": false,
  "primitives": [
    "wgmma.mma_async.rs.f32.e4m3.e4m3"
  ],
  "variants": [
    "m64n8k32",
    "m64n16k32",
    "m64n24k32",
    "m64n32k32",
    "m64n128k32"
  ],
  "knowledge_points": [
    "Four packed A registers and a shared B descriptor produce four FP32 accumulator results per warpgroup lane."
  ],
  "prerequisites": [
    "sm90.ptx.matrix.wgmma_rs",
    "sm90.ptx.matrix.wgmma_fp8_ss"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda_fp8.h>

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
#define WGMMA_FENCE() asm volatile("wgmma.fence.sync.aligned;" ::: "memory")
// commit_group 提交未分组的异步 WGMMA; wait_group 0 等所有已提交组完成后才可读取 FP32 结果.
#define WGMMA_COMMIT() asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory")
#define WGMMA_WAIT() asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory")
#define WGMMA_FENCE_ACC(c0, c1, c2, c3) asm volatile("" : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3))
// 64 位 matrix descriptor: bits[13:0] 为 shared 基址>>4, [29:16] 为 leading byte offset>>4,
// [45:32] 为 stride byte offset>>4, 这里分别为 128 和 256 字节; 高位 swizzle=0 (无 swizzle).
__device__ unsigned long long descriptor(const void* p) { return (__cvta_generic_to_shared(p) >> 4) | (8ull << 16) | (16ull << 32); }
// wgmma.mma_async.sync.aligned.m64n8k32: 四个连续 warp (128 线程) 共同计算 D=A*B+C.
// A 为 64x32, B 为 32x8, 输入类型为 E4M3 FP8, C/D 为 64x8 FP32.
// 每线程 4 个 "+f" 累加器, p=true 表示保留 C, 后两个立即数 1,1 表示不缩放/取反 A,B.
// A 使用 4 个 packed 32 位 "r" 寄存器, B 使用 64 位 "l" shared descriptor.
// FP8 形式固定 K-major, 没有 transpose 立即数.
#define WGMMA_MMA(c0, c1, c2, c3, ra, db)                                                                                                     \
    asm volatile("{.reg .pred p;setp.ne.u32 p,1,0;wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3},{%4,%4,%4,%4},%5,p,1,1;}" \
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)                                                                                     \
                 : "r"(ra), "l"(db)                                                                                                           \
                 : "memory")
__global__ void wgmma_fp8_rs_kernel(int* out) {
    __shared__ __align__(128) __nv_fp8_e4m3 B[8 * 32];
    int t = threadIdx.x;
    // B 为 32x8, K-major 布局每列连续存储 16 个 K 元素, 8 列交错排列.
    for (int i = t; i < 8 * 32; i += 128) {
        int st_smem_B_r = (i / 128) * 16 + i % 16;
        int st_smem_B_c = (i / 16) % 8;
        int st_smem_B_offset = (st_smem_B_r / 16) * 128 + st_smem_B_c * 16 + st_smem_B_r % 16;
        B[st_smem_B_offset] = __nv_fp8_e4m3(2.f);
    }
    FENCE_PROXY_ASYNC_SHARED();
    __syncthreads();
    float c0 = 1, c1 = 1, c2 = 1, c3 = 1;
    unsigned a = 0x38383838u;
    auto db = descriptor(B);
    WGMMA_FENCE_ACC(c0, c1, c2, c3);
    WGMMA_FENCE();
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
    // A (64x32) 片段: 每格同一 lane 的一个 packed 32 位寄存器, 每个 R 的 .b0~.b3 依次为低到高的四个字节.
    // r / r+8 | 0~03 4~07 8~11 12~15 16~19 20~23 24~27 28~31
    //   0/ 8  | T00  T01  T02  T03  T00  T01  T02  T03
    //   1/ 9  | T04  T05  T06  T07  T04  T05  T06  T07
    //   2/10  | T08  T09  T10  T11  T08  T09  T10  T11
    //   3/11  | T12  T13  T14  T15  T12  T13  T14  T15
    //   4/12  | T16  T17  T18  T19  T16  T17  T18  T19
    //   5/13  | T20  T21  T22  T23  T20  T21  T22  T23
    //   6/14  | T24  T25  T26  T27  T24  T25  T26  T27
    //   7/15  | T28  T29  T30  T31  T28  T29  T30  T31
    // 前 4 格在行 r 使用 R0, 后 4 格使用 R2; 对应行 r+8 使用 R1/R3.
    // 每格的 packed 分量从低位到高位依次对应列号递增, 四个 R 均传入相同的 a=packed(1).
    // B 由 shared descriptor 寻址, K-major 的一个连续 16 字节块覆盖同一列的连续 K 元素.
    // 本例每个输出寄存器 = 1 + 32*1*2 = 65.
    WGMMA_MMA(c0, c1, c2, c3, a, db);
    WGMMA_COMMIT();
    WGMMA_WAIT();
    WGMMA_FENCE_ACC(c0, c1, c2, c3);
    out[t] = c0 == 65 && c1 == 65 && c2 == 65 && c3 == 65;
}
int main() {
    int host[128]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    wgmma_fp8_rs_kernel<<<1, 128>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);

    CUDA_CHECK(cudaFree(device));
}
