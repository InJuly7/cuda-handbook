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

// 普通线程写 shared 使用 generic proxy, WGMMA 读 shared 使用 async proxy.
// fence.proxy.async.shared::cta 将本线程写入的 shared 数据发布给 async proxy; 接下来 CTA 同步等待所有写入者.
// wgmma.fence.sync.aligned 排序执行 WGMMA 之前的寄存器访问; 空 asm 的 "+f" 读写约束用于限制编译器重排.
// 两种 fence 分别处理 shared 数据的访问顺序与寄存器的访问顺序, 并不等待之后的异步 MMA 完成.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define WGMMA_FENCE_ACCUMULATORS(C0, C1, C2, C3) asm volatile("" : "+f"(C0), "+f"(C1), "+f"(C2), "+f"(C3))
#define WGMMA_FENCE() asm volatile("wgmma.fence.sync.aligned;" ::: "memory")
// wgmma.mma_async.sync.aligned.m64n8k16: 一个 warpgroup (连续 4 个 warp, 128 线程) 协同执行异步矩阵乘加.
// M=64,N=8,K=16, A[64][16]*B[16][8]+C[64][8] 得到 D[64][8], 输入为 FP16, 累加为 FP32.
// 128 个线程各持 4 个 FP32 累加器 (512 个输出元素), "+f" 表示同一寄存器既读 C 又写 D.
// scale-d 是谓词 p, true 表示 D=A*B+C, false 表示 D=A*B; 本例 p=true.
// scale-a,scale-b 是立即数 1,1, 表示 A/B 保持原符号 (允许的 -1 表示取反), 不涉及 FP8 反量化尺度.
// SS (shared/shared): A/B 都从 shared 读取, 各用一个 "l" 64 位描述符指定其地址和物理布局.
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

// 64 位 matrix descriptor, 地址和两个 byte offset 都以 16 B 为编码单位:
// bits[13:0] = shared base>>4, bits[29:16] = leading byte offset>>4, bits[45:32] = stride byte offset>>4.
// 无 swizzle 的 K-major 布局: 每个 16 B 小块连续存放 K 维元素, 8 个小块组成 128 B 的一组.
// 本例跨 K 的两组距离为 128 B (编码8), 跨非 K 维的 8 行/列组距离为 256 B (编码16).
// bits[63:62]=0 指无 swizzle, 基址和各偏移需要按 16 B 对齐; 同一 warpgroup 使用相同描述符.
__device__ unsigned long long descriptor(const void* p) {
    unsigned long long address = __cvta_generic_to_shared(p);
    return (address >> 4) | (8ull << 16) | (16ull << 32);
}
__global__ void wgmma_ss_kernel(const __half* input_A, const __half* input_B, float c, int* out) {
    __shared__ __align__(128) __half sa[64 * 16], sb[8 * 16];
    // A 的 K-major shared 物理布局 (每小块 8 个元素=16 B, 先连续保存 K 元素, 再排列 8 行):
    // sa[0..7] = A[0][0..7], sa[8..15] = A[1][0..7], ...
    // sa[64..71] = A[0][8..15], 接着排列后面 7 行的第二个 K 小块.
    // 每个 8 行 x 16 列的物理 tile 共 256 B, 随后是第 8..15 行对应的下一 tile.
    for (int i = threadIdx.x; i < 64 * 16; i += 128) {
        int st_smem_A_r = (i / 128) * 8 + (i / 8) % 8;
        int st_smem_A_c = ((i / 64) % 2) * 8 + i % 8;
        int st_smem_A_offset = (st_smem_A_r / 8) * 128 + (st_smem_A_c / 8) * 64 + (st_smem_A_r % 8) * 8 + st_smem_A_c % 8;
        int ld_gmem_A_r = st_smem_A_r, ld_gmem_A_c = st_smem_A_c;
        sa[st_smem_A_offset] = input_A[ld_gmem_A_r * 16 + ld_gmem_A_c];
    }
    // B 是逻辑 16x8 矩阵, K 维为行. K-major 中同一列的 8 个 K 元素连续存储.
    // sb[0..7] = B[0..7][0], sb[8..15] = B[0..7][1], 依次保存 8 列.
    // sb[64..71] = B[8..15][0], 接着保存另外 7 列的第二个 K 小块.
    for (int i = threadIdx.x; i < 8 * 16; i += 128) {
        int st_smem_B_r = (i / 64) * 8 + i % 8;
        int st_smem_B_c = (i / 8) % 8;
        int st_smem_B_offset = (st_smem_B_r / 8) * 64 + st_smem_B_c * 8 + st_smem_B_r % 8;
        int ld_gmem_B_r = st_smem_B_r, ld_gmem_B_c = st_smem_B_c;
        sb[st_smem_B_offset] = input_B[ld_gmem_B_r * 8 + ld_gmem_B_c];
    }
    // 每个线程发布自己的 shared 写入, CTA 同步等齐全部线程, 之后 WGMMA 才能读取完整的输入矩阵.
    FENCE_PROXY_ASYNC_SHARED();
    __syncthreads();
    float c0 = c, c1 = c, c2 = c, c3 = c;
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
    // 坐标公式: 对 warp 内 lane n, r=16*w+n/4, c=2*(n%4).
    // c0=D[r][c], c1=D[r][c+1], c2=D[r+8][c], c3=D[r+8][c+1].
    // 输入 C 四个寄存器初值均为 1; wait 成功后同一组寄存器才持有输出 D.
    // A/B 输入由 shared descriptor 寻址, 每个 16 字节块的连续元素沿 K 维排列.
    // A 一个 8 行 x 16 列 tile 的两个 K 块相距 128 字节, B 同样按 8 列组织.
    // 本例每个输出寄存器 = 1 + 16*1*2 = 33.
    WGMMA_M64N8K16_F32_SS(c0, c1, c2, c3, da, db);

    // 提交本次异步 MMA 为一个 group, wait_group(0) 等待该组完成后才能读取 c0..c3.
    WGMMA_COMMIT_GROUP();
    WGMMA_WAIT_GROUP(0);
    WGMMA_FENCE_ACCUMULATORS(c0, c1, c2, c3);
    out[threadIdx.x] = c0 == 33 && c1 == 33 && c2 == 33 && c3 == 33;
}
int main() {
    int *device = nullptr, host[128]{};
    __half host_A[1024];
    for (int i = 0; i < 1024; ++i) host_A[i] = __float2half(1.f);
    __half* device_A = nullptr;
    CUDA_CHECK(cudaMalloc(&device_A, sizeof(host_A)));
    CUDA_CHECK(cudaMemcpy(device_A, host_A, sizeof(host_A), cudaMemcpyHostToDevice));
    __half host_B[128];
    for (int i = 0; i < 128; ++i) host_B[i] = __float2half(2.f);
    __half* device_B = nullptr;
    CUDA_CHECK(cudaMalloc(&device_B, sizeof(host_B)));
    CUDA_CHECK(cudaMemcpy(device_B, host_B, sizeof(host_B), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    wgmma_ss_kernel<<<1, 128>>>(device_A, device_B, 1.f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_A));
    CUDA_CHECK(cudaFree(device_B));
}
