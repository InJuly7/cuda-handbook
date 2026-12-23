/* demo-meta
{
  "id": "sm90.ptx.matrix.wgmma_fp8_ss",
  "title": "WGMMA e4m3.e4m3",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_90a",
  "learned": false,
  "primitives": [
    "wgmma.mma_async.f32.e4m3.e4m3"
  ],
  "variants": [
    "m64n8k32",
    "m64n16k32",
    "m64n24k32",
    "m64n32k32",
    "m64n48k32",
    "m64n64k32",
    "m64n96k32",
    "m64n128k32"
  ],
  "knowledge_points": [
    "A full 128-thread warpgroup accumulates two shared-memory matrices and waits before reading its four FP32 registers."
  ],
  "prerequisites": [
    "sm90.ptx.matrix.wgmma_ss"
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

// 普通线程写 shared 使用 generic proxy, WGMMA 读 shared 使用 async proxy.
// fence.proxy.async.shared::cta 将本线程写入的 shared 数据发布给 async proxy; 接下来 CTA 同步等待所有写入者.
// wgmma.fence.sync.aligned 排序执行 WGMMA 之前的寄存器访问; 空 asm 的 "+f" 读写约束用于限制编译器重排.
// 两种 fence 分别处理 shared 数据的访问顺序与寄存器的访问顺序, 并不等待之后的异步 MMA 完成.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
#define WGMMA_FENCE() asm volatile("wgmma.fence.sync.aligned;" ::: "memory")
// commit_group 提交未分组的异步 WGMMA; wait_group 0 等所有已提交组完成后才可读取 FP32 结果.
#define WGMMA_COMMIT() asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory")
#define WGMMA_WAIT() asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory")
#define WGMMA_FENCE_ACC(c0, c1, c2, c3) asm volatile("" : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3))
// 64 位 matrix descriptor, 地址和两个 byte offset 都以 16 B 为编码单位:
// bits[13:0] = shared base>>4, bits[29:16] = leading byte offset>>4, bits[45:32] = stride byte offset>>4.
// 无 swizzle 的 K-major 布局: 每个 16 B 小块连续存放 K 维元素, 8 个小块组成 128 B 的一组.
// 本例跨 K 的两组距离为 128 B (编码8), 跨非 K 维的 8 行/列组距离为 256 B (编码16).
// bits[63:62]=0 指无 swizzle, 基址和各偏移需要按 16 B 对齐; 同一 warpgroup 使用相同描述符.
__device__ unsigned long long descriptor(const void* p) { return (__cvta_generic_to_shared(p) >> 4) | (8ull << 16) | (16ull << 32); }
// wgmma.mma_async.sync.aligned.m64n8k32: 一个 warpgroup (连续 4 个 warp, 128 线程) 协同执行异步矩阵乘加.
// M=64,N=8,K=32, A[64][32]*B[32][8]+C[64][8] 得到 D[64][8], 输入为 E4M3 FP8, 累加为 FP32.
// 128 个线程各持 4 个 FP32 累加器 (512 个输出元素), "+f" 表示同一寄存器既读 C 又写 D.
// scale-d 是谓词 p, true 表示 D=A*B+C, false 表示 D=A*B; 本例 p=true.
// scale-a,scale-b 是立即数 1,1, 表示 A/B 保持原符号 (允许的 -1 表示取反), 不涉及 FP8 反量化尺度.
// SS (shared/shared): A/B 都从 shared 读取, 各用一个 "l" 64 位描述符指定其地址和物理布局.
// FP8 形式固定 K-major, 没有 transpose 立即数.
#define WGMMA_MMA(c0, c1, c2, c3, da, db)                                                                                          \
    asm volatile("{.reg .pred p;setp.ne.u32 p,1,0;wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3},%4,%5,p,1,1;}" \
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)                                                                          \
                 : "l"(da), "l"(db)                                                                                                \
                 : "memory")
__global__ void wgmma_fp8_ss_kernel(const __nv_fp8_e4m3* input_A, const __nv_fp8_e4m3* input_B, float c, int* out) {
    __shared__ __align__(128) __nv_fp8_e4m3 A[64 * 32], B[8 * 32];
    int t = threadIdx.x;
    // A 的 K-major shared 物理布局 (每小块 16 个元素=16 B, 先连续保存 K 元素, 再排列 8 行):
    // A[0..15] = A[0][0..15], A[16..31] = A[1][0..15], ...
    // A[128..143] = A[0][16..31], 接着排列后面 7 行的第二个 K 小块.
    // 每个 8 行 x 32 列的物理 tile 共 256 B, 随后是第 8..15 行对应的下一 tile.
    for (int i = t; i < 64 * 32; i += 128) {
        int st_smem_A_r = (i / 256) * 8 + (i / 16) % 8;
        int st_smem_A_c = ((i / 128) % 2) * 16 + i % 16;
        int st_smem_A_offset = (st_smem_A_r / 8) * 256 + (st_smem_A_c / 16) * 128 + (st_smem_A_r % 8) * 16 + st_smem_A_c % 16;
        int ld_gmem_A_r = st_smem_A_r, ld_gmem_A_c = st_smem_A_c;
        A[st_smem_A_offset] = input_A[ld_gmem_A_r * 32 + ld_gmem_A_c];
    }
    // B 是逻辑 32x8 矩阵, K 维为行. K-major 中同一列的 16 个 K 元素连续存储.
    // B[0..15] = B[0..15][0], B[16..31] = B[0..15][1], 依次保存 8 列.
    // B[128..143] = B[16..31][0], 接着保存另外 7 列的第二个 K 小块.
    for (int i = t; i < 8 * 32; i += 128) {
        int st_smem_B_r = (i / 128) * 16 + i % 16;
        int st_smem_B_c = (i / 16) % 8;
        int st_smem_B_offset = (st_smem_B_r / 16) * 128 + st_smem_B_c * 16 + st_smem_B_r % 16;
        int ld_gmem_B_r = st_smem_B_r, ld_gmem_B_c = st_smem_B_c;
        B[st_smem_B_offset] = input_B[ld_gmem_B_r * 8 + ld_gmem_B_c];
    }
    // 每个线程发布自己的 shared 写入, CTA 同步等齐全部线程, 之后 WGMMA 才能读取完整的输入矩阵.
    FENCE_PROXY_ASYNC_SHARED();
    __syncthreads();
    float c0 = c, c1 = c, c2 = c, c3 = c;
    auto da = descriptor(A), db = descriptor(B);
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
    // 坐标公式: 对 warp 内 lane n, r=16*w+n/4, c=2*(n%4).
    // c0=D[r][c], c1=D[r][c+1], c2=D[r+8][c], c3=D[r+8][c+1].
    // 输入 C 四个寄存器初值均为 1; wait 成功后同一组寄存器才持有输出 D.
    // A/B 输入由 shared descriptor 寻址, 每个 16 字节块的连续元素沿 K 维排列.
    // A 一个 8 行 x 32 列 tile 的两个 K 块相距 128 字节, B 同样按 8 列组织.
    // 本例每个输出寄存器 = 1 + 32*1*2 = 65.
    WGMMA_MMA(c0, c1, c2, c3, da, db);
    // 将本次异步 MMA 提交为一个 group, wait_group 0 等待所有已提交组完成, 再读取 c0..c3.
    WGMMA_COMMIT();
    WGMMA_WAIT();
    WGMMA_FENCE_ACC(c0, c1, c2, c3);
    out[t] = c0 == 65 && c1 == 65 && c2 == 65 && c3 == 65;
}
int main() {
    int host[128]{}, *device = nullptr;
    __nv_fp8_e4m3 host_A[2048];
    for (int i = 0; i < 2048; ++i) host_A[i] = __nv_fp8_e4m3(1.f);
    __nv_fp8_e4m3* device_A = nullptr;
    CUDA_CHECK(cudaMalloc(&device_A, sizeof(host_A)));
    CUDA_CHECK(cudaMemcpy(device_A, host_A, sizeof(host_A), cudaMemcpyHostToDevice));
    __nv_fp8_e4m3 host_B[256];
    for (int i = 0; i < 256; ++i) host_B[i] = __nv_fp8_e4m3(2.f);
    __nv_fp8_e4m3* device_B = nullptr;
    CUDA_CHECK(cudaMalloc(&device_B, sizeof(host_B)));
    CUDA_CHECK(cudaMemcpy(device_B, host_B, sizeof(host_B), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    wgmma_fp8_ss_kernel<<<1, 128>>>(device_A, device_B, 1.f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_A));
    CUDA_CHECK(cudaFree(device_B));
}
