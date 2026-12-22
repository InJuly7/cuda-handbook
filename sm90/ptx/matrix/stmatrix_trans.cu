/* demo-meta
{
  "id": "sm90.ptx.matrix.stmatrix_trans",
  "title": "stmatrix transpose",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "stmatrix.trans"
  ],
  "variants": [
    "stmatrix.sync.aligned.x1.trans.m8n8.shared.b16",
    "stmatrix.sync.aligned.x2.trans.m8n8.shared.b16",
    "stmatrix.sync.aligned.x4.trans.m8n8.shared.b16"
  ],
  "knowledge_points": [
    "Warp stores packed register fragments into one, two, or four shared-memory matrices; every element is checked."
  ],
  "prerequisites": [
    "sm90.ptx.matrix.stmatrix"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// stmatrix.sync.aligned.xN.trans.m8n8.shared.b16 [addr],{R...}: warp 协同将寄存器片段写入 shared.
// .sync.aligned 要求全部 32 个 lane 共同执行, .x1/.x2/.x4 分别写 1/2/4 个 8x8 b16 矩阵.
// 每个矩阵每 lane 提供一个 packed 32 位 R, "r" 也用于 32 位 shared 行地址; 行起始地址需 16 字节对齐.
// .trans 按列分布寄存器元素, 同一寄存器的低/高半字写入相邻两行.
#define STMATRIX_X1_T(addr, R) asm volatile("stmatrix.sync.aligned.x1.trans.m8n8.shared.b16 [%0], {%1};" ::"r"(addr), "r"(R) : "memory")
#define STMATRIX_X2_T(addr, R0, R1) \
    asm volatile("stmatrix.sync.aligned.x2.trans.m8n8.shared.b16 [%0], {%1,%2};" ::"r"(addr), "r"(R0), "r"(R1) : "memory")
#define STMATRIX_X4_T(addr, R0, R1, R2, R3) \
    asm volatile("stmatrix.sync.aligned.x4.trans.m8n8.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(R0), "r"(R1), "r"(R2), "r"(R3) : "memory")

__global__ void stmatrix_trans_kernel(unsigned short* out) {
    __shared__ __align__(16) unsigned short s[4][8][8];
    unsigned lane = threadIdx.x;
    // 每 8 个 lane 为一个矩阵提供 8 行的起始地址: T0~7 对应 s[0], T8~15 对应 s[1],
    // T16~23 对应 s[2], T24~31 对应 s[3]. x1/x2 只使用前 8/16 个行地址.
    unsigned st_smem_A_batch = lane / 8;
    unsigned st_smem_A_r = lane % 8;
    unsigned st_smem_A_c = 0;
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(&s[st_smem_A_batch][st_smem_A_r][st_smem_A_c]));
    unsigned v[4];
    for (unsigned i = 0; i < 4; ++i) {
        unsigned low = i * 1000 + lane * 2;
        v[i] = low | ((low + 1) << 16);
    }
    // 输入寄存器 v[m] 到 shared s[m] 的布局, Tn 为 lane n, v[m].l/.h 分别为低/高 16 位.
    // m=0/1/2/3 分别使用 v[0]/v[1]/v[2]/v[3], 每个矩阵采用相同的 lane 分布.
    // row pair |     col0    col1    col2    col3    col4    col5    col6    col7
    //     0,1  | T00  T04  T08  T12  T16  T20  T24  T28
    //     2,3  | T01  T05  T09  T13  T17  T21  T25  T29
    //     4,5  | T02  T06  T10  T14  T18  T22  T26  T30
    //     6,7  | T03  T07  T11  T15  T19  T23  T27  T31
    // 每个 Tn 的 v[m].l 写 row pair 的第一行, v[m].h 写第二行; 例如 T1 写 s[m][2][0] 和 s[m][3][0].
    // x1/x2/x4 依次验证 1/2/4 个矩阵; 每次 __syncwarp() 后读取 shared, 再同步后覆盖.
    STMATRIX_X1_T(address, v[0]);
    __syncwarp();
    for (int i = lane; i < 64; i += 32) {
        int ld_smem_A_batch = 0;
        int ld_smem_A_r = i / 8;
        int ld_smem_A_c = i % 8;
        int st_gmem_O_batch = ld_smem_A_batch;
        int st_gmem_O_r = ld_smem_A_r;
        int st_gmem_O_c = ld_smem_A_c;
        out[st_gmem_O_batch * 64 + st_gmem_O_r * 8 + st_gmem_O_c] = s[ld_smem_A_batch][ld_smem_A_r][ld_smem_A_c];
    }
    __syncwarp();
    STMATRIX_X2_T(address, v[0], v[1]);
    __syncwarp();
    for (int i = lane; i < 128; i += 32) {
        int ld_smem_A_batch = i / 64;
        int ld_smem_A_r = (i / 8) % 8;
        int ld_smem_A_c = i % 8;
        int st_gmem_O_batch = 1 + ld_smem_A_batch;
        int st_gmem_O_r = ld_smem_A_r;
        int st_gmem_O_c = ld_smem_A_c;
        out[st_gmem_O_batch * 64 + st_gmem_O_r * 8 + st_gmem_O_c] = s[ld_smem_A_batch][ld_smem_A_r][ld_smem_A_c];
    }
    __syncwarp();
    STMATRIX_X4_T(address, v[0], v[1], v[2], v[3]);
    __syncwarp();
    for (int i = lane; i < 256; i += 32) {
        int ld_smem_A_batch = i / 64;
        int ld_smem_A_r = (i / 8) % 8;
        int ld_smem_A_c = i % 8;
        int st_gmem_O_batch = 3 + ld_smem_A_batch;
        int st_gmem_O_r = ld_smem_A_r;
        int st_gmem_O_c = ld_smem_A_c;
        out[st_gmem_O_batch * 64 + st_gmem_O_r * 8 + st_gmem_O_c] = s[ld_smem_A_batch][ld_smem_A_r][ld_smem_A_c];
    }
}
int main() {
    unsigned short host[448]{}, *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    stmatrix_trans_kernel<<<1, 32>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    auto expected = [](int i) {
        int m = i / 64, r = (i / 8) % 8, c = i % 8;
        return m * 1000 + c * 8 + r;
    };
    verify::generated(host, 64, expected);
    verify::generated(host + 64, 128, expected);
    verify::generated(host + 192, 256, expected);
    CUDA_CHECK(cudaFree(device));
}
