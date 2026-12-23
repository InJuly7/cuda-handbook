/* demo-meta
{
  "id": "sm90.ptx.matrix.stmatrix",
  "title": "stmatrix",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "stmatrix"
  ],
  "variants": [
    "stmatrix.sync.aligned.x1.m8n8.shared.b16",
    "stmatrix.sync.aligned.x2.m8n8.shared.b16",
    "stmatrix.sync.aligned.x4.m8n8.shared.b16"
  ],
  "knowledge_points": [
    "Warp stores packed register fragments into one, two, or four shared-memory matrices; every element is checked."
  ],
  "prerequisites": [
    "sm80.ptx.matrix.ldmatrix"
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

// stmatrix.sync.aligned.xN.m8n8.shared.b16 [addr],{R...}: warp 协同将寄存器片段写入 shared.
// .sync.aligned 要求全部 32 个 lane 共同执行, .x1/.x2/.x4 分别写 1/2/4 个 8x8 b16 矩阵.
// 每个 lane 为每个矩阵提供一个 packed 32 位 R (两个 b16 元素), 32*2=64 个元素覆盖一个 8x8 矩阵.
// addr 使用 "r" 传入 32 位 shared 行起始地址, 每个行地址必须 16 字节对齐; R 同样使用 "r".
// 每个寄存器的低/高半字写入同一行的相邻两列.
#define STMATRIX_X1(addr, R) asm volatile("stmatrix.sync.aligned.x1.m8n8.shared.b16 [%0], {%1};" ::"r"(addr), "r"(R) : "memory")
#define STMATRIX_X2(addr, R0, R1) asm volatile("stmatrix.sync.aligned.x2.m8n8.shared.b16 [%0], {%1,%2};" ::"r"(addr), "r"(R0), "r"(R1) : "memory")
#define STMATRIX_X4(addr, R0, R1, R2, R3) \
    asm volatile("stmatrix.sync.aligned.x4.m8n8.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(R0), "r"(R1), "r"(R2), "r"(R3) : "memory")

__global__ void stmatrix_kernel(const unsigned* in, unsigned short* out) {
    __shared__ __align__(16) unsigned short s[4][8][8];
    unsigned lane = threadIdx.x;
    // 行地址由每组 8 个 lane 提供, 与实际由哪个 lane 写该行的元素是两套独立的映射.
    // lane:     T0..T7    T8..T15   T16..T23  T24..T31
    // 行地址:   s[0][r]   s[1][r]   s[2][r]   s[3][r], r=lane%8
    // x1 使用前 8 个行地址, x2 使用前 16 个, x4 使用全部 32 个; 所有 lane 都提供数据寄存器.
    unsigned st_smem_A_batch = lane / 8;
    unsigned st_smem_A_r = lane % 8;
    unsigned st_smem_A_c = 0;
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(&s[st_smem_A_batch][st_smem_A_r][st_smem_A_c]));
    unsigned v[4];
    // 例如 T1 提供 s[0][1][0] 行地址, 但其 v[0]=0x00030002 的数据写入 s[0][0][2]=2 和 s[0][0][3]=3.
    // v[1] 仍使用同样的数据位置, 只是写入 s[1][0][2]=1002 和 s[1][0][3]=1003.
    for (unsigned i = 0; i < 4; ++i) v[i] = in[i * 32 + lane];
    // 输入寄存器 v[m] 到 shared s[m] 的布局, Tn 为 lane n, v[m].l/.h 分别为低/高 16 位.
    // m=0/1/2/3 分别使用 v[0]/v[1]/v[2]/v[3], 每个矩阵采用相同的 lane 分布.
    // row |      col0,1     col2,3     col4,5     col6,7
    //   0 | T00     T01     T02     T03
    //   1 | T04     T05     T06     T07
    //   2 | T08     T09     T10     T11
    //   3 | T12     T13     T14     T15
    //   4 | T16     T17     T18     T19
    //   5 | T20     T21     T22     T23
    //   6 | T24     T25     T26     T27
    //   7 | T28     T29     T30     T31
    // 每个 Tn 的 v[m].l/.h 分别写同一 cell 的第一列/第二列; 例如 T1 写 s[m][0][2] 和 s[m][0][3].
    // 写出的 s[m][r][c] = 1000*m+8*r+c, 因此 s[0] 第一行为 [0,1,2,...,7].
    // x1/x2/x4 依次写 1/2/4 个矩阵到 shared, 每次都要等待全部 lane 的 shared store 完成后再读取.
    STMATRIX_X1(address, v[0]);
    __syncwarp();
    // x1 结果保存到 out[0..63], x2 结果保存到 out[64..191], x4 结果保存到 out[192..447].
    for (int i = lane; i < 64; i += 32) {
        int ld_smem_A_batch = 0;
        int ld_smem_A_r = i / 8;
        int ld_smem_A_c = i % 8;
        int st_gmem_O_batch = ld_smem_A_batch;
        int st_gmem_O_r = ld_smem_A_r;
        int st_gmem_O_c = ld_smem_A_c;
        out[st_gmem_O_batch * 64 + st_gmem_O_r * 8 + st_gmem_O_c] = s[ld_smem_A_batch][ld_smem_A_r][ld_smem_A_c];
    }
    // x1 的结果全部读完后, x2 才能覆盖 s[0].
    __syncwarp();
    STMATRIX_X2(address, v[0], v[1]);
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
    // x2 的结果全部读完后, x4 才能覆盖 s[0..1].
    __syncwarp();
    STMATRIX_X4(address, v[0], v[1], v[2], v[3]);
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
    unsigned host_in[128];
    for (int i = 0; i < 128; ++i) host_in[i] = (i / 32 * 1000 + i % 32 * 2) | ((i / 32 * 1000 + i % 32 * 2 + 1) << 16);
    unsigned* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    stmatrix_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    auto expected = [](int i) {
        int m = i / 64, r = (i / 8) % 8, c = i % 8;
        return m * 1000 + r * 8 + c;
    };
    verify::generated(host, 64, expected);
    verify::generated(host + 64, 128, expected);
    verify::generated(host + 192, 256, expected);
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
