/* demo-meta
{
  "id": "blackwell.ptx.matrix.ldmatrix_fp4",
  "title": "Sub-byte ldmatrix",
  "stage": "blackwell",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_120a",
  "learned": false,
  "primitives": [
    "ldmatrix.b4x16_p64"
  ],
  "variants": [
    "ldmatrix.sync.aligned.m8n16.x1.shared.b8x16.b4x16_p64"
  ],
  "knowledge_points": [
    "Load eight rows of sixteen packed four-bit elements with 64 bits of padding per row; unpack each element into a byte."
  ],
  "prerequisites": [
    "sm80.ptx.matrix.ldmatrix",
    "blackwell.ptx.numeric.cvt_fp4"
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

// ldmatrix.sync.aligned.m8n16.x1.shared.b8x16.b4x16_p64 {R}, [addr] 从 SMem 向整个 warp 的寄存器加载矩阵.
// .sync.aligned 要求整个 warp 的线程共同执行该指令. .m8n16.x1 指定一个 8x16 矩阵.
// .b4x16_p64 指定每行先放 16 个打包的 4 位元素 (8 字节), 再放 64 位行尾填充 (8 字节).
// .b8x16 将每个 4 位元素放入输出字节的低 4 位, 每个 lane 得到 1 个含 4 个字节的 32 位寄存器.
// .x1 只使用 lane 0~7 提供的 8 个行起始地址. addr 是 shared 字节地址.
// 每组 4 个连续 lane 接收一整行, 行号 row = lane / 4, 首列列号 col = 4 * (lane % 4).
// "=r" 为 32 位输出寄存器, "r" 为 32 位输入地址.
#define LDMATRIX_X1_FP4(R, addr) asm volatile("ldmatrix.sync.aligned.m8n16.x1.shared.b8x16.b4x16_p64 {%0}, [%1];" : "=r"(R) : "r"(addr) : "memory")

__global__ void ldmatrix_fp4_kernel(const unsigned char* in, unsigned* out) {
    // 一个 8x16 逻辑矩阵, 每行占 16 字节且按 16 字节对齐.
    // 每行字节 0~7 均为 0x22, 解包得到 16 个值 2. 字节 8~15 的 0xff 是行尾填充.
    __shared__ __align__(16) unsigned char rows[8][16];
    for (int i = threadIdx.x; i < 128; i += 32) {
        int col = i % 16;
        rows[i / 16][col] = in[i];
    }
    __syncwarp();
    // lane 0~7 提供 rows[0]~rows[7] 的起始地址.
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(rows[threadIdx.x % 8]));
    unsigned result;
    LDMATRIX_X1_FP4(result, addr);
    // 指令执行后的寄存器布局. Tn 表示 lane n, b0~b3 表示 result 从低位到高位的 4 个字节.
    // b0,b1 位于低 16 位 (.l), b2,b3 位于高 16 位 (.h). 每个字节的低 4 位保存一个输入元素.
    // 下表行列是 SMem 中 4 位元素的逻辑坐标. 每格对应一个 lane 的 result, 左到右对应 b0~b3.
    // row |       0,1,2,3          4,5,6,7          8,9,10,11        12,13,14,15     | 各列的输入值
    //   0 | T0:{b0,b1,b2,b3}   T1:{b0,b1,b2,b3}   T2:{b0,b1,b2,b3}   T3:{b0,b1,b2,b3}   | 2 2 2 2  2 2 2 2  2 2 2 2  2 2 2 2
    //   1 | T4:{b0,b1,b2,b3}   T5:{b0,b1,b2,b3}   T6:{b0,b1,b2,b3}   T7:{b0,b1,b2,b3}   | 2 2 2 2  2 2 2 2  2 2 2 2  2 2 2 2
    //   2 | T8:{b0,b1,b2,b3}   T9:{b0,b1,b2,b3}   T10:{b0,b1,b2,b3}  T11:{b0,b1,b2,b3}  | 2 2 2 2  2 2 2 2  2 2 2 2  2 2 2 2
    //   3 | T12:{b0,b1,b2,b3}  T13:{b0,b1,b2,b3}  T14:{b0,b1,b2,b3}  T15:{b0,b1,b2,b3}  | 2 2 2 2  2 2 2 2  2 2 2 2  2 2 2 2
    //   4 | T16:{b0,b1,b2,b3}  T17:{b0,b1,b2,b3}  T18:{b0,b1,b2,b3}  T19:{b0,b1,b2,b3}  | 2 2 2 2  2 2 2 2  2 2 2 2  2 2 2 2
    //   5 | T20:{b0,b1,b2,b3}  T21:{b0,b1,b2,b3}  T22:{b0,b1,b2,b3}  T23:{b0,b1,b2,b3}  | 2 2 2 2  2 2 2 2  2 2 2 2  2 2 2 2
    //   6 | T24:{b0,b1,b2,b3}  T25:{b0,b1,b2,b3}  T26:{b0,b1,b2,b3}  T27:{b0,b1,b2,b3}  | 2 2 2 2  2 2 2 2  2 2 2 2  2 2 2 2
    //   7 | T28:{b0,b1,b2,b3}  T29:{b0,b1,b2,b3}  T30:{b0,b1,b2,b3}  T31:{b0,b1,b2,b3}  | 2 2 2 2  2 2 2 2  2 2 2 2  2 2 2 2
    // 写回各 lane 的 result, Host 用 0x0f0f0f0f 屏蔽每个字节的高 4 位后验证.
    out[threadIdx.x] = result;
}
int main() {
    unsigned *device = nullptr, host[32]{};
    unsigned char host_in[128];
    for (int i = 0; i < 128; ++i) host_in[i] = i % 16 < 8 ? 0x22 : 0xff;
    unsigned char* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    ldmatrix_fp4_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_of(host, [&](auto x) { return (x & 0x0f0f0f0fu) == 0x02020202u; });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
