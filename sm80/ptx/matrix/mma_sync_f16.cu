/* demo-meta
{
  "id": "sm80.ptx.matrix.mma_sync_f16",
  "title": "mma.sync f16 accumulator",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "mma.sync.f16"
  ],
  "variants": [
    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16"
  ],
  "knowledge_points": [
    "Each lane contributes packed FP16 input fragments; all 128 output elements equal 16*1*2+1."
  ],
  "prerequisites": [
    "sm80.ptx.matrix.ldmatrix",
    "sm80.cuda.numeric.half_conversion"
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

// mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 D, A, B, C: 整个 warp 计算 D = A * B + C.
// A 为 16x16 row-major, B 为 16x8 column-major, C 和 D 均为 16x8, 四个操作数均为 FP16.
// 每个 lane 的 A 片段占 4 个 32 位寄存器 (8 个 half), B 占 2 个寄存器 (4 个 half).
// C/D 各占 2 个寄存器 (4 个 half), 每个 warp 共生成 128 个输出元素.
// HMMA16816 依次传入 2 个输出 D, 4 个 A, 2 个 B, 2 个输入 C 寄存器.
// 所有输入都使用 "r" 约束传递 packed 32 位整数, 输出使用 "=r".
#define HMMA16816(RD0, RD1, RA0, RA1, RA2, RA3, RB0, RB1, RC0, RC1) \
    asm volatile(                                                   \
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "        \
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};"                 \
        : "=r"(RD0), "=r"(RD1)                                      \
        : "r"(RA0), "r"(RA1), "r"(RA2), "r"(RA3), "r"(RB0), "r"(RB1), "r"(RC0), "r"(RC1))

__global__ void mma_sync_f16_kernel(unsigned a, unsigned b, unsigned c, int* out) {
    // 0x3c00 = FP16 的 1.0, 0x4000 = 2.0, 将相同的两个 half 位模式打包进一个 unsigned.
    unsigned d0, d1;
    // MMA 输入片段布局. Tn 表示 lane n, .l/.h 分别表示一个 packed 32 位寄存器的低/高 16 位.
    // a0~a3, b0~b1 表示宏的 RA0~RA3, RB0~RB1 操作数. a0~a3 均传入 a, b0~b1 均传入 b.
    // c0~c1 表示 RC 操作数. C 的所有元素均为 1.0.
    //
    // A (16x16, row-major, 每格为相邻两列):
    // row |        0,1              2,3              4,5              6,7              8,9             10,11            12,13            14,15
    //   0 | T0:{a0.l,a0.h}   T1:{a0.l,a0.h}   T2:{a0.l,a0.h}   T3:{a0.l,a0.h}   T0:{a2.l,a2.h}   T1:{a2.l,a2.h}   T2:{a2.l,a2.h}   T3:{a2.l,a2.h}
    //   1 | T4:{a0.l,a0.h}   T5:{a0.l,a0.h}   T6:{a0.l,a0.h}   T7:{a0.l,a0.h}   T4:{a2.l,a2.h}   T5:{a2.l,a2.h}   T6:{a2.l,a2.h}   T7:{a2.l,a2.h}
    //   2 | T8:{a0.l,a0.h}   T9:{a0.l,a0.h}   T10:{a0.l,a0.h}  T11:{a0.l,a0.h}  T8:{a2.l,a2.h}   T9:{a2.l,a2.h}   T10:{a2.l,a2.h}  T11:{a2.l,a2.h}
    //   3 | T12:{a0.l,a0.h}  T13:{a0.l,a0.h}  T14:{a0.l,a0.h}  T15:{a0.l,a0.h}  T12:{a2.l,a2.h}  T13:{a2.l,a2.h}  T14:{a2.l,a2.h}  T15:{a2.l,a2.h}
    //   4 | T16:{a0.l,a0.h}  T17:{a0.l,a0.h}  T18:{a0.l,a0.h}  T19:{a0.l,a0.h}  T16:{a2.l,a2.h}  T17:{a2.l,a2.h}  T18:{a2.l,a2.h}  T19:{a2.l,a2.h}
    //   5 | T20:{a0.l,a0.h}  T21:{a0.l,a0.h}  T22:{a0.l,a0.h}  T23:{a0.l,a0.h}  T20:{a2.l,a2.h}  T21:{a2.l,a2.h}  T22:{a2.l,a2.h}  T23:{a2.l,a2.h}
    //   6 | T24:{a0.l,a0.h}  T25:{a0.l,a0.h}  T26:{a0.l,a0.h}  T27:{a0.l,a0.h}  T24:{a2.l,a2.h}  T25:{a2.l,a2.h}  T26:{a2.l,a2.h}  T27:{a2.l,a2.h}
    //   7 | T28:{a0.l,a0.h}  T29:{a0.l,a0.h}  T30:{a0.l,a0.h}  T31:{a0.l,a0.h}  T28:{a2.l,a2.h}  T29:{a2.l,a2.h}  T30:{a2.l,a2.h}  T31:{a2.l,a2.h}
    //   8 | T0:{a1.l,a1.h}   T1:{a1.l,a1.h}   T2:{a1.l,a1.h}   T3:{a1.l,a1.h}   T0:{a3.l,a3.h}   T1:{a3.l,a3.h}   T2:{a3.l,a3.h}   T3:{a3.l,a3.h}
    //   9 | T4:{a1.l,a1.h}   T5:{a1.l,a1.h}   T6:{a1.l,a1.h}   T7:{a1.l,a1.h}   T4:{a3.l,a3.h}   T5:{a3.l,a3.h}   T6:{a3.l,a3.h}   T7:{a3.l,a3.h}
    //  10 | T8:{a1.l,a1.h}   T9:{a1.l,a1.h}   T10:{a1.l,a1.h}  T11:{a1.l,a1.h}  T8:{a3.l,a3.h}   T9:{a3.l,a3.h}   T10:{a3.l,a3.h}  T11:{a3.l,a3.h}
    //  11 | T12:{a1.l,a1.h}  T13:{a1.l,a1.h}  T14:{a1.l,a1.h}  T15:{a1.l,a1.h}  T12:{a3.l,a3.h}  T13:{a3.l,a3.h}  T14:{a3.l,a3.h}  T15:{a3.l,a3.h}
    //  12 | T16:{a1.l,a1.h}  T17:{a1.l,a1.h}  T18:{a1.l,a1.h}  T19:{a1.l,a1.h}  T16:{a3.l,a3.h}  T17:{a3.l,a3.h}  T18:{a3.l,a3.h}  T19:{a3.l,a3.h}
    //  13 | T20:{a1.l,a1.h}  T21:{a1.l,a1.h}  T22:{a1.l,a1.h}  T23:{a1.l,a1.h}  T20:{a3.l,a3.h}  T21:{a3.l,a3.h}  T22:{a3.l,a3.h}  T23:{a3.l,a3.h}
    //  14 | T24:{a1.l,a1.h}  T25:{a1.l,a1.h}  T26:{a1.l,a1.h}  T27:{a1.l,a1.h}  T24:{a3.l,a3.h}  T25:{a3.l,a3.h}  T26:{a3.l,a3.h}  T27:{a3.l,a3.h}
    //  15 | T28:{a1.l,a1.h}  T29:{a1.l,a1.h}  T30:{a1.l,a1.h}  T31:{a1.l,a1.h}  T28:{a3.l,a3.h}  T29:{a3.l,a3.h}  T30:{a3.l,a3.h}  T31:{a3.l,a3.h}
    //
    // B (16x8, column-major, 同一寄存器的低/高 16 位对应相邻两行):
    // row |       0            1            2            3            4            5            6            7
    //   0 | T0:b0.l      T4:b0.l      T8:b0.l      T12:b0.l     T16:b0.l     T20:b0.l     T24:b0.l     T28:b0.l
    //   1 | T0:b0.h      T4:b0.h      T8:b0.h      T12:b0.h     T16:b0.h     T20:b0.h     T24:b0.h     T28:b0.h
    //   2 | T1:b0.l      T5:b0.l      T9:b0.l      T13:b0.l     T17:b0.l     T21:b0.l     T25:b0.l     T29:b0.l
    //   3 | T1:b0.h      T5:b0.h      T9:b0.h      T13:b0.h     T17:b0.h     T21:b0.h     T25:b0.h     T29:b0.h
    //   4 | T2:b0.l      T6:b0.l      T10:b0.l     T14:b0.l     T18:b0.l     T22:b0.l     T26:b0.l     T30:b0.l
    //   5 | T2:b0.h      T6:b0.h      T10:b0.h     T14:b0.h     T18:b0.h     T22:b0.h     T26:b0.h     T30:b0.h
    //   6 | T3:b0.l      T7:b0.l      T11:b0.l     T15:b0.l     T19:b0.l     T23:b0.l     T27:b0.l     T31:b0.l
    //   7 | T3:b0.h      T7:b0.h      T11:b0.h     T15:b0.h     T19:b0.h     T23:b0.h     T27:b0.h     T31:b0.h
    //   8 | T0:b1.l      T4:b1.l      T8:b1.l      T12:b1.l     T16:b1.l     T20:b1.l     T24:b1.l     T28:b1.l
    //   9 | T0:b1.h      T4:b1.h      T8:b1.h      T12:b1.h     T16:b1.h     T20:b1.h     T24:b1.h     T28:b1.h
    //  10 | T1:b1.l      T5:b1.l      T9:b1.l      T13:b1.l     T17:b1.l     T21:b1.l     T25:b1.l     T29:b1.l
    //  11 | T1:b1.h      T5:b1.h      T9:b1.h      T13:b1.h     T17:b1.h     T21:b1.h     T25:b1.h     T29:b1.h
    //  12 | T2:b1.l      T6:b1.l      T10:b1.l     T14:b1.l     T18:b1.l     T22:b1.l     T26:b1.l     T30:b1.l
    //  13 | T2:b1.h      T6:b1.h      T10:b1.h     T14:b1.h     T18:b1.h     T22:b1.h     T26:b1.h     T30:b1.h
    //  14 | T3:b1.l      T7:b1.l      T11:b1.l     T15:b1.l     T19:b1.l     T23:b1.l     T27:b1.l     T31:b1.l
    //  15 | T3:b1.h      T7:b1.h      T11:b1.h     T15:b1.h     T19:b1.h     T23:b1.h     T27:b1.h     T31:b1.h
    //
    // C (16x8, 每格对应相邻两列, 一个 packed FP16 寄存器):
    // row |        0,1              2,3              4,5              6,7
    //   0 | T0:{c0.l,c0.h}   T1:{c0.l,c0.h}   T2:{c0.l,c0.h}   T3:{c0.l,c0.h}
    //   1 | T4:{c0.l,c0.h}   T5:{c0.l,c0.h}   T6:{c0.l,c0.h}   T7:{c0.l,c0.h}
    //   2 | T8:{c0.l,c0.h}   T9:{c0.l,c0.h}   T10:{c0.l,c0.h}  T11:{c0.l,c0.h}
    //   3 | T12:{c0.l,c0.h}  T13:{c0.l,c0.h}  T14:{c0.l,c0.h}  T15:{c0.l,c0.h}
    //   4 | T16:{c0.l,c0.h}  T17:{c0.l,c0.h}  T18:{c0.l,c0.h}  T19:{c0.l,c0.h}
    //   5 | T20:{c0.l,c0.h}  T21:{c0.l,c0.h}  T22:{c0.l,c0.h}  T23:{c0.l,c0.h}
    //   6 | T24:{c0.l,c0.h}  T25:{c0.l,c0.h}  T26:{c0.l,c0.h}  T27:{c0.l,c0.h}
    //   7 | T28:{c0.l,c0.h}  T29:{c0.l,c0.h}  T30:{c0.l,c0.h}  T31:{c0.l,c0.h}
    //   8 | T0:{c1.l,c1.h}   T1:{c1.l,c1.h}   T2:{c1.l,c1.h}   T3:{c1.l,c1.h}
    //   9 | T4:{c1.l,c1.h}   T5:{c1.l,c1.h}   T6:{c1.l,c1.h}   T7:{c1.l,c1.h}
    //  10 | T8:{c1.l,c1.h}   T9:{c1.l,c1.h}   T10:{c1.l,c1.h}  T11:{c1.l,c1.h}
    //  11 | T12:{c1.l,c1.h}  T13:{c1.l,c1.h}  T14:{c1.l,c1.h}  T15:{c1.l,c1.h}
    //  12 | T16:{c1.l,c1.h}  T17:{c1.l,c1.h}  T18:{c1.l,c1.h}  T19:{c1.l,c1.h}
    //  13 | T20:{c1.l,c1.h}  T21:{c1.l,c1.h}  T22:{c1.l,c1.h}  T23:{c1.l,c1.h}
    //  14 | T24:{c1.l,c1.h}  T25:{c1.l,c1.h}  T26:{c1.l,c1.h}  T27:{c1.l,c1.h}
    //  15 | T28:{c1.l,c1.h}  T29:{c1.l,c1.h}  T30:{c1.l,c1.h}  T31:{c1.l,c1.h}
    // 每个输出为 16 * (1.0 * 2.0) + 1.0 = 33.0, 其 FP16 位模式为 0x5020.
    HMMA16816(d0, d1, a, a, a, a, b, b, c, c);
    // MMA 执行后的输出寄存器布局, 每个矩阵元素的结果均为 33.0.
    // D (16x8, 每格对应相邻两列, 一个 packed FP16 寄存器):
    // row |        0,1              2,3              4,5              6,7
    //   0 | T0:{d0.l,d0.h}   T1:{d0.l,d0.h}   T2:{d0.l,d0.h}   T3:{d0.l,d0.h}
    //   1 | T4:{d0.l,d0.h}   T5:{d0.l,d0.h}   T6:{d0.l,d0.h}   T7:{d0.l,d0.h}
    //   2 | T8:{d0.l,d0.h}   T9:{d0.l,d0.h}   T10:{d0.l,d0.h}  T11:{d0.l,d0.h}
    //   3 | T12:{d0.l,d0.h}  T13:{d0.l,d0.h}  T14:{d0.l,d0.h}  T15:{d0.l,d0.h}
    //   4 | T16:{d0.l,d0.h}  T17:{d0.l,d0.h}  T18:{d0.l,d0.h}  T19:{d0.l,d0.h}
    //   5 | T20:{d0.l,d0.h}  T21:{d0.l,d0.h}  T22:{d0.l,d0.h}  T23:{d0.l,d0.h}
    //   6 | T24:{d0.l,d0.h}  T25:{d0.l,d0.h}  T26:{d0.l,d0.h}  T27:{d0.l,d0.h}
    //   7 | T28:{d0.l,d0.h}  T29:{d0.l,d0.h}  T30:{d0.l,d0.h}  T31:{d0.l,d0.h}
    //   8 | T0:{d1.l,d1.h}   T1:{d1.l,d1.h}   T2:{d1.l,d1.h}   T3:{d1.l,d1.h}
    //   9 | T4:{d1.l,d1.h}   T5:{d1.l,d1.h}   T6:{d1.l,d1.h}   T7:{d1.l,d1.h}
    //  10 | T8:{d1.l,d1.h}   T9:{d1.l,d1.h}   T10:{d1.l,d1.h}  T11:{d1.l,d1.h}
    //  11 | T12:{d1.l,d1.h}  T13:{d1.l,d1.h}  T14:{d1.l,d1.h}  T15:{d1.l,d1.h}
    //  12 | T16:{d1.l,d1.h}  T17:{d1.l,d1.h}  T18:{d1.l,d1.h}  T19:{d1.l,d1.h}
    //  13 | T20:{d1.l,d1.h}  T21:{d1.l,d1.h}  T22:{d1.l,d1.h}  T23:{d1.l,d1.h}
    //  14 | T24:{d1.l,d1.h}  T25:{d1.l,d1.h}  T26:{d1.l,d1.h}  T27:{d1.l,d1.h}
    //  15 | T28:{d1.l,d1.h}  T29:{d1.l,d1.h}  T30:{d1.l,d1.h}  T31:{d1.l,d1.h}
    // 每个输出寄存器内低 16 位和高 16 位均为 0x5020, 所以验证两个寄存器都等于 0x50205020.
    out[threadIdx.x] = d0 == 0x50205020u && d1 == 0x50205020u;
}

int main() {
    int* device = nullptr;
    int host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    mma_sync_f16_kernel<<<1, 32>>>(0x3c003c00u, 0x40004000u, 0x3c003c00u, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
