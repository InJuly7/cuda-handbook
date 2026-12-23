/* demo-meta
{
  "id": "sm80.ptx.matrix.mma_sync_f32",
  "title": "mma.sync f32 accumulator",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "mma.sync.f32"
  ],
  "variants": [
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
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

// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 D, A, B, C: 整个 warp 计算 D = A * B + C.
// m16n8k16 表示 M = 16, N = 8, K = 16. A 为 16x16, B 为 16x8, C/D 为 16x8.
// .row.col 分别指定 A 为 row-major, B 为 column-major.
// 四个类型后缀依次对应 D, A, B, C. A/B 为 FP16, C/D 为 FP32 (累加器和输出).
// 每个 lane 的 A 片段用 4 个 32 位寄存器装 8 个 FP16, B 用 2 个寄存器装 4 个 FP16.
// C 和 D 各用 4 个 FP32 寄存器, 每个 warp 共生成 32 * 4 = 128 个输出元素.
// HMMA16816F32 依次传入 4 个输出 D, 4 个 A, 2 个 B, 4 个输入 C 寄存器.
// A/B 使用 "r" 约束传递 packed 32 位整数, C 使用 "f", D 使用 "=f" 传递 FP32.
#define HMMA16816F32(RD0, RD1, RD2, RD3, RA0, RA1, RA2, RA3, RB0, RB1, RC0, RC1, RC2, RC3) \
    asm volatile(                                                                          \
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "                               \
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"                        \
        : "=f"(RD0), "=f"(RD1), "=f"(RD2), "=f"(RD3)                                       \
        : "r"(RA0), "r"(RA1), "r"(RA2), "r"(RA3), "r"(RB0), "r"(RB1), "f"(RC0), "f"(RC1), "f"(RC2), "f"(RC3))

__global__ void mma_sync_f32_kernel(unsigned a, unsigned b, float c, int* out) {
    // FP16 位模式 0x3c00 = 1.0, 0x4000 = 2.0. 每个 32 位寄存器封装两个相同 FP16 值.
    float d0, d1, d2, d3;
    // MMA 输入片段布局. Tn 表示 lane n, .l/.h 分别表示一个 packed 32 位寄存器的低/高 16 位.
    // a0~a3, b0~b1 表示宏的 RA0~RA3, RB0~RB1 操作数. a0~a3 均传入 a, b0~b1 均传入 b.
    // c0~c3 表示 RC 操作数. C 的所有元素均为 1.0.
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
    // C (16x8, 每格对应相邻两列, 两个 FP32 寄存器):
    // row |        0,1              2,3              4,5              6,7
    //   0 | T0:{c0,c1}       T1:{c0,c1}       T2:{c0,c1}       T3:{c0,c1}
    //   1 | T4:{c0,c1}       T5:{c0,c1}       T6:{c0,c1}       T7:{c0,c1}
    //   2 | T8:{c0,c1}       T9:{c0,c1}       T10:{c0,c1}      T11:{c0,c1}
    //   3 | T12:{c0,c1}      T13:{c0,c1}      T14:{c0,c1}      T15:{c0,c1}
    //   4 | T16:{c0,c1}      T17:{c0,c1}      T18:{c0,c1}      T19:{c0,c1}
    //   5 | T20:{c0,c1}      T21:{c0,c1}      T22:{c0,c1}      T23:{c0,c1}
    //   6 | T24:{c0,c1}      T25:{c0,c1}      T26:{c0,c1}      T27:{c0,c1}
    //   7 | T28:{c0,c1}      T29:{c0,c1}      T30:{c0,c1}      T31:{c0,c1}
    //   8 | T0:{c2,c3}       T1:{c2,c3}       T2:{c2,c3}       T3:{c2,c3}
    //   9 | T4:{c2,c3}       T5:{c2,c3}       T6:{c2,c3}       T7:{c2,c3}
    //  10 | T8:{c2,c3}       T9:{c2,c3}       T10:{c2,c3}      T11:{c2,c3}
    //  11 | T12:{c2,c3}      T13:{c2,c3}      T14:{c2,c3}      T15:{c2,c3}
    //  12 | T16:{c2,c3}      T17:{c2,c3}      T18:{c2,c3}      T19:{c2,c3}
    //  13 | T20:{c2,c3}      T21:{c2,c3}      T22:{c2,c3}      T23:{c2,c3}
    //  14 | T24:{c2,c3}      T25:{c2,c3}      T26:{c2,c3}      T27:{c2,c3}
    //  15 | T28:{c2,c3}      T29:{c2,c3}      T30:{c2,c3}      T31:{c2,c3}
    // A 的所有元素为 1.0, B 为 2.0, C 为 1.0, 每个输出为 16 * (1.0 * 2.0) + 1.0 = 33.0.
    HMMA16816F32(d0, d1, d2, d3, a, a, a, a, b, b, c, c, c, c);
    // MMA 执行后的输出寄存器布局, 每个矩阵元素的结果均为 33.0.
    // D (16x8, 每格对应相邻两列, 两个 FP32 寄存器):
    // row |        0,1              2,3              4,5              6,7
    //   0 | T0:{d0,d1}       T1:{d0,d1}       T2:{d0,d1}       T3:{d0,d1}
    //   1 | T4:{d0,d1}       T5:{d0,d1}       T6:{d0,d1}       T7:{d0,d1}
    //   2 | T8:{d0,d1}       T9:{d0,d1}       T10:{d0,d1}      T11:{d0,d1}
    //   3 | T12:{d0,d1}      T13:{d0,d1}      T14:{d0,d1}      T15:{d0,d1}
    //   4 | T16:{d0,d1}      T17:{d0,d1}      T18:{d0,d1}      T19:{d0,d1}
    //   5 | T20:{d0,d1}      T21:{d0,d1}      T22:{d0,d1}      T23:{d0,d1}
    //   6 | T24:{d0,d1}      T25:{d0,d1}      T26:{d0,d1}      T27:{d0,d1}
    //   7 | T28:{d0,d1}      T29:{d0,d1}      T30:{d0,d1}      T31:{d0,d1}
    //   8 | T0:{d2,d3}       T1:{d2,d3}       T2:{d2,d3}       T3:{d2,d3}
    //   9 | T4:{d2,d3}       T5:{d2,d3}       T6:{d2,d3}       T7:{d2,d3}
    //  10 | T8:{d2,d3}       T9:{d2,d3}       T10:{d2,d3}      T11:{d2,d3}
    //  11 | T12:{d2,d3}      T13:{d2,d3}      T14:{d2,d3}      T15:{d2,d3}
    //  12 | T16:{d2,d3}      T17:{d2,d3}      T18:{d2,d3}      T19:{d2,d3}
    //  13 | T20:{d2,d3}      T21:{d2,d3}      T22:{d2,d3}      T23:{d2,d3}
    //  14 | T24:{d2,d3}      T25:{d2,d3}      T26:{d2,d3}      T27:{d2,d3}
    //  15 | T28:{d2,d3}      T29:{d2,d3}      T30:{d2,d3}      T31:{d2,d3}
    out[threadIdx.x] = d0 == 33 && d1 == 33 && d2 == 33 && d3 == 33;
}

int main() {
    int* device = nullptr;
    int host[32]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));

    mma_sync_f32_kernel<<<1, 32>>>(0x3c003c00u, 0x40004000u, 1.0f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::all_equal(host, 1);
    CUDA_CHECK(cudaFree(device));
}
