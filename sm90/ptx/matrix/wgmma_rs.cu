/* demo-meta
{
  "id": "sm90.ptx.matrix.wgmma_rs",
  "title": "WGMMA register/shared",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_90a",
  "learned": true,
  "primitives": [
    "wgmma.mma_async.rs"
  ],
  "variants": [
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16",
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16",
    "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16"
  ],
  "knowledge_points": [
    "Each lane packs eight FP16 elements of A into four registers. All 512 outputs match CPU dot products plus 1.",
    "Fence, group commit and wait establish the async register lifetime."
  ],
  "prerequisites": [
    "sm90.ptx.matrix.wgmma_ss"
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
#include <random>

// CUDA_CHECK(call): 检查 CUDA Runtime API 调用结果.
// 执行 call 一次, 若返回值不是 cudaSuccess, 则打印文件名, 行号和错误信息并退出程序.
// call: 返回 cudaError_t 的 CUDA Runtime API 调用表达式.
#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// fence.proxy.async.shared::cta: 发布线程对共享内存的写入.
// 使当前线程通过 generic proxy 完成的B 的写入对后续通过 async proxy 访问该区域的指令可见.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// WGMMA_FENCE_ACCUMULATORS(C0, C1, C2, C3): 约束编译器对累加器的访问顺序.
// 空 asm 将 C0, C1, C2, C3 都声明为读写操作数, 保持寄存器值的依赖关系, 不生成硬件同步指令.
// C0 (%0, "+f"): 当前线程的第 0 个 FP32 累加寄存器, 同时作为输入和输出.
// C1 (%1, "+f"): 当前线程的第 1 个 FP32 累加寄存器, 同时作为输入和输出.
// C2 (%2, "+f"): 当前线程的第 2 个 FP32 累加寄存器, 同时作为输入和输出.
// C3 (%3, "+f"): 当前线程的第 3 个 FP32 累加寄存器, 同时作为输入和输出.
#define WGMMA_FENCE_ACCUMULATORS(C0, C1, C2, C3) asm volatile("" : "+f"(C0), "+f"(C1), "+f"(C2), "+f"(C3))
// wgmma.fence.sync.aligned: 约束 warpgroup 内寄存器的访问顺序.
// 4 个 warp 一致执行, 使各线程先前对累加器等寄存器的访问排在后续异步矩阵乘加之前. 结果仍需等待对应组完成.
#define WGMMA_FENCE() asm volatile("wgmma.fence.sync.aligned;" ::: "memory")
// wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {C0, C1, C2, C3}, {RA0, RA1, RA2, RA3}, desc_b, p, 1, 1, 0: 异步矩阵乘加.
// 128 个线程用 RA0..RA3 和 desc_b 提供 A 和 B, 将 64x16 与 16x8 的 FP16 矩阵相乘, 累加到各线程的 C0..C3 中.
// C0     (%0, "+f"): 32 位浮点读写寄存器, 输入 C[r][c], 完成后保存 D[r][c].
// C1     (%1, "+f"): 32 位浮点读写寄存器, 输入 C[r][c+1], 完成后保存 D[r][c+1].
// C2     (%2, "+f"): 32 位浮点读写寄存器, 输入 C[r+8][c], 完成后保存 D[r+8][c].
// C3     (%3, "+f"): 32 位浮点读写寄存器, 输入 C[r+8][c+1], 完成后保存 D[r+8][c+1].
// RA0    (%4, "r"):  32 位输入寄存器, .l 和 .h 依次保存 A[r][c..c+1] 的两个 FP16 元素.
// RA1    (%5, "r"):  32 位输入寄存器, .l 和 .h 依次保存 A[r+8][c..c+1] 的两个 FP16 元素.
// RA2    (%6, "r"):  32 位输入寄存器, .l 和 .h 依次保存 A[r][c+8..c+9] 的两个 FP16 元素.
// RA3    (%7, "r"):  32 位输入寄存器, .l 和 .h 依次保存 A[r+8][c+8..c+9] 的两个 FP16 元素.
// desc_b (%8, "l"):  64 位 B 矩阵描述符, 编码共享内存基址和步长, 地址与偏移按 16 字节对齐.
// p 恒为真, D=A*B+C. 两个输入符号因子均为 1 (取 -1 时反号), 末尾每个转置位均为 0, 共享内存中的 B 为 K-major.
// w 为 warp 编号, t 为 warp 内 lane 编号, r=16*w+t/4, c=2*(t%4). 下方布局图给出每个线程的坐标.
#define WGMMA_M64N8K16_F32_RS(C0, C1, C2, C3, RA0, RA1, RA2, RA3, desc_b) \
    asm volatile(                                                         \
        "{ .reg .pred p; setp.ne.u32 p, 1, 0;"                            \
        " wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16"              \
        " {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0; }"                \
        : "+f"(C0), "+f"(C1), "+f"(C2), "+f"(C3)                          \
        : "r"(RA0), "r"(RA1), "r"(RA2), "r"(RA3), "l"(desc_b)             \
        : "memory")
// wgmma.commit_group.sync.aligned: 提交一组异步矩阵乘加.
// 整个 warpgroup 一致执行, 将此前尚未分组的异步矩阵乘加归入新组, 供后续 wait_group 等待.
#define WGMMA_COMMIT_GROUP() asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory")
// wgmma.wait_group.sync.aligned n: 等待已提交的矩阵乘加组完成.
// 整个 warpgroup 等待除最近 n 组外的所有已提交组完成. n=0, 返回后各线程可读取自己的 4 个 FP32 结果.
// n (%0, "n"): 允许尚未完成的最新组数上限, 取值为 0..7 的整数立即数.
#define WGMMA_WAIT_GROUP(n) asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(n) : "memory")

// __cvta_generic_to_shared(p) 返回 CTA 内的 shared 字节地址 (此处 size_t 为 64 位).
// SM90 每个 CTA 最多使用 227 KiB, 地址只需低 18 位 (覆盖 256 KiB).
// SMem_B 显式指定 __align__(128), 满足 16 B 对齐, 低 4 位为 0, address >> 4 只占 14 位.
// WGMMA 64 位编码格式 (S=swizzle, B=base offset, R=保留位, 地址和偏移以 16 B 为单位):
// 高 32 位: S[63:62] | R[61:52] | B[51:49] | R[48:46] | SBO[45:32] (14 位).
// 中间 16 位: R[31:30] | LBO[29:16] (14 位).
// 低 16 位:   R[15:14] | addr[13:0] (14 位).
// 本例无 swizzle, S, B 和各保留位均为 0.
// 例: 假设 SMem_B 从 0x0080 开始, A 由寄存器提供, 只需为 B 构造描述符.
//      高 32 位 | 中间 16 位 | 低 16 位
// desc_B: 0x00000010 | 0x0008 | 0x0008 = 0x0000001000080008.
// addr[13:0] = address >> 4, desc_B 的地址字段为 0x0080 >> 4 = 0x0008.
// LBO[29:16] (leading byte offset): 沿 K 维, B 向下跨 8 行.
// 从 SMem_B[0] 的 B[0][0] 到 SMem_B[64] 的 B[8][0], 跨过 1 个 8x8 小块, 相隔 8*8*2 = 128 B.
// LBO = 128 >> 4 = 8, 写入描述符时 8ull << 16 = 0x0008 0000.
// SBO[45:32] (stride byte offset): 沿 N 维, B 向右跨 8 列, 相隔 16*8*2 = 256 B.
// 本例 B 只有 8 列, 用不到该步长.
// SBO = 256 >> 4 = 16, 写入描述符时 16ull << 32 = 0x0010 0000 0000.
__device__ unsigned long long descriptor(const void* p) {
    unsigned long long address = __cvta_generic_to_shared(p);
    return (address >> 4) | (8ull << 16) | (16ull << 32);
}
// 同一行相邻的两个 half 按列号递增的顺序放入一个 32 位寄存器.
__device__ unsigned pack_A(const __half* input_A, int r, int k) {
    unsigned lo = __half_as_ushort(input_A[r * 16 + k]);
    unsigned hi = __half_as_ushort(input_A[r * 16 + k + 1]);
    return lo | (hi << 16);
}
__global__ void wgmma_rs_kernel(const __half* input_A, const __half* input_B, float initial_C, float* out) {
    __shared__ __align__(128) __half SMem_B[8 * 16];
    // B 有 16 行 8 列, 沿 K 维把每列分成上下两半部分. 每半部分的 8 个 half 在 SMem_B 中连续存放, 占 16 B.
    // 按 SMem_B 下标从小到大看, SMem_B[0..63] 逐列存放 B 第 0..7 列的上半部分 (第 0..7 行). B[7][0] 后面紧接着 B[0][1]
    // SMem_B[64..127] 再从第 0 列开始, 逐列存放这 8 列的下半部分 (第 8..15 行).即 B[8][0] 位于 SMem_B[64]
    // 128 个线程只需 1 轮, 每组 8 个线程按行号递增的顺序各写 1 个 half:
    // T0   T1   T2   T3   T4   T5   T6   T7   -> SMem_B[0..7] = B[0..7][0].
    // T8   T9   T10  T11  T12  T13  T14  T15  -> SMem_B[8..15] = B[0..7][1].
    // T16  T17  T18  T19  T20  T21  T22  T23  -> SMem_B[16..23] = B[0..7][2].
    // T24  T25  T26  T27  T28  T29  T30  T31  -> SMem_B[24..31] = B[0..7][3].
    // T32  T33  T34  T35  T36  T37  T38  T39  -> SMem_B[32..39] = B[0..7][4].
    // T40  T41  T42  T43  T44  T45  T46  T47  -> SMem_B[40..47] = B[0..7][5].
    // T48  T49  T50  T51  T52  T53  T54  T55  -> SMem_B[48..55] = B[0..7][6].
    // T56  T57  T58  T59  T60  T61  T62  T63  -> SMem_B[56..63] = B[0..7][7].
    // T64  T65  T66  T67  T68  T69  T70  T71  -> SMem_B[64..71] = B[8..15][0].
    // T72  T73  T74  T75  T76  T77  T78  T79  -> SMem_B[72..79] = B[8..15][1].
    // T80  T81  T82  T83  T84  T85  T86  T87  -> SMem_B[80..87] = B[8..15][2].
    // T88  T89  T90  T91  T92  T93  T94  T95  -> SMem_B[88..95] = B[8..15][3].
    // T96  T97  T98  T99  T100 T101 T102 T103 -> SMem_B[96..103] = B[8..15][4].
    // T104 T105 T106 T107 T108 T109 T110 T111 -> SMem_B[104..111] = B[8..15][5].
    // T112 T113 T114 T115 T116 T117 T118 T119 -> SMem_B[112..119] = B[8..15][6].
    // T120 T121 T122 T123 T124 T125 T126 T127 -> SMem_B[120..127] = B[8..15][7].
    // 以 block 内线程 8 为例, i = 8 对应 B[0][1]. 它从全局内存的 input_B[1] 读出 38, 写到 SMem_B[8].
    // 线程 72 写 SMem_B[72] = B[8][1]. 两处相隔 64 个 half, 即描述符中跨 K 小块的 128 B.
    for (int i = threadIdx.x; i < 8 * 16; i += 128) {
        int ld_gmem_B_r = (i / 64) * 8 + i % 8;
        int ld_gmem_B_c = (i / 8) % 8;
        // 把 SMem_B 看作 16 行 x 8 列的物理数组, 每个物理行存放 B 的半列.
        // int st_smem_B_r = i / 8;
        // int st_smem_B_c = i % 8;
        // offset = st_smem_B_r * 8 + st_smem_B_c = i.
        SMem_B[i] = input_B[ld_gmem_B_r * 8 + ld_gmem_B_c];
    }
    // 每个线程执行自己的 proxy fence 后再 CTA 同步, WGMMA 才能通过 async proxy 读取完整的 B.
    FENCE_PROXY_ASYNC_SHARED();
    __syncthreads();
    // desc_B 描述 SMem_B 在共享内存中的布局. 128 个线程共用同一份 B, 各自的 reg_C0..reg_C3 则对应不同的输出位置.
    float reg_C0 = initial_C, reg_C1 = initial_C, reg_C2 = initial_C, reg_C3 = initial_C;
    unsigned long long desc_B = descriptor(SMem_B);

    // C (64x8) 的寄存器映射. T00.reg_C0 表示线程 0 的 reg_C0, 乘加完成后同一寄存器保存 D 的对应元素.
    // warpgroup 的片段按 16 行一 warp 分布.
    // warp 0: 前 8 行用 reg_C0,reg_C1, 后 8 行由相同线程用 reg_C2,reg_C3 保存.
    // 行号 |    列 0    |    列 1    |    列 2    |    列 3    |    列 4    |    列 5    |    列 6    |    列 7
    //    0 | T00.reg_C0 | T00.reg_C1 | T01.reg_C0 | T01.reg_C1 | T02.reg_C0 | T02.reg_C1 | T03.reg_C0 | T03.reg_C1
    //    1 | T04.reg_C0 | T04.reg_C1 | T05.reg_C0 | T05.reg_C1 | T06.reg_C0 | T06.reg_C1 | T07.reg_C0 | T07.reg_C1
    //    2 | T08.reg_C0 | T08.reg_C1 | T09.reg_C0 | T09.reg_C1 | T10.reg_C0 | T10.reg_C1 | T11.reg_C0 | T11.reg_C1
    //    3 | T12.reg_C0 | T12.reg_C1 | T13.reg_C0 | T13.reg_C1 | T14.reg_C0 | T14.reg_C1 | T15.reg_C0 | T15.reg_C1
    //    4 | T16.reg_C0 | T16.reg_C1 | T17.reg_C0 | T17.reg_C1 | T18.reg_C0 | T18.reg_C1 | T19.reg_C0 | T19.reg_C1
    //    5 | T20.reg_C0 | T20.reg_C1 | T21.reg_C0 | T21.reg_C1 | T22.reg_C0 | T22.reg_C1 | T23.reg_C0 | T23.reg_C1
    //    6 | T24.reg_C0 | T24.reg_C1 | T25.reg_C0 | T25.reg_C1 | T26.reg_C0 | T26.reg_C1 | T27.reg_C0 | T27.reg_C1
    //    7 | T28.reg_C0 | T28.reg_C1 | T29.reg_C0 | T29.reg_C1 | T30.reg_C0 | T30.reg_C1 | T31.reg_C0 | T31.reg_C1
    // -----+-----------+-----------+-----------+-----------+-----------+-----------+-----------+-----------
    //    8 | T00.reg_C2 | T00.reg_C3 | T01.reg_C2 | T01.reg_C3 | T02.reg_C2 | T02.reg_C3 | T03.reg_C2 | T03.reg_C3
    //    9 | T04.reg_C2 | T04.reg_C3 | T05.reg_C2 | T05.reg_C3 | T06.reg_C2 | T06.reg_C3 | T07.reg_C2 | T07.reg_C3
    //   10 | T08.reg_C2 | T08.reg_C3 | T09.reg_C2 | T09.reg_C3 | T10.reg_C2 | T10.reg_C3 | T11.reg_C2 | T11.reg_C3
    //   11 | T12.reg_C2 | T12.reg_C3 | T13.reg_C2 | T13.reg_C3 | T14.reg_C2 | T14.reg_C3 | T15.reg_C2 | T15.reg_C3
    //   12 | T16.reg_C2 | T16.reg_C3 | T17.reg_C2 | T17.reg_C3 | T18.reg_C2 | T18.reg_C3 | T19.reg_C2 | T19.reg_C3
    //   13 | T20.reg_C2 | T20.reg_C3 | T21.reg_C2 | T21.reg_C3 | T22.reg_C2 | T22.reg_C3 | T23.reg_C2 | T23.reg_C3
    //   14 | T24.reg_C2 | T24.reg_C3 | T25.reg_C2 | T25.reg_C3 | T26.reg_C2 | T26.reg_C3 | T27.reg_C2 | T27.reg_C3
    //   15 | T28.reg_C2 | T28.reg_C3 | T29.reg_C2 | T29.reg_C3 | T30.reg_C2 | T30.reg_C3 | T31.reg_C2 | T31.reg_C3
    // 其余 warp 按相同布局重复, 列号和寄存器编号保持不变.
    // warp 1: 第 16..23 行用 reg_C0,reg_C1, 第 24..31 行用 reg_C2,reg_C3, 线程号为 T32..T63.
    // warp 2: 第 32..39 行用 reg_C0,reg_C1, 第 40..47 行用 reg_C2,reg_C3, 线程号为 T64..T95.
    // warp 3: 第 48..55 行用 reg_C0,reg_C1, 第 56..63 行用 reg_C2,reg_C3, 线程号为 T96..T127.
    // T1 的 reg_A0 低 16 位保存 A[0][2]=3, 高 16 位保存 A[0][3]=4.
    // A 的寄存器映射 (warp 0), 每格从低位到高位存 2 个连续的 FP16, 列号依次递增.
    // 行号 |    0..1   |    2..3   |    4..5   |    6..7   |    8..9   |   10..11  |   12..13  |   14..15
    //    0 | T00.reg_A0 | T01.reg_A0 | T02.reg_A0 | T03.reg_A0 | T00.reg_A2 | T01.reg_A2 | T02.reg_A2 | T03.reg_A2
    //    1 | T04.reg_A0 | T05.reg_A0 | T06.reg_A0 | T07.reg_A0 | T04.reg_A2 | T05.reg_A2 | T06.reg_A2 | T07.reg_A2
    //    2 | T08.reg_A0 | T09.reg_A0 | T10.reg_A0 | T11.reg_A0 | T08.reg_A2 | T09.reg_A2 | T10.reg_A2 | T11.reg_A2
    //    3 | T12.reg_A0 | T13.reg_A0 | T14.reg_A0 | T15.reg_A0 | T12.reg_A2 | T13.reg_A2 | T14.reg_A2 | T15.reg_A2
    //    4 | T16.reg_A0 | T17.reg_A0 | T18.reg_A0 | T19.reg_A0 | T16.reg_A2 | T17.reg_A2 | T18.reg_A2 | T19.reg_A2
    //    5 | T20.reg_A0 | T21.reg_A0 | T22.reg_A0 | T23.reg_A0 | T20.reg_A2 | T21.reg_A2 | T22.reg_A2 | T23.reg_A2
    //    6 | T24.reg_A0 | T25.reg_A0 | T26.reg_A0 | T27.reg_A0 | T24.reg_A2 | T25.reg_A2 | T26.reg_A2 | T27.reg_A2
    //    7 | T28.reg_A0 | T29.reg_A0 | T30.reg_A0 | T31.reg_A0 | T28.reg_A2 | T29.reg_A2 | T30.reg_A2 | T31.reg_A2
    //    8 | T00.reg_A1 | T01.reg_A1 | T02.reg_A1 | T03.reg_A1 | T00.reg_A3 | T01.reg_A3 | T02.reg_A3 | T03.reg_A3
    //    9 | T04.reg_A1 | T05.reg_A1 | T06.reg_A1 | T07.reg_A1 | T04.reg_A3 | T05.reg_A3 | T06.reg_A3 | T07.reg_A3
    //   10 | T08.reg_A1 | T09.reg_A1 | T10.reg_A1 | T11.reg_A1 | T08.reg_A3 | T09.reg_A3 | T10.reg_A3 | T11.reg_A3
    //   11 | T12.reg_A1 | T13.reg_A1 | T14.reg_A1 | T15.reg_A1 | T12.reg_A3 | T13.reg_A3 | T14.reg_A3 | T15.reg_A3
    //   12 | T16.reg_A1 | T17.reg_A1 | T18.reg_A1 | T19.reg_A1 | T16.reg_A3 | T17.reg_A3 | T18.reg_A3 | T19.reg_A3
    //   13 | T20.reg_A1 | T21.reg_A1 | T22.reg_A1 | T23.reg_A1 | T20.reg_A3 | T21.reg_A3 | T22.reg_A3 | T23.reg_A3
    //   14 | T24.reg_A1 | T25.reg_A1 | T26.reg_A1 | T27.reg_A1 | T24.reg_A3 | T25.reg_A3 | T26.reg_A3 | T27.reg_A3
    //   15 | T28.reg_A1 | T29.reg_A1 | T30.reg_A1 | T31.reg_A1 | T28.reg_A3 | T29.reg_A3 | T30.reg_A3 | T31.reg_A3
    // warp 1,2,3 的行号分别加 16,32,48, 线程号分别加 32,64,96.
    int r = (threadIdx.x / 32) * 16 + (threadIdx.x % 32) / 4;
    int k = (threadIdx.x % 4) * 2;
    unsigned reg_A0 = pack_A(input_A, r, k);
    unsigned reg_A1 = pack_A(input_A, r + 8, k);
    unsigned reg_A2 = pack_A(input_A, r, k + 8);
    unsigned reg_A3 = pack_A(input_A, r + 8, k + 8);
    // 空 asm 用 "+f" 约束编译器先初始化 reg_C0..reg_C3, 本例每个累加器的初值为 1.
    WGMMA_FENCE_ACCUMULATORS(reg_C0, reg_C1, reg_C2, reg_C3);
    // 4 个 warp 共同执行 wgmma.fence, 将 A 的打包和累加器初始化排在 WGMMA 访问之前.
    WGMMA_FENCE();
    WGMMA_M64N8K16_F32_RS(reg_C0, reg_C1, reg_C2, reg_C3, reg_A0, reg_A1, reg_A2, reg_A3, desc_B);

    // 将异步 MMA 提交为一组, wait_group(0) 等待该组完成后才能读取 reg_C0..reg_C3.
    WGMMA_COMMIT_GROUP();
    WGMMA_WAIT_GROUP(0);
    WGMMA_FENCE_ACCUMULATORS(reg_C0, reg_C1, reg_C2, reg_C3);
    // 例如线程 0 的 reg_C0 对应 D[0][0], reg_C1 对应 D[0][1], reg_C2 和 reg_C3 对应 D[8][0] 和 D[8][1].
    int st_gmem_D_r = r;
    int st_gmem_D_c = (threadIdx.x % 4) * 2;
    out[st_gmem_D_r * 8 + st_gmem_D_c] = reg_C0;
    out[st_gmem_D_r * 8 + st_gmem_D_c + 1] = reg_C1;
    out[(st_gmem_D_r + 8) * 8 + st_gmem_D_c] = reg_C2;
    out[(st_gmem_D_r + 8) * 8 + st_gmem_D_c + 1] = reg_C3;
}

int main() {
    float *device = nullptr, host[64 * 8]{};
    __half host_A[64 * 16], host_B[16 * 8];
    // 固定种子使 RS 和 SS 使用相同的行优先输入, 此时 D 的 512 个期望值互不相同.
    // 8..15 左移 0..4 位只需 4 位有效数字, FP16 可精确表示.
    std::mt19937 gen(4);
    auto next_value = [&]() {
        unsigned x = gen();
        return __float2half(float((8 + x % 8) << ((x / 8) % 5)));
    };
    for (auto& a : host_A) a = next_value();
    for (auto& b : host_B) b = next_value();
    __half *device_A = nullptr, *device_B = nullptr;
    CUDA_CHECK(cudaMalloc(&device_A, sizeof(host_A)));
    CUDA_CHECK(cudaMalloc(&device_B, sizeof(host_B)));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemcpy(device_A, host_A, sizeof(host_A), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_B, host_B, sizeof(host_B), cudaMemcpyHostToDevice));

    wgmma_rs_kernel<<<1, 128>>>(device_A, device_B, 1.f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    // CPU 直接按行优先坐标计算 D = A*B+C. 点积加 1 不超过 16*240*240+1, 可用 FP32 精确比较.
    verify::check_indices(64, 8, [&](int r, int c) {
        float expected = 1.f;
        for (int k = 0; k < 16; ++k) {
            expected += __half2float(host_A[r * 16 + k]) * __half2float(host_B[k * 8 + c]);
        }
        return host[r * 8 + c] == expected;
    });

    CUDA_CHECK(cudaFree(device_A));
    CUDA_CHECK(cudaFree(device_B));
    CUDA_CHECK(cudaFree(device));
}
