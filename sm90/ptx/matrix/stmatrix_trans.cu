/* demo-meta
{
  "id": "sm90.ptx.matrix.stmatrix_trans",
  "title": "stmatrix transpose",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_90",
  "learned": true,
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

// stmatrix.sync.aligned.xN.trans.m8n8.shared.b16 [addr], {R...} 从整个 warp 的寄存器向 SMem 写入矩阵.
// .sync.aligned 要求整个 warp 的线程共同执行该指令. .m8n8 指定 8x8 形状, .b16 指定每元素 16 位.
// .x1, .x2, .x4 分别写入 1, 2, 4 个矩阵, 每个 lane 为每个矩阵提供 1 个 32 位寄存器.
// addr 是 16 字节对齐的 shared 行起始字节地址.
// lane 0~7 提供第 0 个矩阵的各行起始地址, lane 8~15 提供第 1 个矩阵,
// lane 16~23 提供第 2 个矩阵, lane 24~31 提供第 3 个矩阵.
// .x1 和 .x2 只使用对应的前 8 和 16 个地址, 每个矩阵的数据由全部 32 个 lane 提供.
// .trans 按转置布局写入, 每组 4 个连续 lane 为目标矩阵的一整列提供 8 个元素.
// 目标列号 col = lane / 4, 低 16 位写入 row = 2 * (lane % 4), 高 16 位写入 row + 1.
// "r" 为 32 位输入地址或 32 位输入寄存器 (两个 packed b16). 每个数据寄存器对应一个矩阵.
#define STMATRIX_X1_T(addr, R) asm volatile("stmatrix.sync.aligned.x1.trans.m8n8.shared.b16 [%0], {%1};" ::"r"(addr), "r"(R) : "memory")
#define STMATRIX_X2_T(addr, R0, R1) \
    asm volatile("stmatrix.sync.aligned.x2.trans.m8n8.shared.b16 [%0], {%1,%2};" ::"r"(addr), "r"(R0), "r"(R1) : "memory")
#define STMATRIX_X4_T(addr, R0, R1, R2, R3) \
    asm volatile("stmatrix.sync.aligned.x4.trans.m8n8.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(R0), "r"(R1), "r"(R2), "r"(R3) : "memory")

__global__ void stmatrix_trans_kernel(const unsigned* in, unsigned short* out) {
    // 四个 8x8 矩阵, 每行 8 个 16 位元素, 共 16 字节, 满足 stmatrix 的行地址对齐要求.
    __shared__ __align__(16) unsigned short s[4][8][8];
    unsigned lane = threadIdx.x;
    // 每 8 个 lane 为一个矩阵提供 8 行的起始地址, 每行从第 0 列开始.
    unsigned st_smem_A_batch = lane / 8;
    unsigned st_smem_A_r = lane % 8;
    unsigned st_smem_A_c = 0;
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(&s[st_smem_A_batch][st_smem_A_r][st_smem_A_c]));
    unsigned v[4];
    // 每个 lane 从 GMem 读取四个 packed 寄存器. v[m] 的低/高 16 位为 1000 * m + 2 * lane 和 1000 * m + 2 * lane + 1.
    for (unsigned i = 0; i < 4; ++i) v[i] = in[i * 32 + lane];
    // lane 0 的 v[0] = 0x00010000, 将 0 和 1 写入 s[0][0][0] 和 s[0][1][0].
    // lane 31 的 v[0] = 0x003f003e, 将 62 和 63 写入 s[0][6][7] 和 s[0][7][7].
    // 行地址与数据片段各有自己的 lane 映射. 例如 .x4 时 lane 31 提供 s[3][7][0] 的行地址.
    // 指令使用的输入寄存器布局 (Tn 表示 lane n, .l/.h 分别表示 32 位寄存器的低/高 16 位).
    // .x1 只读取 v[0], .x2 读取 v[0], v[1], .x4 读取 v[0], v[1], v[2], v[3].
    // 下表的行列均为目标 s[m][row][col] 的坐标, 左侧为输入寄存器布局, 右侧为写入的元素值.
    //
    // s[0] (v[0] 的低/高 16 位写入同列相邻两行):
    // row |     0          1          2          3          4          5          6          7     |    0    1    2    3    4    5    6    7
    //   0 | T0:v[0].l  T4:v[0].l  T8:v[0].l  T12:v[0].l T16:v[0].l T20:v[0].l T24:v[0].l T28:v[0].l|    0    8   16   24   32   40   48   56
    //   1 | T0:v[0].h  T4:v[0].h  T8:v[0].h  T12:v[0].h T16:v[0].h T20:v[0].h T24:v[0].h T28:v[0].h|    1    9   17   25   33   41   49   57
    //   2 | T1:v[0].l  T5:v[0].l  T9:v[0].l  T13:v[0].l T17:v[0].l T21:v[0].l T25:v[0].l T29:v[0].l|    2   10   18   26   34   42   50   58
    //   3 | T1:v[0].h  T5:v[0].h  T9:v[0].h  T13:v[0].h T17:v[0].h T21:v[0].h T25:v[0].h T29:v[0].h|    3   11   19   27   35   43   51   59
    //   4 | T2:v[0].l  T6:v[0].l  T10:v[0].l T14:v[0].l T18:v[0].l T22:v[0].l T26:v[0].l T30:v[0].l|    4   12   20   28   36   44   52   60
    //   5 | T2:v[0].h  T6:v[0].h  T10:v[0].h T14:v[0].h T18:v[0].h T22:v[0].h T26:v[0].h T30:v[0].h|    5   13   21   29   37   45   53   61
    //   6 | T3:v[0].l  T7:v[0].l  T11:v[0].l T15:v[0].l T19:v[0].l T23:v[0].l T27:v[0].l T31:v[0].l|    6   14   22   30   38   46   54   62
    //   7 | T3:v[0].h  T7:v[0].h  T11:v[0].h T15:v[0].h T19:v[0].h T23:v[0].h T27:v[0].h T31:v[0].h|    7   15   23   31   39   47   55   63
    //
    // s[1] (v[1] 的低/高 16 位写入同列相邻两行):
    // row |     0          1          2          3          4          5          6          7     |    0    1    2    3    4    5    6    7
    //   0 | T0:v[1].l  T4:v[1].l  T8:v[1].l  T12:v[1].l T16:v[1].l T20:v[1].l T24:v[1].l T28:v[1].l| 1000 1008 1016 1024 1032 1040 1048 1056
    //   1 | T0:v[1].h  T4:v[1].h  T8:v[1].h  T12:v[1].h T16:v[1].h T20:v[1].h T24:v[1].h T28:v[1].h| 1001 1009 1017 1025 1033 1041 1049 1057
    //   2 | T1:v[1].l  T5:v[1].l  T9:v[1].l  T13:v[1].l T17:v[1].l T21:v[1].l T25:v[1].l T29:v[1].l| 1002 1010 1018 1026 1034 1042 1050 1058
    //   3 | T1:v[1].h  T5:v[1].h  T9:v[1].h  T13:v[1].h T17:v[1].h T21:v[1].h T25:v[1].h T29:v[1].h| 1003 1011 1019 1027 1035 1043 1051 1059
    //   4 | T2:v[1].l  T6:v[1].l  T10:v[1].l T14:v[1].l T18:v[1].l T22:v[1].l T26:v[1].l T30:v[1].l| 1004 1012 1020 1028 1036 1044 1052 1060
    //   5 | T2:v[1].h  T6:v[1].h  T10:v[1].h T14:v[1].h T18:v[1].h T22:v[1].h T26:v[1].h T30:v[1].h| 1005 1013 1021 1029 1037 1045 1053 1061
    //   6 | T3:v[1].l  T7:v[1].l  T11:v[1].l T15:v[1].l T19:v[1].l T23:v[1].l T27:v[1].l T31:v[1].l| 1006 1014 1022 1030 1038 1046 1054 1062
    //   7 | T3:v[1].h  T7:v[1].h  T11:v[1].h T15:v[1].h T19:v[1].h T23:v[1].h T27:v[1].h T31:v[1].h| 1007 1015 1023 1031 1039 1047 1055 1063
    //
    // s[2] (v[2] 的低/高 16 位写入同列相邻两行):
    // row |     0          1          2          3          4          5          6          7     |    0    1    2    3    4    5    6    7
    //   0 | T0:v[2].l  T4:v[2].l  T8:v[2].l  T12:v[2].l T16:v[2].l T20:v[2].l T24:v[2].l T28:v[2].l| 2000 2008 2016 2024 2032 2040 2048 2056
    //   1 | T0:v[2].h  T4:v[2].h  T8:v[2].h  T12:v[2].h T16:v[2].h T20:v[2].h T24:v[2].h T28:v[2].h| 2001 2009 2017 2025 2033 2041 2049 2057
    //   2 | T1:v[2].l  T5:v[2].l  T9:v[2].l  T13:v[2].l T17:v[2].l T21:v[2].l T25:v[2].l T29:v[2].l| 2002 2010 2018 2026 2034 2042 2050 2058
    //   3 | T1:v[2].h  T5:v[2].h  T9:v[2].h  T13:v[2].h T17:v[2].h T21:v[2].h T25:v[2].h T29:v[2].h| 2003 2011 2019 2027 2035 2043 2051 2059
    //   4 | T2:v[2].l  T6:v[2].l  T10:v[2].l T14:v[2].l T18:v[2].l T22:v[2].l T26:v[2].l T30:v[2].l| 2004 2012 2020 2028 2036 2044 2052 2060
    //   5 | T2:v[2].h  T6:v[2].h  T10:v[2].h T14:v[2].h T18:v[2].h T22:v[2].h T26:v[2].h T30:v[2].h| 2005 2013 2021 2029 2037 2045 2053 2061
    //   6 | T3:v[2].l  T7:v[2].l  T11:v[2].l T15:v[2].l T19:v[2].l T23:v[2].l T27:v[2].l T31:v[2].l| 2006 2014 2022 2030 2038 2046 2054 2062
    //   7 | T3:v[2].h  T7:v[2].h  T11:v[2].h T15:v[2].h T19:v[2].h T23:v[2].h T27:v[2].h T31:v[2].h| 2007 2015 2023 2031 2039 2047 2055 2063
    //
    // s[3] (v[3] 的低/高 16 位写入同列相邻两行):
    // row |     0          1          2          3          4          5          6          7     |    0    1    2    3    4    5    6    7
    //   0 | T0:v[3].l  T4:v[3].l  T8:v[3].l  T12:v[3].l T16:v[3].l T20:v[3].l T24:v[3].l T28:v[3].l| 3000 3008 3016 3024 3032 3040 3048 3056
    //   1 | T0:v[3].h  T4:v[3].h  T8:v[3].h  T12:v[3].h T16:v[3].h T20:v[3].h T24:v[3].h T28:v[3].h| 3001 3009 3017 3025 3033 3041 3049 3057
    //   2 | T1:v[3].l  T5:v[3].l  T9:v[3].l  T13:v[3].l T17:v[3].l T21:v[3].l T25:v[3].l T29:v[3].l| 3002 3010 3018 3026 3034 3042 3050 3058
    //   3 | T1:v[3].h  T5:v[3].h  T9:v[3].h  T13:v[3].h T17:v[3].h T21:v[3].h T25:v[3].h T29:v[3].h| 3003 3011 3019 3027 3035 3043 3051 3059
    //   4 | T2:v[3].l  T6:v[3].l  T10:v[3].l T14:v[3].l T18:v[3].l T22:v[3].l T26:v[3].l T30:v[3].l| 3004 3012 3020 3028 3036 3044 3052 3060
    //   5 | T2:v[3].h  T6:v[3].h  T10:v[3].h T14:v[3].h T18:v[3].h T22:v[3].h T26:v[3].h T30:v[3].h| 3005 3013 3021 3029 3037 3045 3053 3061
    //   6 | T3:v[3].l  T7:v[3].l  T11:v[3].l T15:v[3].l T19:v[3].l T23:v[3].l T27:v[3].l T31:v[3].l| 3006 3014 3022 3030 3038 3046 3054 3062
    //   7 | T3:v[3].h  T7:v[3].h  T11:v[3].h T15:v[3].h T19:v[3].h T23:v[3].h T27:v[3].h T31:v[3].h| 3007 3015 3023 3031 3039 3047 3055 3063
    // 每次 stmatrix 后同步, 再把写好的矩阵读回 GMem. 复用 shared 前再次同步, 等待所有 lane 读完.
    // .x1, .x2, .x4 的结果分别写入 out[0..63], out[64..191], out[192..447], 供 Host 逐元素验证.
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
    unsigned host_in[128];
    for (int i = 0; i < 128; ++i) host_in[i] = (i / 32 * 1000 + i % 32 * 2) | ((i / 32 * 1000 + i % 32 * 2 + 1) << 16);
    unsigned* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    stmatrix_trans_kernel<<<1, 32>>>(device_in, device);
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
    CUDA_CHECK(cudaFree(device_in));
}
