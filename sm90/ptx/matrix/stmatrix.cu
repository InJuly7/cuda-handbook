/* demo-meta
{
  "id": "sm90.ptx.matrix.stmatrix",
  "title": "stmatrix",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_90",
  "learned": true,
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

// stmatrix.sync.aligned.xN.m8n8.shared.b16 [addr], {R...} 从整个 warp 的寄存器向 SMem 写入矩阵.
// .sync.aligned 要求整个 warp 的线程共同执行该指令. .m8n8 指定 8x8 形状, .b16 指定每元素 16 位.
// .x1, .x2, .x4 分别写入 1, 2, 4 个矩阵, 每个 lane 为每个矩阵提供 1 个 32 位寄存器.
// addr 是 16 字节对齐的 shared 行起始字节地址.
// lane 0~7 提供第 0 个矩阵的各行起始地址, lane 8~15 提供第 1 个矩阵,
// lane 16~23 提供第 2 个矩阵, lane 24~31 提供第 3 个矩阵.
// .x1 和 .x2 只使用对应的前 8 和 16 个地址, 每个矩阵的数据由全部 32 个 lane 提供.
// 每组 4 个连续 lane 为目标矩阵的一整行提供 8 个元素.
// 目标行号 row = lane / 4, 低 16 位写入 col = 2 * (lane % 4), 高 16 位写入 col + 1.
// "r" 为 32 位输入地址或 32 位输入寄存器 (两个 packed b16). 每个数据寄存器对应一个矩阵.
#define STMATRIX_X1(addr, R) asm volatile("stmatrix.sync.aligned.x1.m8n8.shared.b16 [%0], {%1};" ::"r"(addr), "r"(R) : "memory")
#define STMATRIX_X2(addr, R0, R1) asm volatile("stmatrix.sync.aligned.x2.m8n8.shared.b16 [%0], {%1,%2};" ::"r"(addr), "r"(R0), "r"(R1) : "memory")
#define STMATRIX_X4(addr, R0, R1, R2, R3) \
    asm volatile("stmatrix.sync.aligned.x4.m8n8.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(R0), "r"(R1), "r"(R2), "r"(R3) : "memory")

__global__ void stmatrix_kernel(const unsigned* in, unsigned short* out) {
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
    // lane 0 的 v[0] = 0x00010000, 将 0 和 1 写入 s[0][0][0] 和 s[0][0][1].
    // lane 31 的 v[0] = 0x003f003e, 将 62 和 63 写入 s[0][7][6] 和 s[0][7][7].
    // 行地址与数据片段各有自己的 lane 映射.
    // 例如 .x4 时 lane 31 提供 s[3][7][0] 的行地址.
    // 指令使用的输入寄存器布局 (Tn 表示 lane n, .l/.h 分别表示 32 位寄存器的低/高 16 位).
    // .x1 只读取 v[0], .x2 读取 v[0], v[1], .x4 读取 v[0], v[1], v[2], v[3].
    // 下表的行列均为目标 s[m][row][col] 的坐标, 左侧为输入寄存器布局, 右侧为写入的元素值.
    //
    // s[0] (v[0] 的低/高 16 位写入同行相邻两列):
    // row |          0,1                    2,3                    4,5                    6,7          |    0    1    2    3    4    5    6    7
    //   0 |   T0:{v[0].l,v[0].h}     T1:{v[0].l,v[0].h}     T2:{v[0].l,v[0].h}     T3:{v[0].l,v[0].h}  |    0    1    2    3    4    5    6    7
    //   1 |   T4:{v[0].l,v[0].h}     T5:{v[0].l,v[0].h}     T6:{v[0].l,v[0].h}     T7:{v[0].l,v[0].h}  |    8    9   10   11   12   13   14   15
    //   2 |   T8:{v[0].l,v[0].h}     T9:{v[0].l,v[0].h}    T10:{v[0].l,v[0].h}    T11:{v[0].l,v[0].h}  |   16   17   18   19   20   21   22   23
    //   3 |  T12:{v[0].l,v[0].h}    T13:{v[0].l,v[0].h}    T14:{v[0].l,v[0].h}    T15:{v[0].l,v[0].h}  |   24   25   26   27   28   29   30   31
    //   4 |  T16:{v[0].l,v[0].h}    T17:{v[0].l,v[0].h}    T18:{v[0].l,v[0].h}    T19:{v[0].l,v[0].h}  |   32   33   34   35   36   37   38   39
    //   5 |  T20:{v[0].l,v[0].h}    T21:{v[0].l,v[0].h}    T22:{v[0].l,v[0].h}    T23:{v[0].l,v[0].h}  |   40   41   42   43   44   45   46   47
    //   6 |  T24:{v[0].l,v[0].h}    T25:{v[0].l,v[0].h}    T26:{v[0].l,v[0].h}    T27:{v[0].l,v[0].h}  |   48   49   50   51   52   53   54   55
    //   7 |  T28:{v[0].l,v[0].h}    T29:{v[0].l,v[0].h}    T30:{v[0].l,v[0].h}    T31:{v[0].l,v[0].h}  |   56   57   58   59   60   61   62   63
    //
    // s[1] (v[1] 的低/高 16 位写入同行相邻两列):
    // row |          0,1                    2,3                    4,5                    6,7          |    0    1    2    3    4    5    6    7
    //   0 |   T0:{v[1].l,v[1].h}     T1:{v[1].l,v[1].h}     T2:{v[1].l,v[1].h}     T3:{v[1].l,v[1].h}  | 1000 1001 1002 1003 1004 1005 1006 1007
    //   1 |   T4:{v[1].l,v[1].h}     T5:{v[1].l,v[1].h}     T6:{v[1].l,v[1].h}     T7:{v[1].l,v[1].h}  | 1008 1009 1010 1011 1012 1013 1014 1015
    //   2 |   T8:{v[1].l,v[1].h}     T9:{v[1].l,v[1].h}    T10:{v[1].l,v[1].h}    T11:{v[1].l,v[1].h}  | 1016 1017 1018 1019 1020 1021 1022 1023
    //   3 |  T12:{v[1].l,v[1].h}    T13:{v[1].l,v[1].h}    T14:{v[1].l,v[1].h}    T15:{v[1].l,v[1].h}  | 1024 1025 1026 1027 1028 1029 1030 1031
    //   4 |  T16:{v[1].l,v[1].h}    T17:{v[1].l,v[1].h}    T18:{v[1].l,v[1].h}    T19:{v[1].l,v[1].h}  | 1032 1033 1034 1035 1036 1037 1038 1039
    //   5 |  T20:{v[1].l,v[1].h}    T21:{v[1].l,v[1].h}    T22:{v[1].l,v[1].h}    T23:{v[1].l,v[1].h}  | 1040 1041 1042 1043 1044 1045 1046 1047
    //   6 |  T24:{v[1].l,v[1].h}    T25:{v[1].l,v[1].h}    T26:{v[1].l,v[1].h}    T27:{v[1].l,v[1].h}  | 1048 1049 1050 1051 1052 1053 1054 1055
    //   7 |  T28:{v[1].l,v[1].h}    T29:{v[1].l,v[1].h}    T30:{v[1].l,v[1].h}    T31:{v[1].l,v[1].h}  | 1056 1057 1058 1059 1060 1061 1062 1063
    //
    // s[2] (v[2] 的低/高 16 位写入同行相邻两列):
    // row |          0,1                    2,3                    4,5                    6,7          |    0    1    2    3    4    5    6    7
    //   0 |   T0:{v[2].l,v[2].h}     T1:{v[2].l,v[2].h}     T2:{v[2].l,v[2].h}     T3:{v[2].l,v[2].h}  | 2000 2001 2002 2003 2004 2005 2006 2007
    //   1 |   T4:{v[2].l,v[2].h}     T5:{v[2].l,v[2].h}     T6:{v[2].l,v[2].h}     T7:{v[2].l,v[2].h}  | 2008 2009 2010 2011 2012 2013 2014 2015
    //   2 |   T8:{v[2].l,v[2].h}     T9:{v[2].l,v[2].h}    T10:{v[2].l,v[2].h}    T11:{v[2].l,v[2].h}  | 2016 2017 2018 2019 2020 2021 2022 2023
    //   3 |  T12:{v[2].l,v[2].h}    T13:{v[2].l,v[2].h}    T14:{v[2].l,v[2].h}    T15:{v[2].l,v[2].h}  | 2024 2025 2026 2027 2028 2029 2030 2031
    //   4 |  T16:{v[2].l,v[2].h}    T17:{v[2].l,v[2].h}    T18:{v[2].l,v[2].h}    T19:{v[2].l,v[2].h}  | 2032 2033 2034 2035 2036 2037 2038 2039
    //   5 |  T20:{v[2].l,v[2].h}    T21:{v[2].l,v[2].h}    T22:{v[2].l,v[2].h}    T23:{v[2].l,v[2].h}  | 2040 2041 2042 2043 2044 2045 2046 2047
    //   6 |  T24:{v[2].l,v[2].h}    T25:{v[2].l,v[2].h}    T26:{v[2].l,v[2].h}    T27:{v[2].l,v[2].h}  | 2048 2049 2050 2051 2052 2053 2054 2055
    //   7 |  T28:{v[2].l,v[2].h}    T29:{v[2].l,v[2].h}    T30:{v[2].l,v[2].h}    T31:{v[2].l,v[2].h}  | 2056 2057 2058 2059 2060 2061 2062 2063
    //
    // s[3] (v[3] 的低/高 16 位写入同行相邻两列):
    // row |          0,1                    2,3                    4,5                    6,7          |    0    1    2    3    4    5    6    7
    //   0 |   T0:{v[3].l,v[3].h}     T1:{v[3].l,v[3].h}     T2:{v[3].l,v[3].h}     T3:{v[3].l,v[3].h}  | 3000 3001 3002 3003 3004 3005 3006 3007
    //   1 |   T4:{v[3].l,v[3].h}     T5:{v[3].l,v[3].h}     T6:{v[3].l,v[3].h}     T7:{v[3].l,v[3].h}  | 3008 3009 3010 3011 3012 3013 3014 3015
    //   2 |   T8:{v[3].l,v[3].h}     T9:{v[3].l,v[3].h}    T10:{v[3].l,v[3].h}    T11:{v[3].l,v[3].h}  | 3016 3017 3018 3019 3020 3021 3022 3023
    //   3 |  T12:{v[3].l,v[3].h}    T13:{v[3].l,v[3].h}    T14:{v[3].l,v[3].h}    T15:{v[3].l,v[3].h}  | 3024 3025 3026 3027 3028 3029 3030 3031
    //   4 |  T16:{v[3].l,v[3].h}    T17:{v[3].l,v[3].h}    T18:{v[3].l,v[3].h}    T19:{v[3].l,v[3].h}  | 3032 3033 3034 3035 3036 3037 3038 3039
    //   5 |  T20:{v[3].l,v[3].h}    T21:{v[3].l,v[3].h}    T22:{v[3].l,v[3].h}    T23:{v[3].l,v[3].h}  | 3040 3041 3042 3043 3044 3045 3046 3047
    //   6 |  T24:{v[3].l,v[3].h}    T25:{v[3].l,v[3].h}    T26:{v[3].l,v[3].h}    T27:{v[3].l,v[3].h}  | 3048 3049 3050 3051 3052 3053 3054 3055
    //   7 |  T28:{v[3].l,v[3].h}    T29:{v[3].l,v[3].h}    T30:{v[3].l,v[3].h}    T31:{v[3].l,v[3].h}  | 3056 3057 3058 3059 3060 3061 3062 3063
    // 每次 stmatrix 后同步, 再把写好的矩阵读回 GMem. 复用 shared 前再次同步, 等待所有 lane 读完.
    // .x1, .x2, .x4 的结果分别写入 out[0..63], out[64..191], out[192..447], 供 Host 逐元素验证.
    STMATRIX_X1(address, v[0]);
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
