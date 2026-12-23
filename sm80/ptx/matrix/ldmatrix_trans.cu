/* demo-meta
{
  "id": "sm80.ptx.matrix.ldmatrix_trans",
  "title": "ldmatrix transpose",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "ldmatrix.trans"
  ],
  "variants": [
    "ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16",
    "ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16",
    "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16"
  ],
  "knowledge_points": [
    "Warp collectively loads 8x8 b16 matrices into packed registers; x1, x2 and x4 select matrix count. Transpose exchanges row and column."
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

// ldmatrix.sync.aligned.xN.trans.m8n8.shared.b16 {R...}, [addr] 从 SMem 向整个 warp 的寄存器加载转置布局的矩阵.
// .sync.aligned 要求整个 warp 的线程共同执行该指令. .m8n8 指定 8x8 形状, .b16 指定每元素 16 位.
// .x1, .x2, .x4 分别加载 1, 2, 4 个矩阵, 每个 lane 为每个矩阵接收 1 个 32 位寄存器.
// addr 是 shared 字节地址.
// lane 0~7 提供第 0 个矩阵的各行起始地址, lane 8~15 提供第 1 个矩阵,
// lane 16~23 提供第 2 个矩阵, lane 24~31 提供第 3 个矩阵.
// x1 和 x2 只使用对应的前 8 和 16 个地址.
// .trans 按转置布局分配寄存器, 可将转置布局的寄存器片段作为后续矩阵乘法的操作数.
// 每组 4 个连续 lane 共同接收原矩阵的一整列 (8 个元素), 每个 lane 接收其中相邻两行的 16 位数据.
// 原矩阵的列号 col = lane / 4, 第一行的行号 row = 2 * (lane % 4), 第二行的行号为 row + 1.
// 第一行的元素放入寄存器低 16 位, 第二行的元素放入高 16 位.
// "=r" 为 32 位输出寄存器 (两个 packed b16), "r" 为 32 位输入地址. 每个输出寄存器对应一个矩阵.
#define LDMATRIX_X1_T(R, addr) asm volatile("ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16 {%0}, [%1];" : "=r"(R) : "r"(addr) : "memory")
#define LDMATRIX_X2_T(R0, R1, addr) \
    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0,%1}, [%2];" : "=r"(R0), "=r"(R1) : "r"(addr) : "memory")
#define LDMATRIX_X4_T(R0, R1, R2, R3, addr)                                            \
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];" \
                 : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3)                              \
                 : "r"(addr)                                                           \
                 : "memory")

__global__ void ldmatrix_trans_kernel(const unsigned short* in, unsigned* out) {
    // 四个 8x8 矩阵, 每行 8 个 16 位元素, 共 16 字节, 满足 ldmatrix 的行地址对齐要求.
    __shared__ __align__(16) unsigned short tile[4][8][8];
    unsigned lane = threadIdx.x;
    // 32 个 lane 协作按列初始化 4 * 8 * 8 个元素, 数值从 1 到 256 连续递增.
    // tile[0] 第一列是 1~8, 第二列是 9~16, tile[1] 从 65 开始.
    for (int i = lane; i < 256; i += 32) {
        int st_smem_tile_matrix = i / 64;
        int st_smem_tile_r = i % 8;
        int st_smem_tile_c = (i / 8) % 8;
        tile[st_smem_tile_matrix][st_smem_tile_r][st_smem_tile_c] = in[i];
    }
    __syncwarp();
    // 与普通 ldmatrix 一样, 每 8 个 lane 为一个矩阵提供 8 行的起始地址, 每行从第 0 列开始.
    int ld_smem_tile_matrix = lane / 8;
    int ld_smem_tile_r = lane % 8;
    int ld_smem_tile_c = 0;
    unsigned ld_smem_tile = static_cast<unsigned>(__cvta_generic_to_shared(&tile[ld_smem_tile_matrix][ld_smem_tile_r][ld_smem_tile_c]));
    unsigned a, b, c, d;
    // lane 0 获得 tile[0][0][0] 和 tile[0][1][0].
    // 低 16 位为 1, 高 16 位为 2, 寄存器 a = 0x00020001.
    // lane 31 获得 tile[0][6][7] 和 tile[0][7][7].
    // 低 16 位为 63, 高 16 位为 64, 寄存器 a = 0x0040003f.
    LDMATRIX_X1_T(a, ld_smem_tile);
    out[lane] = a;
    LDMATRIX_X2_T(a, b, ld_smem_tile);
    out[32 + lane] = a;
    out[64 + lane] = b;
    LDMATRIX_X4_T(a, b, c, d, ld_smem_tile);
    // 指令执行后的寄存器布局 (Tn 表示 lane n, .l/.h 分别表示 32 位寄存器的低/高 16 位).
    // .x1 只产生 a, .x2 产生 a, b, .x4 产生 a, b, c, d. 每个寄存器对应一个独立的 8x8 矩阵.
    // 下表的行列均为原 tile[matrix][row][col] 的坐标, 左侧为寄存器布局, 右侧为同一行的元素值.
    //
    // tile[0] (列内相邻两行打包到同一个寄存器 a):
    // row |      0           1           2           3           4           5           6           7       |   0   1   2   3   4   5   6   7
    //   0 | T0:a.l      T4:a.l      T8:a.l      T12:a.l     T16:a.l     T20:a.l     T24:a.l     T28:a.l      |   1   9  17  25  33  41  49  57
    //   1 | T0:a.h      T4:a.h      T8:a.h      T12:a.h     T16:a.h     T20:a.h     T24:a.h     T28:a.h      |   2  10  18  26  34  42  50  58
    //   2 | T1:a.l      T5:a.l      T9:a.l      T13:a.l     T17:a.l     T21:a.l     T25:a.l     T29:a.l      |   3  11  19  27  35  43  51  59
    //   3 | T1:a.h      T5:a.h      T9:a.h      T13:a.h     T17:a.h     T21:a.h     T25:a.h     T29:a.h      |   4  12  20  28  36  44  52  60
    //   4 | T2:a.l      T6:a.l      T10:a.l     T14:a.l     T18:a.l     T22:a.l     T26:a.l     T30:a.l      |   5  13  21  29  37  45  53  61
    //   5 | T2:a.h      T6:a.h      T10:a.h     T14:a.h     T18:a.h     T22:a.h     T26:a.h     T30:a.h      |   6  14  22  30  38  46  54  62
    //   6 | T3:a.l      T7:a.l      T11:a.l     T15:a.l     T19:a.l     T23:a.l     T27:a.l     T31:a.l      |   7  15  23  31  39  47  55  63
    //   7 | T3:a.h      T7:a.h      T11:a.h     T15:a.h     T19:a.h     T23:a.h     T27:a.h     T31:a.h      |   8  16  24  32  40  48  56  64
    //
    // tile[1] (列内相邻两行打包到同一个寄存器 b):
    // row |      0           1           2           3           4           5           6           7       |   0   1   2   3   4   5   6   7
    //   0 | T0:b.l      T4:b.l      T8:b.l      T12:b.l     T16:b.l     T20:b.l     T24:b.l     T28:b.l      |  65  73  81  89  97 105 113 121
    //   1 | T0:b.h      T4:b.h      T8:b.h      T12:b.h     T16:b.h     T20:b.h     T24:b.h     T28:b.h      |  66  74  82  90  98 106 114 122
    //   2 | T1:b.l      T5:b.l      T9:b.l      T13:b.l     T17:b.l     T21:b.l     T25:b.l     T29:b.l      |  67  75  83  91  99 107 115 123
    //   3 | T1:b.h      T5:b.h      T9:b.h      T13:b.h     T17:b.h     T21:b.h     T25:b.h     T29:b.h      |  68  76  84  92 100 108 116 124
    //   4 | T2:b.l      T6:b.l      T10:b.l     T14:b.l     T18:b.l     T22:b.l     T26:b.l     T30:b.l      |  69  77  85  93 101 109 117 125
    //   5 | T2:b.h      T6:b.h      T10:b.h     T14:b.h     T18:b.h     T22:b.h     T26:b.h     T30:b.h      |  70  78  86  94 102 110 118 126
    //   6 | T3:b.l      T7:b.l      T11:b.l     T15:b.l     T19:b.l     T23:b.l     T27:b.l     T31:b.l      |  71  79  87  95 103 111 119 127
    //   7 | T3:b.h      T7:b.h      T11:b.h     T15:b.h     T19:b.h     T23:b.h     T27:b.h     T31:b.h      |  72  80  88  96 104 112 120 128
    //
    // tile[2] (列内相邻两行打包到同一个寄存器 c):
    // row |      0           1           2           3           4           5           6           7       |   0   1   2   3   4   5   6   7
    //   0 | T0:c.l      T4:c.l      T8:c.l      T12:c.l     T16:c.l     T20:c.l     T24:c.l     T28:c.l      | 129 137 145 153 161 169 177 185
    //   1 | T0:c.h      T4:c.h      T8:c.h      T12:c.h     T16:c.h     T20:c.h     T24:c.h     T28:c.h      | 130 138 146 154 162 170 178 186
    //   2 | T1:c.l      T5:c.l      T9:c.l      T13:c.l     T17:c.l     T21:c.l     T25:c.l     T29:c.l      | 131 139 147 155 163 171 179 187
    //   3 | T1:c.h      T5:c.h      T9:c.h      T13:c.h     T17:c.h     T21:c.h     T25:c.h     T29:c.h      | 132 140 148 156 164 172 180 188
    //   4 | T2:c.l      T6:c.l      T10:c.l     T14:c.l     T18:c.l     T22:c.l     T26:c.l     T30:c.l      | 133 141 149 157 165 173 181 189
    //   5 | T2:c.h      T6:c.h      T10:c.h     T14:c.h     T18:c.h     T22:c.h     T26:c.h     T30:c.h      | 134 142 150 158 166 174 182 190
    //   6 | T3:c.l      T7:c.l      T11:c.l     T15:c.l     T19:c.l     T23:c.l     T27:c.l     T31:c.l      | 135 143 151 159 167 175 183 191
    //   7 | T3:c.h      T7:c.h      T11:c.h     T15:c.h     T19:c.h     T23:c.h     T27:c.h     T31:c.h      | 136 144 152 160 168 176 184 192
    //
    // tile[3] (列内相邻两行打包到同一个寄存器 d):
    // row |      0           1           2           3           4           5           6           7       |   0   1   2   3   4   5   6   7
    //   0 | T0:d.l      T4:d.l      T8:d.l      T12:d.l     T16:d.l     T20:d.l     T24:d.l     T28:d.l      | 193 201 209 217 225 233 241 249
    //   1 | T0:d.h      T4:d.h      T8:d.h      T12:d.h     T16:d.h     T20:d.h     T24:d.h     T28:d.h      | 194 202 210 218 226 234 242 250
    //   2 | T1:d.l      T5:d.l      T9:d.l      T13:d.l     T17:d.l     T21:d.l     T25:d.l     T29:d.l      | 195 203 211 219 227 235 243 251
    //   3 | T1:d.h      T5:d.h      T9:d.h      T13:d.h     T17:d.h     T21:d.h     T25:d.h     T29:d.h      | 196 204 212 220 228 236 244 252
    //   4 | T2:d.l      T6:d.l      T10:d.l     T14:d.l     T18:d.l     T22:d.l     T26:d.l     T30:d.l      | 197 205 213 221 229 237 245 253
    //   5 | T2:d.h      T6:d.h      T10:d.h     T14:d.h     T18:d.h     T22:d.h     T26:d.h     T30:d.h      | 198 206 214 222 230 238 246 254
    //   6 | T3:d.l      T7:d.l      T11:d.l     T15:d.l     T19:d.l     T23:d.l     T27:d.l     T31:d.l      | 199 207 215 223 231 239 247 255
    //   7 | T3:d.h      T7:d.h      T11:d.h     T15:d.h     T19:d.h     T23:d.h     T27:d.h     T31:d.h      | 200 208 216 224 232 240 248 256
    //
    // tile[0] 转置后的逻辑矩阵, 原矩阵第一列 1~8 变为转置后的第一行.
    // row |   0   1   2   3   4   5   6   7
    //   0 |   1   2   3   4   5   6   7   8
    //   1 |   9  10  11  12  13  14  15  16
    //   2 |  17  18  19  20  21  22  23  24
    //   3 |  25  26  27  28  29  30  31  32
    //   4 |  33  34  35  36  37  38  39  40
    //   5 |  41  42  43  44  45  46  47  48
    //   6 |  49  50  51  52  53  54  55  56
    //   7 |  57  58  59  60  61  62  63  64
    // 分别写回四个矩阵的寄存器片段, 供 Host 验证每个 lane 的元素布局.
    out[96 + lane] = a;
    out[128 + lane] = b;
    out[160 + lane] = c;
    out[192 + lane] = d;
}
int main() {
    unsigned* d = nullptr;
    unsigned result[7][32]{};
    unsigned short host_in[256];
    for (int i = 0; i < 256; ++i) host_in[i] = i + 1;
    unsigned short* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d, sizeof(result)));
    ldmatrix_trans_kernel<<<1, 32>>>(device_in, d);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, d, sizeof(result), cudaMemcpyDeviceToHost));
    int matrices[] = {0, 0, 1, 0, 1, 2, 3};
    verify::check_indices(7, 32, [&](int reg, int lane) {
        int group = lane / 4, pair = (lane % 4) * 2;
        unsigned low = matrices[reg] * 64 + group * 8 + pair + 1;
        unsigned high = matrices[reg] * 64 + group * 8 + pair + 2;
        return result[reg][lane] == (low | (high << 16));
    });
    CUDA_CHECK(cudaFree(d));
    CUDA_CHECK(cudaFree(device_in));
}
