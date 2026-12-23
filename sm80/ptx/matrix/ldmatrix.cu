/* demo-meta
{
  "id": "sm80.ptx.matrix.ldmatrix",
  "title": "ldmatrix",
  "stage": "sm80",
  "kind": "ptx",
  "topic": "matrix",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "ldmatrix"
  ],
  "variants": [
    "ldmatrix.sync.aligned.x1.m8n8.shared.b16",
    "ldmatrix.sync.aligned.x2.m8n8.shared.b16",
    "ldmatrix.sync.aligned.x4.m8n8.shared.b16"
  ],
  "knowledge_points": [
    "Warp collectively loads 8x8 b16 matrices into packed registers; x1, x2 and x4 select matrix count. Register mapping is verified for all lanes."
  ],
  "prerequisites": [
    "sm80.ptx.memory.ld_shared",
    "sm80.cuda.synchronization.syncwarp"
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

// ldmatrix.sync.aligned.xN.m8n8.shared.b16 {R...}, [addr] 从 SMem 向整个 warp 的寄存器加载矩阵.
// .sync.aligned 要求整个 warp 的线程共同执行该指令. .m8n8 指定 8x8 形状, .b16 指定每元素 16 位.
// .x1, .x2, .x4 分别加载 1, 2, 4 个矩阵, 每个 lane 为每个矩阵接收 1 个 32 位寄存器.
// addr 是 shared 字节地址.
// lane 0~7 提供第 0 个矩阵的各行起始地址, lane 8~15 提供第 1 个矩阵,
// lane 16~23 提供第 2 个矩阵, lane 24~31 提供第 3 个矩阵.
// x1 和 x2 只使用对应的前 8 和 16 个地址.
// 每组 4 个连续 lane 共同接收矩阵的一整行 (8 个元素), 每个 lane 接收其中相邻两列的 16 位数据.
// 行号 row = lane / 4, 第一列的列号 col = 2 * (lane % 4), 第二列的列号为 col + 1.
// "=r" 为 32 位输出寄存器 (两个 packed b16), "r" 为 32 位输入地址. 每个输出寄存器对应一个矩阵.
#define LDMATRIX_X1(R, addr) asm volatile("ldmatrix.sync.aligned.x1.m8n8.shared.b16 {%0}, [%1];" : "=r"(R) : "r"(addr) : "memory")
#define LDMATRIX_X2(R0, R1, addr) asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];" : "=r"(R0), "=r"(R1) : "r"(addr) : "memory")
#define LDMATRIX_X4(R0, R1, R2, R3, addr) \
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(R0), "=r"(R1), "=r"(R2), "=r"(R3) : "r"(addr) : "memory")

__global__ void ldmatrix_kernel(const unsigned short* in, unsigned* out) {
    // 四个 8x8 矩阵, 每行 8 个 16 位元素, 共 16 字节, 满足 ldmatrix 的行地址对齐要求.
    __shared__ __align__(16) unsigned short tile[4][8][8];
    unsigned lane = threadIdx.x;
    // 32 个 lane 协作按行初始化 4 * 8 * 8 个元素, 数值从 1 到 256 连续递增.
    // tile[0] 第一行是 1~8, 第二行是 9~16, tile[1] 从 65 开始.
    for (int i = lane; i < 256; i += 32) {
        int st_smem_tile_matrix = i / 64;
        int st_smem_tile_r = (i / 8) % 8;
        int st_smem_tile_c = i % 8;
        tile[st_smem_tile_matrix][st_smem_tile_r][st_smem_tile_c] = in[i];
    }
    __syncwarp();
    // 每 8 个 lane 为一个矩阵提供 8 行的起始地址, 每行从第 0 列开始.
    int ld_smem_tile_matrix = lane / 8;
    int ld_smem_tile_r = lane % 8;
    int ld_smem_tile_c = 0;
    unsigned ld_smem_tile = static_cast<unsigned>(__cvta_generic_to_shared(&tile[ld_smem_tile_matrix][ld_smem_tile_r][ld_smem_tile_c]));
    unsigned a, b, c, d;
    // lane 0 获得 tile[0][0][0] 和 tile[0][0][1].
    // 低 16 位为 1, 高 16 位为 2, 寄存器 a = 0x00020001.
    // lane 31 获得 tile[0][7][6] 和 tile[0][7][7].
    // 低 16 位为 63, 高 16 位为 64, 寄存器 a = 0x0040003f.
    LDMATRIX_X1(a, ld_smem_tile);
    out[lane] = a;
    LDMATRIX_X2(a, b, ld_smem_tile);
    out[32 + lane] = a;
    out[64 + lane] = b;
    LDMATRIX_X4(a, b, c, d, ld_smem_tile);
    // 指令执行后的寄存器布局 (Tn 表示 lane n, .l/.h 分别表示 32 位寄存器的低/高 16 位).
    // .x1 只产生 a, .x2 产生 a, b, .x4 产生 a, b, c, d. 每个寄存器对应一个独立的 8x8 矩阵.
    // 下表的行列均为原 tile[matrix][row][col] 的坐标, 左侧为寄存器布局, 右侧为同一行的元素值.
    //
    // tile[0] (行内相邻两列打包到同一个寄存器 a):
    // row |        0,1              2,3              4,5              6,7         |   0   1   2   3   4   5   6   7
    //   0 | T0:{a.l,a.h}     T1:{a.l,a.h}     T2:{a.l,a.h}     T3:{a.l,a.h}       |   1   2   3   4   5   6   7   8
    //   1 | T4:{a.l,a.h}     T5:{a.l,a.h}     T6:{a.l,a.h}     T7:{a.l,a.h}       |   9  10  11  12  13  14  15  16
    //   2 | T8:{a.l,a.h}     T9:{a.l,a.h}     T10:{a.l,a.h}    T11:{a.l,a.h}      |  17  18  19  20  21  22  23  24
    //   3 | T12:{a.l,a.h}    T13:{a.l,a.h}    T14:{a.l,a.h}    T15:{a.l,a.h}      |  25  26  27  28  29  30  31  32
    //   4 | T16:{a.l,a.h}    T17:{a.l,a.h}    T18:{a.l,a.h}    T19:{a.l,a.h}      |  33  34  35  36  37  38  39  40
    //   5 | T20:{a.l,a.h}    T21:{a.l,a.h}    T22:{a.l,a.h}    T23:{a.l,a.h}      |  41  42  43  44  45  46  47  48
    //   6 | T24:{a.l,a.h}    T25:{a.l,a.h}    T26:{a.l,a.h}    T27:{a.l,a.h}      |  49  50  51  52  53  54  55  56
    //   7 | T28:{a.l,a.h}    T29:{a.l,a.h}    T30:{a.l,a.h}    T31:{a.l,a.h}      |  57  58  59  60  61  62  63  64
    //
    // tile[1] (行内相邻两列打包到同一个寄存器 b):
    // row |        0,1              2,3              4,5              6,7         |   0   1   2   3   4   5   6   7
    //   0 | T0:{b.l,b.h}     T1:{b.l,b.h}     T2:{b.l,b.h}     T3:{b.l,b.h}       |  65  66  67  68  69  70  71  72
    //   1 | T4:{b.l,b.h}     T5:{b.l,b.h}     T6:{b.l,b.h}     T7:{b.l,b.h}       |  73  74  75  76  77  78  79  80
    //   2 | T8:{b.l,b.h}     T9:{b.l,b.h}     T10:{b.l,b.h}    T11:{b.l,b.h}      |  81  82  83  84  85  86  87  88
    //   3 | T12:{b.l,b.h}    T13:{b.l,b.h}    T14:{b.l,b.h}    T15:{b.l,b.h}      |  89  90  91  92  93  94  95  96
    //   4 | T16:{b.l,b.h}    T17:{b.l,b.h}    T18:{b.l,b.h}    T19:{b.l,b.h}      |  97  98  99 100 101 102 103 104
    //   5 | T20:{b.l,b.h}    T21:{b.l,b.h}    T22:{b.l,b.h}    T23:{b.l,b.h}      | 105 106 107 108 109 110 111 112
    //   6 | T24:{b.l,b.h}    T25:{b.l,b.h}    T26:{b.l,b.h}    T27:{b.l,b.h}      | 113 114 115 116 117 118 119 120
    //   7 | T28:{b.l,b.h}    T29:{b.l,b.h}    T30:{b.l,b.h}    T31:{b.l,b.h}      | 121 122 123 124 125 126 127 128
    //
    // tile[2] (行内相邻两列打包到同一个寄存器 c):
    // row |        0,1              2,3              4,5              6,7         |   0   1   2   3   4   5   6   7
    //   0 | T0:{c.l,c.h}     T1:{c.l,c.h}     T2:{c.l,c.h}     T3:{c.l,c.h}       | 129 130 131 132 133 134 135 136
    //   1 | T4:{c.l,c.h}     T5:{c.l,c.h}     T6:{c.l,c.h}     T7:{c.l,c.h}       | 137 138 139 140 141 142 143 144
    //   2 | T8:{c.l,c.h}     T9:{c.l,c.h}     T10:{c.l,c.h}    T11:{c.l,c.h}      | 145 146 147 148 149 150 151 152
    //   3 | T12:{c.l,c.h}    T13:{c.l,c.h}    T14:{c.l,c.h}    T15:{c.l,c.h}      | 153 154 155 156 157 158 159 160
    //   4 | T16:{c.l,c.h}    T17:{c.l,c.h}    T18:{c.l,c.h}    T19:{c.l,c.h}      | 161 162 163 164 165 166 167 168
    //   5 | T20:{c.l,c.h}    T21:{c.l,c.h}    T22:{c.l,c.h}    T23:{c.l,c.h}      | 169 170 171 172 173 174 175 176
    //   6 | T24:{c.l,c.h}    T25:{c.l,c.h}    T26:{c.l,c.h}    T27:{c.l,c.h}      | 177 178 179 180 181 182 183 184
    //   7 | T28:{c.l,c.h}    T29:{c.l,c.h}    T30:{c.l,c.h}    T31:{c.l,c.h}      | 185 186 187 188 189 190 191 192
    //
    // tile[3] (行内相邻两列打包到同一个寄存器 d):
    // row |        0,1              2,3              4,5              6,7         |   0   1   2   3   4   5   6   7
    //   0 | T0:{d.l,d.h}     T1:{d.l,d.h}     T2:{d.l,d.h}     T3:{d.l,d.h}       | 193 194 195 196 197 198 199 200
    //   1 | T4:{d.l,d.h}     T5:{d.l,d.h}     T6:{d.l,d.h}     T7:{d.l,d.h}       | 201 202 203 204 205 206 207 208
    //   2 | T8:{d.l,d.h}     T9:{d.l,d.h}     T10:{d.l,d.h}    T11:{d.l,d.h}      | 209 210 211 212 213 214 215 216
    //   3 | T12:{d.l,d.h}    T13:{d.l,d.h}    T14:{d.l,d.h}    T15:{d.l,d.h}      | 217 218 219 220 221 222 223 224
    //   4 | T16:{d.l,d.h}    T17:{d.l,d.h}    T18:{d.l,d.h}    T19:{d.l,d.h}      | 225 226 227 228 229 230 231 232
    //   5 | T20:{d.l,d.h}    T21:{d.l,d.h}    T22:{d.l,d.h}    T23:{d.l,d.h}      | 233 234 235 236 237 238 239 240
    //   6 | T24:{d.l,d.h}    T25:{d.l,d.h}    T26:{d.l,d.h}    T27:{d.l,d.h}      | 241 242 243 244 245 246 247 248
    //   7 | T28:{d.l,d.h}    T29:{d.l,d.h}    T30:{d.l,d.h}    T31:{d.l,d.h}      | 249 250 251 252 253 254 255 256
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
    ldmatrix_kernel<<<1, 32>>>(device_in, d);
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
