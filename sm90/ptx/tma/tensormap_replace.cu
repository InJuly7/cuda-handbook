/* demo-meta
{
  "id": "sm90.ptx.tma.tensormap_replace",
  "title": "Device-side tensor map update",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "tma",
  "target": "sm_90a",
  "learned": false,
  "primitives": [
    "tensormap.replace.tile.global_address",
    "tensormap.replace.tile.global_dim",
    "tensormap.cp_fenceproxy",
    "fence.proxy.tensormap::generic.acquire",
    "tensormap.replace.tile.global_stride"
  ],
  "variants": [],
  "knowledge_points": [
    "Shared descriptor address, dimension and row byte stride are replaced, then published using a proxy fence and used by TMA with out-of-bounds zero fill."
  ],
  "prerequisites": [
    "sm90.ptx.tma.tma_load"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html"
  ],
  "driver_api": true
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cstdint>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

#define CUDA_DRIVER_CHECK(call)                                                                                    \
    do {                                                                                                           \
        CUresult err = (call);                                                                                     \
        if (err != CUDA_SUCCESS) {                                                                                 \
            const char* name = nullptr;                                                                            \
            cuGetErrorName(err, &name);                                                                            \
            std::fprintf(stderr, "CUDA driver error at %s:%d: %s\n", __FILE__, __LINE__, name ? name : "unknown"); \
            std::exit(EXIT_FAILURE);                                                                               \
        }                                                                                                          \
    } while (0)
// mbarrier.init.shared.b64 初始化一个 8 字节对齐的 shared barrier, 设置每 phase 的 arrival count.
// "r" 为 32 位 shared 地址, "n" 为立即数 count.
#define MBARRIER_INIT(addr, count) asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(addr), "n"(count) : "memory")
// mbarrier.arrive.expect_tx 将 pending arrival 减 1, 同时将预期事务字节数加入 tx-count.
// phase 完成须 arrival count 和 tx-count 同时归零; _ 表示丢弃 state token.
#define MBARRIER_EXPECT(addr, bytes) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr), "r"(bytes) : "memory")
// mbarrier.try_wait.parity 检查给定 parity 的 phase 完成状态, 可短暂挂起调用线程; selp 将谓词转换为 0/1.
// "=r" 为 32 位结果, "r" 为 shared 地址及 phase parity.
#define MBARRIER_WAIT(done, addr, phase)                                                               \
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],%2; selp.u32 %0,1,0,p; }" \
                 : "=r"(done)                                                                          \
                 : "r"(addr), "r"(phase)                                                               \
                 : "memory")
// fence.proxy.async.shared::cta 建立 CTA shared 的 generic/async proxy 访问顺序, memory clobber 约束编译器重排.
#define FENCE_PROXY_ASYNC_SHARED() asm volatile("fence.proxy.async.shared::cta;" ::: "memory")
// tensormap.replace.tile.global_address.shared::cta.b1024.b64 [desc],addr: 替换 shared 中 tensor map 的 global 基地址.
// .tile 指 tiled tensor map, .b1024 表示描述符 1024 bit=128 B, .b64 表示字段值为 64 bit.
// 两个 "l" 分别指定 64 位 shared descriptor 地址和 64 位新 global 基地址.
#define TENSORMAP_ADDRESS(shared, gmem) \
    asm volatile("tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%0],%1;" ::"l"(shared), "l"(gmem) : "memory")
// global_dim 修改指定维度的元素数 (维号 0 表示最内层列, 1 表示行); "n" 为立即数维号, "r" 为 32 位新元素数.
#define TENSORMAP_DIM(shared, dim, value) \
    asm volatile("tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%0],%1,%2;" ::"l"(shared), "n"(dim), "r"(value) : "memory")
// global_stride 修改较高维度的字节 stride, ordinal=0 对应相邻行的字节距离; "n" 为立即数序号, "l" 为 64 位 stride.
#define TENSORMAP_STRIDE(shared, dim, stride) \
    asm volatile("tensormap.replace.tile.global_stride.shared::cta.b1024.b64 [%0],%1,%2;" ::"l"(shared), "n"(dim), "l"(stride) : "memory")
// tensormap.cp_fenceproxy...release.gpu.sync.aligned 将 shared 中 128 B 描述符拷贝到 global, 发布给 tensormap proxy.
// .sync.aligned 要求 warp 所有 lane 一致执行; 两个 "l" 为 64 位 global 目的和 shared 源地址.
// fence.proxy.tensormap::generic.acquire.gpu [addr],128 获取同一描述符的 release 更新, 让随后 TMA 使用新内容.
// tensor map 是 TMA 的地址描述符; 修改描述符的同步和之后等待 TMA 搬运的数据完成是两个不同步骤.
#define TENSORMAP_PUBLISH(gmem, shared)                                                                                                           \
    asm volatile("tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [%0],[%1],128;" ::"l"(gmem), "l"(shared) \
                 : "memory")
#define TENSORMAP_ACQUIRE(gmem) asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0],128;" ::"l"(gmem) : "memory")
// TMA_LOAD 根据 map 和 (x,y)=(列,行) 加载 box 指定的 2D tile, 完成时更新 bar 的 tx-count.
// dst, x, y, bar 是 32 位 "r" 操作数; map 为 64 位 "l" 地址.
#define TMA_LOAD(dst, map, x, y, bar)                                                                                              \
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];" ::"r"(dst), \
                 "l"(map),                                                                                                         \
                 "r"(x),                                                                                                           \
                 "r"(y),                                                                                                           \
                 "r"(bar)                                                                                                          \
                 : "memory")
__global__ void tensormap_replace_kernel(const __grid_constant__ CUtensorMap original, int* data, CUtensorMap* published, int* out) {
    __shared__ __align__(128) CUtensorMap desc;
    __shared__ __align__(128) int tile[64];
    __shared__ __align__(8) unsigned long long b;
    unsigned long long sa = __cvta_generic_to_shared(&desc);
    unsigned ba = static_cast<unsigned>(__cvta_generic_to_shared(&b));
    if (threadIdx.x == 0) {
        desc = original;
        // 初始 host 描述符: base=base, dims={16列,4行}, stride=64 B, box={16,4}.
        // T0 在 shared 中修改其副本: base=data, dims={16列,2行}, stride=128 B (32 个 int), box 仍为 {16,4}.
        // 因此目标 tile 依然有 4 行, 但源只允许 2 行; 根据新描述符从 data 的物理下标读取:
        // row0: data[0..15]   -> [1,2,...,16]
        // row1: data[32..47]  -> [33,34,...,48]
        // row2: 越界          -> [0,0,...,0]
        // row3: 越界          -> [0,0,...,0]
        TENSORMAP_ADDRESS(sa, data);
        TENSORMAP_DIM(sa, 1, 2);
        TENSORMAP_STRIDE(sa, 0, 128ull);
        MBARRIER_INIT(ba, 1);
        FENCE_PROXY_ASYNC_SHARED();
    }
    __syncwarp();
    // 等待 T0 修改完 desc 和初始化 b, 整个 warp 一起把 desc 拷贝到 published 并 release.
    // TENSORMAP_ACQUIRE 建立描述符访问顺序, T0 随后使用 published 作为新 map 发起 TMA.
    TENSORMAP_PUBLISH(published, sa);
    TENSORMAP_ACQUIRE(published);
    if (threadIdx.x == 0) {
        MBARRIER_EXPECT(ba, 256);
        // tile 包含 64 个 int, 即使有两行越界填零, 完成机制仍登记完整 tile 的 256 B.
        int ld_gmem_A_r = 0;
        int ld_gmem_A_c = 0;
        int st_smem_A_r = 0;
        int st_smem_A_c = 0;
        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(tile + st_smem_A_r * 16 + st_smem_A_c));
        TMA_LOAD(addr, published, ld_gmem_A_c, ld_gmem_A_r, ba);
    }
    unsigned done;
    // 每个 lane 等待 phase0 完成, 确认 TMA 已将有效数据和越界零写入 shared 后再读回.
    do {
        MBARRIER_WAIT(done, ba, 0);
    } while (!done);
    for (int i = threadIdx.x; i < 64; i += 32) {
        int ld_smem_A_r = i / 16;
        int ld_smem_A_c = i % 16;
        int st_gmem_O_r = ld_smem_A_r;
        int st_gmem_O_c = ld_smem_A_c;
        out[st_gmem_O_r * 16 + st_gmem_O_c] = tile[ld_smem_A_r * 16 + ld_smem_A_c];
    }
}
int main() {
    int h[64], out[64]{};
    for (int i = 0; i < 64; ++i) h[i] = i + 1;
    int *base = nullptr, *data = nullptr, *result = nullptr;
    CUtensorMap* published = nullptr;
    CUDA_CHECK(cudaMalloc(&base, sizeof(h)));
    CUDA_CHECK(cudaMalloc(&data, sizeof(h)));
    CUDA_CHECK(cudaMalloc(&result, sizeof(out)));
    CUDA_CHECK(cudaMalloc(&published, sizeof(CUtensorMap)));
    CUDA_CHECK(cudaMemcpy(data, h, sizeof(h), cudaMemcpyHostToDevice));
    alignas(64) CUtensorMap map{};
    uint64_t dims[] = {16, 4}, strides[] = {64};
    uint32_t box[] = {16, 4}, steps[] = {1, 1};
    CUDA_DRIVER_CHECK(cuTensorMapEncodeTiled(&map,
                                             CU_TENSOR_MAP_DATA_TYPE_INT32,
                                             2,
                                             base,
                                             dims,
                                             strides,
                                             box,
                                             steps,
                                             CU_TENSOR_MAP_INTERLEAVE_NONE,
                                             CU_TENSOR_MAP_SWIZZLE_NONE,
                                             CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    tensormap_replace_kernel<<<1, 32>>>(map, data, published, result);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out, result, sizeof(out), cudaMemcpyDeviceToHost));
    verify::generated(out, [](int i) { return i < 16 ? i + 1 : (i < 32 ? i + 17 : 0); });
    CUDA_CHECK(cudaFree(published));
    CUDA_CHECK(cudaFree(base));
    CUDA_CHECK(cudaFree(data));
    CUDA_CHECK(cudaFree(result));
}
