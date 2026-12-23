/* demo-meta
{
  "id": "sm80.combination.async.cp_async_double_buffer",
  "title": "Two-stage cp.async pipeline",
  "stage": "sm80",
  "kind": "combination",
  "topic": "async",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Wait-group 1 exposes the oldest committed tile while the newer group can remain pending; the final wait exposes the second tile."
  ],
  "prerequisites": [
    "sm80.ptx.async.cp_async"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// cp.async.ca.shared.global [dst],[src],4: 从 global memory 向 shared memory 发起 4 字节异步拷贝.
// .ca 提示可使用 L1/L2 缓存, %0=dst ("r", 32 位 shared 地址), %1=src ("l", 64 位 global 地址).
#define CP_ASYNC_CA(dst, src) asm volatile("cp.async.ca.shared.global [%0],[%1],4;" ::"r"(dst), "l"(src) : "memory")
// commit_group 将当前线程此前尚未提交的 cp.async 划为一个新的组, 不等待拷贝结束.
// wait_group N 等待除最近 N 个已提交组外的所有旧组完成, N=0 等待全部组.
// "n" 指定编译期立即数 N, memory clobber 告知编译器 asm 会访问内存, 限制重排.
#define CP_ASYNC_COMMIT() asm volatile("cp.async.commit_group;" ::: "memory")
#define CP_ASYNC_WAIT(n) asm volatile("cp.async.wait_group %0;" ::"n"(n) : "memory")
__global__ void cp_async_double_buffer_kernel(const int* in, int* out) {
    __shared__ int tile[2][32];
    int i = threadIdx.x;
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(&tile[0][i]));
    unsigned b = static_cast<unsigned>(__cvta_generic_to_shared(&tile[1][i]));
    // 32 个 lane 各复制两个独立的 int, 每个 lane 的两次拷贝分别归入不同 group.
    // group 0: in[0..31]  =[7,8,9,...]    -> tile[0][0..31]
    // group 1: in[32..63] =[1,4,7,...]    -> tile[1][0..31]
    // 每个 lane 对应两个 group, 每个 group 仅有该 lane 自己的一次 cp.async.
    CP_ASYNC_CA(a, in + i);
    CP_ASYNC_COMMIT();
    CP_ASYNC_CA(b, in + 32 + i);
    CP_ASYNC_COMMIT();
    // wait_group 1 允许最近 1 个组 (group 1) 尚未完成, 同时保证 group 0 已完成.
    // __syncwarp 确保所有 lane 均执行完自己的 wait_group 1, 此后可以读取相邻 lane 拷来的 tile[0] 数据.
    CP_ASYNC_WAIT(1);
    __syncwarp();
    out[i] = tile[0][i ^ 1];
    // 处理 tile[0] 时 group 1 的拷贝可以继续进行, 实现计算与拷贝的重叠.
    // wait_group 0 等待所有已提交组完成, __syncwarp 等齐全部 lane 后可读取相邻 lane 的 tile[1].
    CP_ASYNC_WAIT(0);
    __syncwarp();
    // i^1 交换相邻 lane 的元素: out[0..3]=[8,7,10,9], out[32..35]=[4,1,10,7].
    out[32 + i] = tile[1][i ^ 1];
}
int main() {
    int host[64]{}, *device = nullptr;
    int host_in[64];
    for (int i = 0; i < 64; ++i) host_in[i] = i < 32 ? i + 7 : 3 * (i - 32) + 1;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    cp_async_double_buffer_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return host[i] == (i ^ 1) + 7 && host[32 + i] == 3 * (i ^ 1) + 1; });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
