/* demo-meta
{
  "id": "sm80.combination.memory.atomic_max_float",
  "title": "Float maximum via CAS",
  "stage": "sm80",
  "kind": "combination",
  "topic": "memory",
  "target": "sm_80",
  "learned": true,
  "primitives": [],
  "variants": [
    "atomicMaxFloat"
  ],
  "knowledge_points": [
    "CAS loop implements atomic maximum for finite floating-point values including negatives."
  ],
  "prerequisites": [
    "sm80.cuda.memory.atomic_cas",
    "sm80.cuda.numeric.bitcast"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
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

__device__ void atomicMaxFloat(int* address, float value) {
    // 32 个 lane 共享 *address, 各自持有 value 和局部变量 old, 并发更新同一个浮点最大值.
    // address 是 int*, 但其指向的 32 位内存存放的是 float 的原始二进制内容.
    // 初始值 -100.0f 的 IEEE 754 表示为 1 10000101 10010000000000000000000 (0xc2c80000).
    // atomicCAS(address, compare, val) 将 *address 的旧值与 compare 比较.
    // 若二者相等, 将 val 写入 *address. 若不相等, *address 保持原值.
    // 比较和条件写入构成一次原子操作, 返回本次操作前 *address 的值.
    // atomicCAS(address, 0, 0) 将 *address 与 0 比较, 相等时写回 0, 不相等时保持原值.
    // 因此可以用 atomicCAS(address, 0, 0) 原子地读取 *address 的值, 且不改变 *address 的值.
    int old = atomicCAS(address, 0, 0);
    // 读到初始值 -100.0f, old 的 int 数值为 -1027080192 (0xc2c80000).
    // __int_as_float(old) 保留这 32 位二进制内容, 按 float 解释得到 -100.0f.
    // 若两个 lane 都读到初始值, lane 0 比较 -100.0f < -16.0f, lane 31 比较 -100.0f < 15.0f.
    // 这里比较的是本线程上次读取的值, 其他线程可能已经修改了 *address.
    while (__int_as_float(old) < value) {
        // __float_as_int(value) 保留 value 的 32 位二进制内容, 按 int 解释供 CAS 使用.
        // lane 0 提交 -16.0f (0xc1800000), lane 31 提交 15.0f (0x41700000).
        // 仅当 *address 仍等于 old 时, 才将 __float_as_int(value) 写入 *address.
        // CAS 返回的 observed 等于 old 时, 表示本次写入成功.
        int observed = atomicCAS(address, old, __float_as_int(value));
        if (observed == old) return;
        // 假设 lane 0 和 lane 31 都读到了 -100.0f, 且只有这两个 lane 竞争写入:
        // lane 0 先写入 -16.0f 时, lane 31 的 CAS 会失败, observed 为 -16.0f 的二进制内容.
        // lane 31 更新 old 后比较 -16.0f < 15.0f, 再次 CAS 即可写入 15.0f.
        // 若 lane 31 先写入 15.0f, lane 0 重试时比较 15.0f < -16.0f 为 false, 退出循环.
        // 因此每次写入都只能增大当前最大值, 最终最大值为 15.0f.
        old = observed;
    }
}
__global__ void atomic_max_float_kernel(const float* in, int* out) {
    // out == p, 指向同一块设备内存. kernel 启动时 *out = -1027080192 (0xc2c80000).
    // 32 个 lane 各自传入 float 类型的 value, 取值为 -16.0f, -15.0f, ..., 15.0f.
    // lane 0 的 value = -16.0f (0xc1800000), lane 31 的 value = 15.0f (0x41700000).
    atomicMaxFloat(out, in[threadIdx.x]);
}
int main() {
    int* p = nullptr;
    // input = -100.0f, 其 32 位二进制内容为 0xc2c80000.
    float input = -100, output = 0;
    float host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = float(i - 16);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&p, sizeof(int)));
    // cudaMemcpy 原样复制 input 的 4 字节数据到设备内存 p, 不进行数值类型转换.
    CUDA_CHECK(cudaMemcpy(p, &input, sizeof(input), cudaMemcpyHostToDevice));
    // p 是 int*, 因此设备端 *p 的 int 数值为 -1027080192 (0xc2c80000).
    atomic_max_float_kernel<<<1, 32>>>(device_in, p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    // kernel 执行结束后, 设备端 *p = 1097859072 (0x41700000).
    // 将这 4 字节数据复制到 float 类型的 output, 得到 15.0f.
    CUDA_CHECK(cudaMemcpy(&output, p, sizeof(output), cudaMemcpyDeviceToHost));
    verify::require(output == 15);
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(device_in));
}
