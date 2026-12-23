/* demo-meta
{
  "id": "sm80.cuda.execution.device_new_delete",
  "title": "Device C++ allocation and lifetime",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "device new",
    "device delete"
  ],
  "variants": [],
  "knowledge_points": [
    "Device new constructs an object and device delete invokes its destructor and releases its allocation."
  ],
  "prerequisites": [
    "sm80.cuda.memory.device_malloc",
    "sm80.cuda.execution.function_qualifiers"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    516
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

struct Value {
    int* state;
    int number;
    // state 指向对象外部的变量, 构造时写 1, 析构时写 3, 用于观察两个函数的执行.
    __device__ Value(int* s, int n) : state(s), number(n) { *state = 1; }
    __device__ ~Value() { *state = 3; }
};

__global__ void device_new_delete_kernel(const int* in, int* out) {
    int state = 0;
    // 每个线程有自己的局部 state, 初值为 0. device new 在 GPU heap 分配对象并调用构造函数.
    // 例如 T5: new Value(&state, 5) 后 state=1, p->number=5.
    Value* p = new Value(&state, in[threadIdx.x]);
    if (p == nullptr) {
        out[threadIdx.x] = -1;
        return;
    }
    // delete 前将 number 保存到 value.
    // delete 先执行析构函数 (*state=3), 再释放对象的 heap 内存.
    int value = p->number;
    delete p;
    // state 和 value 是当前线程仍然有效的局部变量, 因此 T5 最终写入 5+3=8.
    out[threadIdx.x] = value + state;
}
int main() {
    int host[32]{}, *device = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));
    CUDA_CHECK(cudaMemset(device, 0, sizeof(host)));
    device_new_delete_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + 3; });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
