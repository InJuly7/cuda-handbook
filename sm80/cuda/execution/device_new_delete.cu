/* demo-meta
{
  "id": "sm80.cuda.execution.device_new_delete",
  "title": "Device C++ allocation and lifetime",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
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

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

struct Value {
    int* state;
    int number;
    __device__ Value(int* s, int n) : state(s), number(n) { *state = 1; }
    __device__ ~Value() { *state = 3; }
};

__global__ void device_new_delete_kernel(int* out) {
    int state = 0;
    Value* p = new Value(&state, int(threadIdx.x));
    if (p == nullptr) {
        out[threadIdx.x] = -1;
        return;
    }
    int value = p->number;
    delete p;
    out[threadIdx.x] = value + state;
}
int main() {
    int host[32]{}, *device = nullptr;
    check(cudaMalloc(&device, sizeof(host)));
    check(cudaMemset(device, 0, sizeof(host)));
    device_new_delete_kernel<<<1, 32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return i + 3; });
    check(cudaFree(device));
}
