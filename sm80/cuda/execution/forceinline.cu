/* demo-meta
{
  "id": "sm80.cuda.execution.forceinline",
  "title": "Device inline function",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "__forceinline__"
  ],
  "variants": [],
  "knowledge_points": [
    "A force-inline device function is usable from a kernel; the result checks its function semantics."
  ],
  "prerequisites": [
    "sm80.cuda.execution.thread_index"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ]
}
*/

#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}
__device__ __forceinline__ int twice(int n) { return 2*n; }

__global__ void demo(int* out) {
    out[threadIdx.x]=twice(threadIdx.x);
}
int main() {
    int* device=nullptr, host[32]{};
    check(cudaMalloc(&device,sizeof(host)));
    demo<<<1,32>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host,device,sizeof(host),cudaMemcpyDeviceToHost));
    for(int i=0;i<32;++i) assert(host[i]==2*i);
    check(cudaFree(device));
}
