/* demo-meta
{
  "id": "sm80.combination.graph.bfs_vertex_push",
  "title": "BFS vertex push",
  "stage": "sm80",
  "kind": "combination",
  "topic": "graph",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A level-synchronous traversal assigns minimal hop distance; repeated edges do not rediscover vertices. Distinct threads process vertex push."
  ],
  "prerequisites": [
    "sm80.combination.sparse.spmv_csr",
    "sm80.cuda.memory.atomic_cas",
    "sm80.cuda.memory.atomic_add",
    "sm80.cuda.memory.atomic_exch"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    349,
    353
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

__global__ void level_step(const int* offsets, const int* edges, int* levels, int depth) {
    int u = threadIdx.x;
    if (u >= 8 || atomicAdd(levels + u, 0) != depth)
        return;
    for (int e = offsets[u]; e < offsets[u + 1]; ++e)
        atomicCAS(levels + edges[e], -1, depth + 1);
}
int main() {
    const int offsets[9] = {0, 3, 5, 7, 8, 9, 10, 10, 10};
    const int edges[10] = {1, 2, 1, 3, 4, 3, 5, 6, 6, 6};
    int host[8] = {0, -1, -1, -1, -1, -1, -1, -1}, *off = nullptr, *edge = nullptr, *levels = nullptr;
    check(cudaMalloc(&off, sizeof(offsets)));
    check(cudaMalloc(&edge, sizeof(edges)));
    check(cudaMalloc(&levels, sizeof(host)));
    check(cudaMemcpy(off, offsets, sizeof(offsets), cudaMemcpyHostToDevice));
    check(cudaMemcpy(edge, edges, sizeof(edges), cudaMemcpyHostToDevice));
    check(cudaMemcpy(levels, host, sizeof(host), cudaMemcpyHostToDevice));
    for (int depth = 0; depth < 4; ++depth) {
        level_step<<<1, 32>>>(off, edge, levels, depth);
        check(cudaGetLastError());
    }
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, levels, sizeof(host), cudaMemcpyDeviceToHost));
    const int expected[8] = {0, 1, 1, 2, 2, 2, 3, -1};
    for (int i = 0; i < 8; ++i)
        assert(host[i] == expected[i]);
    check(cudaFree(off));
    check(cudaFree(edge));
    check(cudaFree(levels));
}
