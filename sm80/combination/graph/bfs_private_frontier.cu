/* demo-meta
{
  "id": "sm80.combination.graph.bfs_private_frontier",
  "title": "BFS shared frontier privatization",
  "stage": "sm80",
  "kind": "combination",
  "topic": "graph",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "New vertices reserve queue slots atomically; the next grid processes only the current frontier. Shared privatization reserves a contiguous global range per block."
  ],
  "prerequisites": [
    "sm80.combination.graph.bfs_frontier",
    "sm80.combination.histogram.histogram_private"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    359,
    362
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

__global__ void bfs_private_frontier_kernel(const int* offsets,
                                            const int* edges,
                                            int* levels,
                                            const int* frontier,
                                            int count,
                                            int* next,
                                            int* next_count,
                                            int depth) {
    __shared__ int queue[8], local_count, base;
    int t = threadIdx.x;
    if (t == 0) local_count = 0;
    __syncthreads();
    int i = blockIdx.x * 32 + t;
    if (i < count) {
        int u = frontier[i];
        for (int e = offsets[u]; e < offsets[u + 1]; ++e) {
            int v = edges[e];
            if (atomicCAS(levels + v, -1, depth + 1) == -1) queue[atomicAdd(&local_count, 1)] = v;
        }
    }
    __syncthreads();
    if (t == 0) base = atomicAdd(next_count, local_count);
    __syncthreads();
    if (t < local_count) next[base + t] = queue[t];
}

int main() {
    const int offsets[9] = {0, 3, 5, 7, 8, 9, 10, 10, 10};
    const int edges[10] = {1, 2, 1, 3, 4, 3, 5, 6, 6, 6};
    int host[8] = {0, -1, -1, -1, -1, -1, -1, -1}, *off = nullptr, *edge = nullptr, *levels = nullptr;
    int *frontier = nullptr, *next = nullptr, *counter = nullptr, root = 0, count = 1;
    check(cudaMalloc(&off, sizeof(offsets)));
    check(cudaMalloc(&edge, sizeof(edges)));
    check(cudaMalloc(&levels, sizeof(host)));
    check(cudaMalloc(&frontier, sizeof(host)));
    check(cudaMalloc(&next, sizeof(host)));
    check(cudaMalloc(&counter, sizeof(int)));
    check(cudaMemcpy(off, offsets, sizeof(offsets), cudaMemcpyHostToDevice));
    check(cudaMemcpy(edge, edges, sizeof(edges), cudaMemcpyHostToDevice));
    check(cudaMemcpy(levels, host, sizeof(host), cudaMemcpyHostToDevice));
    check(cudaMemcpy(frontier, &root, sizeof(root), cudaMemcpyHostToDevice));
    for (int depth = 0; count > 0; ++depth) {
        check(cudaMemset(counter, 0, sizeof(int)));
        bfs_private_frontier_kernel<<<1, 32>>>(off, edge, levels, frontier, count, next, counter, depth);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(&count, counter, sizeof(count), cudaMemcpyDeviceToHost));
        verify::require(count <= 8);
        int* swap = frontier;
        frontier = next;
        next = swap;
    }
    check(cudaMemcpy(host, levels, sizeof(host), cudaMemcpyDeviceToHost));
    const int expected[8] = {0, 1, 1, 2, 2, 2, 3, -1};
    verify::equal(host, expected);
    check(cudaFree(off));
    check(cudaFree(edge));
    check(cudaFree(levels));
    check(cudaFree(frontier));
    check(cudaFree(next));
    check(cudaFree(counter));
}
