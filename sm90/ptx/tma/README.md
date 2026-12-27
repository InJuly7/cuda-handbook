# Hopper / SM90 / ptx / tma

已学习 3 / 3

- [x] [Tensor map load](tma_load.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.tma.tma_load -->
  - TMA copies a two-dimensional global tile into shared memory; mbarrier tracks a 256-byte transaction.
  - 先修 [tensor_map](../../cuda/tma/tensor_map.cu), [bulk_load](../async/bulk_load.cu)
- [x] [Tensor map store](tma_store.cu) - `sm_90` 12-26 01:10 <!-- lesson: sm90.ptx.tma.tma_store -->
  - TMA writes shared tiles to a two-dimensional global tensor; bulk group wait completes the store. / Waiting on reads permits safe reuse of the source shared buffer; a full wait completes destination writes.
  - 先修 [tma_load](tma_load.cu), [bulk_store](../async/bulk_store.cu)
- [x] [Device-side tensor map update](tensormap_replace.cu) - `sm_90a` 12-27 18:09 <!-- lesson: sm90.ptx.tma.tensormap_replace -->
  - Shared descriptor address, dimension and row byte stride are replaced, then published using a proxy fence and used by TMA with out-of-bounds zero fill.
  - 先修 [tma_load](tma_load.cu)
