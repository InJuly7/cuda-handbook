# Ampere / SM80 / ptx / memory

已学习 0 / 4

- [ ] [Global load](ld_global.cu) · `sm_80`  <!-- lesson: sm80.ptx.memory.ld_global -->
  - ld.global reads aligned global memory by its 64-bit address.
  - 先修 [memcpy](../../cuda/runtime/memcpy.cu)
- [ ] [Global store](st_global.cu) · `sm_80`  <!-- lesson: sm80.ptx.memory.st_global -->
  - st.global writes to an address in global memory.
  - 先修 [ld_global](ld_global.cu)
- [ ] [Shared load](ld_shared.cu) · `sm_80`  <!-- lesson: sm80.ptx.memory.ld_shared -->
  - ld.shared accesses a shared-memory byte address.
  - 先修 [cvta_generic_to_shared](../../cuda/memory/cvta_generic_to_shared.cu), [syncwarp](../../cuda/synchronization/syncwarp.cu)
- [ ] [Shared store](st_shared.cu) · `sm_80`  <!-- lesson: sm80.ptx.memory.st_shared -->
  - st.shared writes to a shared-memory byte address.
  - 先修 [ld_shared](ld_shared.cu)
