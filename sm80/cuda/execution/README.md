# Ampere / SM80 / cuda / execution

已学习 0 / 6

- [ ] [Thread and block indices](thread_index.cu) · `sm_80`  <!-- lesson: sm80.cuda.execution.thread_index -->
  - threadIdx.x identifies a thread within its block; blockIdx.x and blockDim.x form the global index.
- [ ] [Grid dimensions](grid_dim.cu) · `sm_80`  <!-- lesson: sm80.cuda.execution.grid_dim -->
  - gridDim.x is the number of blocks in the launch.
  - 先修 [thread_index](thread_index.cu)
- [ ] [Warp size](warp_size.cu) · `sm_80`  <!-- lesson: sm80.cuda.execution.warp_size -->
  - warpSize reports the number of lanes in one warp.
  - 先修 [thread_index](thread_index.cu)
- [ ] [Kernel launch bounds](launch_bounds.cu) · `sm_80`  <!-- lesson: sm80.cuda.execution.launch_bounds -->
  - A kernel annotated with a 32-thread maximum reports that launch limit.
  - 先修 [function_attributes](../runtime/function_attributes.cu)
- [ ] [Device inline function](forceinline.cu) · `sm_80`  <!-- lesson: sm80.cuda.execution.forceinline -->
  - A force-inline device function is usable from a kernel; the result checks its function semantics.
  - 先修 [thread_index](thread_index.cu)
- [ ] [Host/device/kernel function qualifiers](function_qualifiers.cu) · `sm_80`  <!-- lesson: sm80.cuda.execution.function_qualifiers -->
  - A host-device function returns the same value on both sides; a global function executes on device and invokes a device function.
  - 先修 [thread_index](thread_index.cu)
