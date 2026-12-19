# CUDA Handbook

通过独立 CUDA C++ 和 inline PTX 小实验，学习 LeetCUDA 中使用的 GPU 原语和必要先修。

## 学习目录

- [Ampere / SM80](sm80/README.md) - CUDA 基础、warp、访存、异步复制、Tensor Core.
- [Hopper / SM90](sm90/README.md) - Cluster、TMA、mbarrier、WGMMA.
- [Blackwell](blackwell/README.md) - SM100a Tensor Memory 和 SM120a block-scaled MMA.

当前共 102 个实验（SM80 79、SM90 16、Blackwell 7），包含 CUDA C++、inline PTX 和少量组合实验。

从 [完整学习顺序](LEARNING_ORDER.md) 开始，用 [学习进度](LEARNING.md) 记录已学。每个 demo 只依赖 CUDA Toolkit 和标准库，最多 200 行。顶部元信息包含知识点、先修 ID、精确编译目标和官方文档。

学习顺序按先修展开，架构分组表示进入课程的阶段。SM80 基础也包括早期架构已有的能力。SM90a、SM100a、SM120a 为不同的架构专属目标。

## 使用

```sh
python3 tools/scan.py /home/song/program/LeetCUDA
python3 tools/learning.py find cp.async
python3 tools/learning.py index
python3 tools/learning.py check
python3 tools/run.py --stage sm80 --nvcc /path/to/nvcc
python3 tools/h20.py --stage sm90
```

也可通过 `python3 tools/h20.py --stage sm80` 使用 H20 容器验证基础实验。

单文件编译示例（target 见文件元信息）：

```sh
mkdir -p codex-output/manual
nvcc -std=c++17 -gencode arch=compute_80,code=sm_80 -UNDEBUG sm80/cuda/execution/thread_index.cu -o codex-output/manual/demo
```

## 验证

编译和实跑分别记录。H20 的 SM90 运行结果不能证明真实 SM80 或 Blackwell 硬件行为。Blackwell 当前仅编译验证。工具默认使用本地 CUDA Toolkit，可通过 --nvcc 指定路径，产物和结果位于 codex-output/。架构专属目标使用显式 -gencode。详见 [验证记录](VERIFICATION.md)。

## 学习记录

修改 demo 的 learned、主题 README、LEARNING.md 或 LEARNING_ORDER.md 的复选框，执行 `python3 tools/learning.py progress` 同步状态。任一处已学即同步全部。用 `python3 tools/learning.py reset ID` 重置。完成时间缓存在本地。

## 知识来源

`tools/scan.py` 扫描 LeetCUDA 的 Git 跟踪源码，生成 CUDA 接口、PTX 指令和课程 ID 的对应记录。结果是源码候选清单，宏、模板与库封装还需人工核实。Hopper 专题与 Blackwell FP4 案例补充了间接调用的原语。

## 参考

- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
- [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)
- [CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/)
- [CUDA Math API](https://docs.nvidia.com/cuda/cuda-math-api/)
- [CUDA Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/)
