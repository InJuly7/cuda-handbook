# CUDA Handbook

通过独立 CUDA C++ 和 inline PTX 小实验, 学习 LeetCUDA, PMPP 第四版及 Tencent/hpc-ops 中的 GPU 原语, 并行模式和必要先修.

## 学习目录

- [Ampere / SM80](sm80/README.md) - CUDA 基础, warp, 访存, 异步复制, Tensor Core.
- [Hopper / SM90](sm90/README.md) - Cluster, TMA, mbarrier, WGMMA.
- [Blackwell](blackwell/README.md) - SM100a Tensor Memory 和 SM120a block-scaled MMA.

当前共 346 个实验(SM80 285, SM90 42, Blackwell 19), 包含 CUDA C++, inline PTX 和组合实验.

- [PMPP 第四版学习目录](PMPP.md) 按完整 555 页的章节与页段链接到对应实验.
- [HPC-Ops 源码学习目录](HPC_OPS.md) 按算子和源码片段映射实验, 包含实际调用的 CUTLASS/PTX 能力.

从 [完整学习顺序](LEARNING_ORDER.md) 开始, 用 [学习进度](LEARNING.md) 记录已学. 每个 demo 只依赖 CUDA Toolkit, 标准库和共享验证头文件. SM80 每个 demo 最多 200 行, SM90 及后续阶段不限行数. 顶部元信息包含知识点, 先修 ID, 精确编译目标和官方文档.

学习顺序按先修展开, 架构分组表示进入课程的阶段. SM80 基础包括早期引入, 并仍受 SM80 与当前工具链支持的能力. SM90a, SM100a, SM120a 为不同的架构专属目标.

## 使用

```sh
python3 tools/scan.py /home/song/program/LeetCUDA
python3 tools/pmpp.py
python3 tools/hpc_ops.py check
python3 tools/learning.py find cp.async
python3 tools/learning.py index
python3 tools/learning.py check
python3 tools/run.py --stage sm80 --nvcc /path/to/nvcc
python3 tools/h20.py --stage sm90
```

也可通过 `python3 tools/h20.py --stage sm80` 使用 H20 容器验证基础实验.

HPC-Ops 上游源码扫描与逐片段校验使用 `python3 tools/hpc_ops.py scan --source /path/to/hpc-ops` 和 `python3 tools/hpc_ops.py check --source /path/to/hpc-ops`. 上游版本固定在 hpc_ops_curriculum.json 中. CUB 和 cuRAND 实验使用 CUDA Toolkit 对应组件; POSIX VMM 共享句柄实验使用 Linux 文件描述符.

单文件编译示例(target 见文件元信息):

```sh
mkdir -p codex-output/manual
nvcc -std=c++17 -gencode arch=compute_80,code=sm_80 -UNDEBUG -Iinclude sm80/cuda/execution/thread_index.cu -o codex-output/manual/demo
```

## Zed / clangd 代码跳转

安装支持 CUDA Toolkit 版本的 clangd (本地已用 clangd 23 验证), 并在项目根目录建立 `.cuda` 链接, 指向包含 CUDA Runtime, CCCL 和 cuRAND 头文件的 Toolkit 目录. 例如:

```sh
ln -s "$HOME/.local/opt/cuda-13.0" .cuda
# 或使用系统安装的 Toolkit: ln -s /usr/local/cuda .cuda
```

`compile_flags.txt` 配置头文件路径, `.clangd` 配置 CUDA 解析参数, `.zed/settings.json` 让 Zed 对 .cu/.cuh 启用 C++ clangd. 重新打开项目或运行 `editor: restart language server` 即可使用定义跳转. clangd 只用于编辑器索引, 精确 GPU 架构和编译验证仍由 demo-meta 与 NVCC 决定.

## 结果验证与代码风格

所有 host 结果验证通过 [include/verify.hpp](include/verify.hpp). 每个 CUDA 实验使用知识点对应的 kernel 名称, 例如 thread_index_kernel.

- `verify::all_equal(host, value)` 检查每个元素等于常量.
- `verify::equal(host, expected)` 对照参考数组.
- `verify::generated(host, [](int i) { return i + 1; })` 对照按索引计算的期望值.

编译时只需增加 `-Iinclude`. C++/CUDA 代码使用 cpp-handbook 同款 .clang-format, JSON 元信息独立维护. 执行 `python3 tools/style.py format` 或 `python3 tools/style.py check`, 可通过 `--clang-format` 指定格式化程序路径.

每个 demo 在自己的 .cu 文件中重复定义 `CUDA_CHECK(call)`, Driver API 实验也定义 `CUDA_DRIVER_CHECK(call)`. 调用只执行一次, 失败时报告文件, 行号和错误信息. Inline PTX 采用 LeetCUDA 风格的指令宏, 如 `CP_ASYNC_CA(dst, src, bytes)`, `LDMATRIX_X4` 和 `HMMA16816`. 各 demo 独立定义自己使用的宏.

## 验证

编译和实跑分别记录. H20 的 SM90 运行结果不能证明真实 SM80 或 Blackwell 硬件行为. Blackwell 当前仅编译验证. 工具默认使用本地 CUDA Toolkit, 可通过 --nvcc 指定路径, 产物和结果位于 codex-output/. 架构专属目标使用显式 -gencode. 动态并行, extended lambda, Driver API 实验由工具按元数据添加 -rdc=true, --extended-lambda 与 -lcuda. 详见 [验证记录](VERIFICATION.md).

需要特定硬件或系统能力的实验可在元数据中声明 may_skip. 如果所需能力缺失, demo 以状态码 77 和原因退出, 工具记录为 skipped. 例如 NVLink multicast allreduce 需要两块支持 multicast 的 GPU.

## 学习记录

修改 demo 的 learned, 主题 README, LEARNING.md 或 LEARNING_ORDER.md 的复选框, 执行 `python3 tools/learning.py progress` 同步状态. 任一处已学即同步全部. 用 `python3 tools/learning.py reset ID` 重置. 完成时间缓存在本地.

## 知识来源

`tools/scan.py` 扫描 LeetCUDA 的 Git 跟踪源码, 生成 CUDA 接口, PTX 指令和课程 ID 的对应记录. 结果是源码候选清单, 宏, 模板与库封装还需人工核实. Hopper 专题与 Blackwell FP4 案例补充了间接调用的原语.

PMPP 逐页文字扫描和整页 OCR 后生成本地覆盖记录, 原书和 OCR 文本仅保存在忽略的 codex-output/. 公开的 pmpp_curriculum.json 记录 PDF 物理页段与独立实验的关系. 已有 OCR 文本时, 可用 tools/pmpp_scan.py 生成页级记录; 如需要重新 OCR, 使用 --render-ocr(依赖 Poppler 与 Tesseract). 第三方通信库和已废弃接口不进入 SM80 原语课程.

## 参考

- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
- [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)
- [CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/)
- [CUDA Math API](https://docs.nvidia.com/cuda/cuda-math-api/)
- [CUDA Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/)
