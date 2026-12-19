# 验证记录

2026-12-20, 102 个独立实验.

| 阶段 | 实验数 | 精确编译目标 | 编译 | GPU 实跑 |
| --- | ---: | --- | --- | --- |
| Ampere | 79 | sm_80 | 79/79 | H20 重编译 sm_90 后 79/79 |
| Hopper | 16 | sm_90, sm_90a | 16/16 | H20 16/16 |
| Blackwell | 7 | sm_100a, sm_120a | 7/7 | 待对应 GPU |

- 本地 NVCC 13.0.88 编译 Ampere 和 Blackwell, H20 容器 NVCC 12.8.93 编译运行 Hopper 与 Ampere 兼容测试.
- H20-3e, 计算能力 9.0, 驱动 580.105.08.
- 检查了 `setmaxnreg` 的 SASS, 存在真实分配与释放指令 `USETMAXREG.TRY_ALLOC.CTAPOOL` 和 `USETMAXREG.DEALLOC.CTAPOOL`.
- 四组验证报告的源码 SHA-256 与交付源码匹配. 学习状态独立, 初始均为未学习.
- 没有真实 SM80 GPU 的实跑记录. Blackwell 的断言尚未经过 GPU 实跑.

## 本地报告

- `codex-output/final-sm80/results.json`
- `codex-output/final-blackwell/results.json`
- `codex-output/h20-verified/codex-output/final-h20-sm80/results.json`
- `codex-output/h20-verified/codex-output/final-h20-sm90/results.json`

## LeetCUDA 提取记录

扫描 223 个 Git 跟踪的 C/C++/CUDA/PTX 源文件.

| 候选类别 | 总数 | 已关联课程 | 排除 |
| --- | ---: | ---: | ---: |
| CUDA 调用及限定符 | 88 | 79 | 9 |
| 字面 PTX 指令 | 36 | 34 | 2 |

排除项包括 HIP/AMD 内建函数, 通用编译器内建函数, 以及两处不符合当前官方 PTX 语法的上游宏. 详见本地 `codex-output/source/leet_cuda.json`. 扫描覆盖候选调用, 间接库接口与模板的语义由人工补充核实.

## 复验

```sh
python3 tools/learning.py check
python3 -m unittest discover -s tests
python3 tools/run.py --stage sm80 --nvcc /path/to/nvcc
python3 tools/run.py --stage blackwell --nvcc /path/to/nvcc
python3 tools/h20.py --stage sm80
python3 tools/h20.py --stage sm90
```

## PMPP 第四版扩展 (2026-12-20)

提供的完整 PDF 共 555 个物理页, 已逐页提取文字及渲染 OCR. 封面是唯一两种文本提取均为空的页, 已视觉核实. 101 个连续页段完整覆盖全部页码, 映射 133 个 SM80 实验. 101 个字面 API/符号候选中 70 个关联课程, 31 个为外部接口, 排除项或 OCR 噪声, 未留未映射候选.

新增 108 个独立 SM80 实验(43 个 CUDA 原语/接口实验, 65 个组合实验). 最长 107 行, 首次学习状态均为未学习.

| 阶段 | 当前总数 | 精确目标编译 | GPU 实跑 |
| --- | ---: | ---: | --- |
| Ampere | 187 | 187/187 | H20 重编译 sm_90 后 187/187 |
| Hopper | 16 | 16/16 | H20 16/16 |
| Blackwell | 7 | 7/7 | 待对应 GPU |

新增 108 个 demo 均经 NVCC 13.0.88 以 sm_80 编译, 并经 song-ncu 容器的 NVCC 12.8.93 在 H20(sm_90)实跑通过. 逐项核对验证报告中的源码 SHA-256. P2P 查询在单卡 H20 上运行, 实际跨 GPU 传输没有验证. MPI/cuDNN 依赖和已移除接口没有作为本次新增课程.

本地证据:

- codex-output/pmpp/page_coverage.json - 555 个逐页记录, 字面候选和覆盖关系.
- codex-output/pmpp/compile-verified.json - 新增实验精确目标编译证据.
- codex-output/pmpp/h20-verified.json - 新增实验 H20 实跑证据.

使用 tools/pmpp.py 验证 PMPP 页码映射, tools/learning.py index 自动生成 PMPP.md. 原始 PDF 与 OCR 仅保存于本地.

## 统一代码风格

- 全部 210 个实验使用 include/verify.hpp 做 host 结果验证, 保留原有设备端断言和 CPU 参考计算.
- 204 个 kernel 使用与知识点对应的名称, 无重复的 kernel 名称.
- .clang-format 与 cpp-handbook 原文件逐字节一致, 全部 210 个 CUDA 正文及共享头文件通过 clang-format 19.1.7 检查. 全仓库半角符号检查通过.
- 210/210 精确目标编译通过. SM80 兼容实验 187/187 与 Hopper 16/16 在 H20 运行通过. Blackwell 7 个仍仅编译验证.
- 8 项工具及 C++ 头文件测试通过. 头文件的 release build 验证包含失败路径.
- 当前源码和头文件的 SHA-256 与下列最终报告匹配, 学习状态保持原值.

本地最终报告位于 codex-output/style/:

- compile-all/results.json
- h20-sm80/results.json
- h20-sm90/results.json

## LeetCUDA 风格的独立宏 (2026-12-20)

- 全部 210 个 demo 独立定义 CUDA_CHECK, 6 个 Driver API demo 独立定义 CUDA_DRIVER_CHECK. 33 个含 inline PTX 的 demo 使用指令命名宏, 宏均在各自 .cu 文件中定义.
- CUDA 检查宏成功路径, 单次求值, 失败退出和文件行号诊断通过本地 C++ 模拟测试. 最长 demo 为 135 行. 学习元信息保持原值.
- 210/210 按精确目标编译通过. H20 上 187/187 个 SM80 兼容实验重编译为 sm_90 并运行通过, 16/16 个 Hopper 实验运行通过. Blackwell 7/7 仅编译验证.
- 源码及验证头文件 SHA-256 与本地最终报告逐项匹配. 格式, 课程目录, PMPP 覆盖和 8 项单元测试全部通过.

本地最终报告位于 codex-output/macros/:

- compile-all/results.json
- h20-sm80/results.json
- h20-sm90/results.json

## HPC-Ops 源码扩展 (2026-12-20)

上游固定版本 9d3e7caf2cb1553eead7a93a50a1640a649ebb2f. 扫描自研 C/C++ 源码 134 个文件(含全部 68 个 .cu/.cuh), 共 40066 行, 逐片段记录 956 个连续行段. 847 个行段关联实验, 109 个为构建, 接口, 静态配置或调试上下文. 82 个字面 CUDA 调用候选与 44 个 PTX 候选中, 125 个关联实验, brkpt 为故意触发的调试陷阱. 同时扫描 822 个内嵌 CUTLASS 源码文件, 对实际引用的指令 atom, 布局及同步接口建立 57 条依赖映射. 详见 HPC_OPS.md 和 hpc_ops_curriculum.json.

新增 136 个独立 demo, 其中 SM80 98, Hopper 26, Blackwell 12. 最长新实验 164 行, 原有 210 个实验源码保持原值, 新实验学习状态为未学习. 全部实验均按 LeetCUDA 风格独立定义所需宏.

| 阶段 | 总数 | 精确目标编译 | GPU 实跑 |
| --- | ---: | ---: | --- |
| Ampere | 285 | 285/285 | H20 重编译 sm_90 后 285/285 |
| Hopper | 42 | 42/42 | H20 41/41, 1 个双 GPU multicast 跳过 |
| Blackwell | 19 | 19/19 | 待对应 GPU |

NVCC 13.0.88 按精确目标编译 346/346. 本地精简工具链补充 NVIDIA cuRAND 10.4.0.35 头文件. H20 容器 CUDA 12.8.93 共实跑通过 326 个, multicast 需要两块支持 NVLink multicast 的 GPU, 单卡 H20 已验证其能力检测和跳过路径. Blackwell 仅编译验证. 两个最终 API 细化实验在全量验证后另外重编译和实跑, 最终报告逐项匹配当前源码与验证头文件 SHA-256.

源码片段, 字面调用, 实际 CUTLASS atom 和 SHA-256 校验通过, 课程/PMPP 覆盖检查, 格式检查与 8 项单元测试通过. 最终本地证据位于 codex-output/hpc-ops/:

- inventory.json - 上游源码扫描记录.
- final-compile.json - 346 个精确编译结果.
- final-h20-sm80.json - 285 个 SM80 兼容实跑结果.
- final-h20-sm90.json - 42 个 Hopper 编译及实跑/跳过结果.
