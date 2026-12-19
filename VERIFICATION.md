# 验证记录

2026-12-20，102 个独立实验。

| 阶段 | 实验数 | 精确编译目标 | 编译 | GPU 实跑 |
| --- | ---: | --- | --- | --- |
| Ampere | 79 | sm_80 | 79/79 | H20 重编译 sm_90 后 79/79 |
| Hopper | 16 | sm_90, sm_90a | 16/16 | H20 16/16 |
| Blackwell | 7 | sm_100a, sm_120a | 7/7 | 待对应 GPU |

- 本地 NVCC 13.0.88 编译 Ampere 和 Blackwell，H20 容器 NVCC 12.8.93 编译运行 Hopper 与 Ampere 兼容测试。
- H20-3e，计算能力 9.0，驱动 580.105.08。
- 检查了 `setmaxnreg` 的 SASS，存在真实分配与释放指令 `USETMAXREG.TRY_ALLOC.CTAPOOL` 和 `USETMAXREG.DEALLOC.CTAPOOL`。
- 四组验证报告的源码 SHA-256 与交付源码匹配。学习状态独立，初始均为未学习。
- 没有真实 SM80 GPU 的实跑记录。Blackwell 的断言尚未经过 GPU 实跑。

## 本地报告

- `codex-output/final-sm80/results.json`
- `codex-output/final-blackwell/results.json`
- `codex-output/h20-verified/codex-output/final-h20-sm80/results.json`
- `codex-output/h20-verified/codex-output/final-h20-sm90/results.json`

## LeetCUDA 提取记录

扫描 223 个 Git 跟踪的 C/C++/CUDA/PTX 源文件。

| 候选类别 | 总数 | 已关联课程 | 排除 |
| --- | ---: | ---: | ---: |
| CUDA 调用及限定符 | 88 | 79 | 9 |
| 字面 PTX 指令 | 36 | 34 | 2 |

排除项包括 HIP/AMD 内建函数、通用编译器内建函数，以及两处不符合当前官方 PTX 语法的上游宏。详见本地 `codex-output/source/leet_cuda.json`。扫描覆盖候选调用，间接库接口与模板的语义由人工补充核实。

## 复验

```sh
python3 tools/learning.py check
python3 -m unittest discover -s tests
python3 tools/run.py --stage sm80 --nvcc /path/to/nvcc
python3 tools/run.py --stage blackwell --nvcc /path/to/nvcc
python3 tools/h20.py --stage sm80
python3 tools/h20.py --stage sm90
```
