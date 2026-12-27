---
name: cuda-handbook-maintainer
description: 从 LeetCUDA, PMPP 和 HPC-Ops 提炼 CUDA C++ 和 PTX 原语, 组合实验, 维护 Ampere, Hopper, Blackwell 独立实验与学习进度.
---

1. 读取 AGENTS.md, curriculum.json 和相关 demo. 用 `python3 tools/scan.py /home/song/program/LeetCUDA` 提取本地调用线索, 人工核实调用及先修, 对照 NVIDIA CUDA 和 PTX 文档. 同一原语的类型, 形状, 缓存等变体记录在 variants; 语义不同可独立成课.
   PMPP 先逐页提取正文与 OCR 图中代码, 对照 pmpp_curriculum.json 和已有原语, 记录 PDF 物理页码. 用 tools/pmpp_scan.py 生成本地页级覆盖记录 (需要重新 OCR 时使用 --render-ocr). SM80 仅加入仍兼容 SM80 和当前工具链的能力, 排除废弃接口. 独立编写示例, 原书及摘录仅放 codex-output/.
   HPC-Ops 用 tools/hpc_ops.py scan --source PATH 扫描固定版本, 将第一方 CUDA/C++ 源码的长 kernel 按数据移动, 同步, 计算, 调度和写回等阶段拆分, 在 hpc_ops_curriculum.json 记录行号与实验 ID. 内嵌 CUTLASS 提炼实际调用的能力. 用 tools/hpc_ops.py check --source PATH 核对覆盖和源码哈希.
2. 目录按 sm80, sm90, blackwell 分阶段, 阶段内按 cuda/ptx 和主题组织. 旧架构已有且 SM80 支持的基础接口放 sm80. sm90a, sm100a, sm120a 等精确目标写在 target 字段, 不假定架构专属指令前向兼容.
3. 每个 .cu 独立编译运行, 仅 SM80 限制全文件最多 200 行, SM90 及后续阶段不限行数, 使用聚焦当前知识点的中文代码注释. demo-meta 记录稳定 ID, 原语, 含义, 断言验证的知识点, 先修, 目标, 官方来源. 组合实验链接已学原语; 不可分割的异步协议在同一文件演示. 只依赖 CUDA Toolkit, 标准库和 include/verify.hpp. Host 结果使用 verify 接口, 编译加 -Iinclude. 在每个 demo 中独立重复定义 CUDA_CHECK/CUDA_DRIVER_CHECK 和 LeetCUDA 风格的指令宏(如 CP_ASYNC_CA, HMMA16816), 保留 PTX 操作数约束和 memory clobber. Kernel 名称与知识点对应. 全项目使用半角符号, 正文按 .clang-format 格式化, 保持元信息 JSON 有效.
  注释直接写操作主体, 参数取值和结果. 需要区分作用域时, 写清哪个线程或 CTA 发起操作, 哪个 CTA 接收数据, 省去泛指示例的开场语.
   所有 demo 的宏都在 `#define` 正上方按以下格式写中文注释, 包括 CUDA_CHECK 等辅助宏.
     1. 首行写完整 PTX 指令原语 (含修饰符和操作数) 和一句简短用途. 辅助宏写宏签名和简短用途.
     2. 第二行用实际形参名说明操作过程和结果, 包括适用的数据流, 状态变化或完成条件.
     3. 从第三行起按宏形参声明顺序每行介绍一个参数, 对齐各行说明. PTX 参数标明实际操作数编号和约束, 如 `dst (%0, "r")`, 并说明用途及适用的位宽, 地址空间, 对齐或立即数要求. 无参宏只写前两行.
4. 新实验 learned=false, 增加已有实验代码后运行 `python3 tools/learning.py reset ID`. 用 index 生成主题 README, index.json, LEARNING_ORDER.md 和 LEARNING.md; progress 合并三处学习标记并记录完成时间. 查找原语用 find.
5. 运行 `python3 tools/style.py check`, `python3 tools/learning.py check` 和 `python3 -m unittest discover -s tests`. 用 `python3 tools/run.py` 按精确目标编译. H20 用 `python3 tools/h20.py --stage sm80` 或 `--stage sm90`, 默认 ssh h20, 容器 song-ncu, 自动使用独立临时目录. SM80 可在 SM90 上以兼容目标重编译验证, 结果明确标为 H20; Blackwell 只做编译验证直到有相应 GPU. 验证报告放 codex-output/.
