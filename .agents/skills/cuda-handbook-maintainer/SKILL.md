---
name: cuda-handbook-maintainer
description: 从 LeetCUDA 的真实调用提炼 CUDA C++ 和 PTX 原语，维护 Ampere、Hopper、Blackwell 独立实验与学习进度。
---

1. 读取 AGENTS.md、curriculum.json 和相关 demo. 用 `python3 tools/scan.py /home/song/program/LeetCUDA` 提取本地调用线索, 人工核实调用及先修, 对照 NVIDIA CUDA 和 PTX 文档. 同一原语的类型、形状、缓存等变体记录在 variants; 语义不同可独立成课.
2. 目录按 sm80、sm90、blackwell 分阶段, 阶段内按 cuda/ptx 和主题组织. 旧架构已有且 SM80 支持的基础接口放 sm80. sm90a、sm100a、sm120a 等精确目标写在 target 字段, 不假定架构专属指令前向兼容.
3. 每个 .cu 独立编译运行, 全文件最多 200 行, 无中文代码注释. demo-meta 记录稳定 ID、原语、含义、断言验证的知识点、先修、目标、官方来源. 组合实验链接已学原语; 不可分割的异步协议在同一文件演示. 只依赖 CUDA Toolkit 和标准库.
4. 新实验 learned=false, 增加已有实验代码后运行 `python3 tools/learning.py reset ID`. 用 index 生成主题 README、index.json、LEARNING_ORDER.md 和 LEARNING.md; progress 合并三处学习标记并记录完成时间. 查找原语用 find.
5. 运行 `python3 tools/learning.py check` 和 `python3 -m unittest discover -s tests`. 用 `python3 tools/run.py` 按精确目标编译. H20 用 `python3 tools/h20.py --stage sm80` 或 `--stage sm90`, 默认 ssh h20, 容器 song-ncu, 自动使用独立临时目录. SM80 可在 SM90 上以兼容目标重编译验证, 结果明确标为 H20; Blackwell 只做编译验证直到有相应 GPU. 验证报告放 codex-output/.
