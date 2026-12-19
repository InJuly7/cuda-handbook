# CUDA Handbook 维护约定

优先使用 .agents/skills/cuda-handbook-maintainer/SKILL.md。

- 以 SM80, SM90, Blackwell 为三阶段课程. 基础知识按首次进入本课程的阶段分类; 指令的精确编译目标见 demo-meta.
- 每个独立 .cu 文件包含元数据、空行和代码在内最多 200 行. 不写中文代码注释. 一个实验只引入一个明确原语或一个不可分割的同步协议. 组合实验也受 200 行限制.
- 原语来自 LeetCUDA 的实际调用及其必要先修, 通过 NVIDIA 官方文档确认. 学习内容使用独立 CUDA C++ 和 inline PTX, 只依赖 CUDA Toolkit 和标准库.
- 使用 assert 验证结果, CUDA/Driver API 调用先执行再检查. 优先使用一 warp, 协议需要更多线程时在元数据说明.
- 维护稳定 ID、先修、官方链接和学习进度. 验证证据和本地上游分析放在 codex-output/.
