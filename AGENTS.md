# CUDA Handbook 维护约定

优先使用 .agents/skills/cuda-handbook-maintainer/SKILL.md.

- 以 SM80, SM90, Blackwell 为三阶段课程. 基础知识按首次进入本课程的阶段分类; 指令的精确编译目标见 demo-meta.
- 仅 SM80 的 .cu 文件限 200 行, 包括组合实验, 元数据, 空行和代码. SM90 及后续阶段不限行数. 代码注释使用中文, 聚焦当前实验的知识点. 一个实验只引入一个明确原语或一个不可分割的同步协议.
- 针对当前 demo 的补充正确与错误写法放在相关函数体的最后 (设备端示例放在核函数体内), 分别使用 /* ... */ 块注释, 标明适用条件或错误原因. 错误示例不参与正常 demo 的编译或执行; 编译或链接错误须在独立临时源码中实际验证, 按错误原因, 编译器版本及实测诊断, 错误代码段的顺序记录. 可编译但存在运行期错误的示例单独编译确认, 标明编译结果及运行期错误原因, 不执行未定义行为, 不伪造编译报错. 临时源码及诊断日志放在 codex-output/.
- 原语来自 LeetCUDA, PMPP 第四版, Tencent/hpc-ops 及其必要先修, 通过 NVIDIA 官方文档确认. 学习内容使用独立 CUDA C++ 和 inline PTX, 依赖 CUDA Toolkit, 标准库和共享验证头文件 include/verify.hpp. POSIX VMM 共享句柄实验使用 Linux 文件描述符.
- Host 结果使用 include/verify.hpp 的 verify::all_equal, equal, generated, check_indices 等接口验证; 设备端断言保留 assert. CUDA/Driver API 使用本文件的 CUDA_CHECK/CUDA_DRIVER_CHECK 宏检查, 每次调用只执行一次并在失败时报告文件和行号. Inline PTX 使用 LeetCUDA 风格的指令命名宏, 如 CP_ASYNC_CA 和 LDMATRIX_X4. 每个 demo 独立重复定义所需宏, 即使其他 demo 已经定义过. 优先使用一 warp, 协议需要更多线程时在元数据说明.
- 注释直接写操作主体, 参数取值和结果. 需要区分作用域时, 写清哪个线程或 CTA 发起操作, 哪个 CTA 接收数据, 省去泛指示例的开场语.
- 所有 demo 的宏都在 `#define` 正上方按以下格式写中文注释, 包括 CUDA_CHECK 等辅助宏.
  1. 首行写完整 PTX 指令原语 (含修饰符和操作数) 和一句简短用途. 辅助宏写宏签名和简短用途.
  2. 第二行用实际形参名说明操作过程和结果, 包括适用的数据流, 状态变化或完成条件.
  3. 从第三行起按宏形参声明顺序每行介绍一个参数, 对齐各行说明. PTX 参数标明实际操作数编号和约束, 如 `dst (%0, "r")`, 并说明用途及适用的位宽, 地址空间, 对齐或立即数要求. 无参宏只写前两行.
- 核函数内说明当前实验的参数取值, 数据流和结果.
- ldmatrix, mma 等涉及 warp 矩阵片段的指令, 在核函数的实际调用附近绘制完整的行列坐标与 lane 寄存器布局图. 明确 T0~T31 的分布, 寄存器编号, packed 寄存器的 .l/.h 位置, 以及输入和输出片段的区别; 按 NVIDIA PTX ISA 核对布局.
- 矩阵访存先用独立变量计算行列坐标, 再计算地址或访问元素. 按 ld/st_smem/gmem_矩阵名_r/c 命名坐标, 如 ld_smem_Q_r, ld_smem_Q_c 和 st_gmem_O_r, st_gmem_O_c; 矩阵批次索引单独命名.
- 维护稳定 ID, 先修, 官方链接和学习进度. 验证证据和本地上游分析放在 codex-output/.
- PMPP 使用 PDF 物理页码记录出处. 逐页提取正文及图中代码, 用 pmpp_curriculum.json 维护覆盖范围, 新实验 demo-meta 的 pmpp_pdf_pages 记录代表页码. 原书和提取结果仅保留在 codex-output/. SM80 阶段只加入 SM80 与当前 CUDA 工具链兼容的能力; 已废弃或不兼容的接口记录排除原因与现代替代方式.
- HPC-Ops 固定上游 commit, 扫描全部第一方 CUDA/C++ 源码并按函数和数据流阶段拆分长 kernel. hpc_ops_curriculum.json 维护源码行号, 知识点, 实验 ID 和实际调用的 CUTLASS 能力, 用 tools/hpc_ops.py check 校验. 内嵌 CUTLASS 的未调用实现保留在依赖扫描记录中.
- Kernel 使用与知识点对应的具体名称, 多个 kernel 用职责区分. 全项目符号使用半角; C++/CUDA 正文使用 cpp-handbook 的 .clang-format, JSON 元信息保持有效. 执行 python3 tools/style.py check 检查格式和符号.
