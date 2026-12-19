"""Validate and render the PMPP chapter-to-lesson curriculum."""
import json
from collections import defaultdict

from catalog import ROOT, load

MAP = "pmpp_curriculum.json"
PAGE = "PMPP.md"


def validate(data, lessons):
    pages = data["source"]["pdf_pages"]
    groups = data["groups"]
    expected = 1
    by_id = {item["id"]: item for item in lessons}
    coverage = defaultdict(set)
    for group in groups:
        first, last = group["first"], group["last"]
        if first != expected or not first <= last <= pages:
            raise ValueError(f"PMPP page gap/overlap: expected {expected}, got {first}-{last}")
        if group["scope"] not in {"lesson", "concept", "context"} or not group["summary"]:
            raise ValueError(f"Invalid PMPP group at page {first}")
        if group["scope"] == "lesson" and not group["lessons"]:
            raise ValueError(f"No lesson for PMPP page {first}")
        if len(group["lessons"]) != len(set(group["lessons"])):
            raise ValueError(f"Duplicate PMPP lesson at page {first}")
        for key in group["lessons"]:
            if key not in by_id or by_id[key]["stage"] != "sm80":
                raise ValueError(f"Invalid PMPP lesson {key}")
            coverage[key].update(range(first, last + 1))
        expected = last + 1
    if expected != pages + 1:
        raise ValueError("PMPP final page is missing")
    for item in lessons:
        if "pmpp_pdf_pages" in item:
            anchors = item["pmpp_pdf_pages"]
            if not anchors or not set(anchors) <= coverage[item["id"]]:
                raise ValueError(f"Unmapped PMPP page anchor: {item['id']}")
    return groups, by_id


def navigation(root, lessons):
    data = json.loads((root / MAP).read_text())
    groups, by_id = validate(data, lessons)
    connected = {key for group in groups for key in group["lessons"]}
    new = sum("pmpp_pdf_pages" in item for item in lessons)
    result = [
        "# PMPP 第四版学习目录",
        "",
        f"共 {data['source']['pdf_pages']} 个 PDF 物理页, 关联 {len(connected)} 个 SM80 实验, 其中新增 {new} 个.",
        "",
        "页码按所提供 PDF 的物理页(从 1 开始), 与印刷页码可能不同.",
        "这里的链接与全书 [学习进度](LEARNING.md) 共用同一份 demo.",
        "",
        "兼容范围为 SM80 可用的 CUDA C++, 运行时, 驱动 API 和组合模式."
        "书中已废弃的设备端 cudaDeviceSynchronize, 多设备 cooperative launch 等不建立实验."
        "历史架构背景, 外部 MPI/cuDNN 接口只作知识定位."
        " [CDP2](https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/04-special-topics/dynamic-parallelism.html)"
        " - [CUDA 13.0 Release Notes](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html)",
        "",
        "完整章节内的连续页段在下方列出. concept 表示原理与相关可运行实验,"
        "context 表示前置背景, 外部库, 习题导航或索引.",
        "",
    ]
    chapter = None
    for group in groups:
        if chapter != group["chapter"]:
            chapter = group["chapter"]
            heading = f"第 {chapter} 章" if chapter.isdigit() else {"Front": "前置内容", "A": "附录 A", "Index": "索引"}.get(chapter, chapter)
            result.extend([f"## {heading}", ""])
        first, last = group["first"], group["last"]
        result.append(f"- **PDF {first}-{last}** - {group['summary']} ({group['scope']})")
        if group["lessons"]:
            links = [f"[{by_id[key]['title']}]({by_id[key]['path']})" for key in group["lessons"]]
            result.append("  - " + " - ".join(links))
        if group.get("note"):
            result.append("  - " + group["note"])
    return "\n".join(result).rstrip() + "\n"


def main():
    _, lessons = load()
    expected = navigation(ROOT, lessons)
    path = ROOT / PAGE
    if not path.exists() or path.read_text() != expected:
        raise SystemExit("PMPP navigation is stale; run tools/learning.py index")
    print("PMPP page coverage and navigation verified")


if __name__ == "__main__":
    main()
