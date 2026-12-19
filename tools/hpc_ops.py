"""Inventory the pinned HPC-Ops source and validate its lesson-by-fragment map."""
import argparse
import collections
import hashlib
import json
import re
import subprocess
from pathlib import Path

from catalog import ROOT, load

MAP = "hpc_ops_curriculum.json"
PAGE = "HPC_OPS.md"
SUFFIXES = {".cu", ".cuh", ".cc", ".cpp", ".h", ".hpp", ".inl", ".ptx"}
CALL = re.compile(r"\b((?:__(?!global__|device__|host__)\w+|(?:cuda|cu)[A-Z]\w+|atomic[A-Z]\w+|curand_\w+))\s*(?:<[^<>\n]*>)?\s*\(")
ASM_TEMPLATE = re.compile(r'\b(?:asm|__asm__)\s*(?:volatile\s*)?\(\s*((?:"(?:\\.|[^"\\])*"\s*)+)', re.S)
STRING = re.compile(r'"((?:\\.|[^"\\])*)"')
PTX = re.compile(r'(?<![\w.])([a-z][\w]*(?:\.[\w:]+)+|brkpt)(?=\s|;)')
# Keep quoted strings and physical line numbers when removing comments.
COMMENTS = re.compile(r'''("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|//[^\n]*|/\*.*?\*/''', re.S)
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.M)


def source_code(source):
    return COMMENTS.sub(lambda match: match[1] or "\n" * match[0].count("\n"), source)


def inventory(source_root):
    revision = subprocess.check_output(["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True).strip()
    paths = subprocess.check_output(["git", "-C", str(source_root), "ls-files"], text=True).splitlines()
    records = {}
    for name in paths:
        path = source_root / name
        if path.suffix not in SUFFIXES:
            continue
        content = path.read_bytes()
        source = source_code(content.decode("utf-8", errors="replace"))
        instructions = collections.Counter()
        if path.suffix == ".ptx":
            instructions.update(PTX.findall(source))
        else:
            for template in ASM_TEMPLATE.findall(source):
                assembly = "".join(STRING.findall(template)).replace(r"\n", " ").replace(r"\t", " ")
                instructions.update(PTX.findall(assembly))
        records[name] = {
            "lines": len(content.splitlines()),
            "sha256": hashlib.sha256(content).hexdigest(),
            "calls": dict(sorted(collections.Counter(CALL.findall(source)).items())),
            "ptx": dict(sorted(instructions.items())),
            "includes": sorted(set(INCLUDE.findall(source))),
            "vendored": name.startswith("3rd/"),
        }
    return {"repository": "Tencent/hpc-ops", "revision": revision, "files": records}


def navigation(mapping, lessons):
    by_id = {item["id"]: item for item in lessons}
    own = mapping["files"]
    lines = [
        "# HPC-Ops 源码学习索引", "",
        f"上游版本 [{mapping['revision'][:12]}](https://github.com/Tencent/hpc-ops/tree/{mapping['revision']}).",
        "",
        "每个源码片段的行号和对应实验见下方. 长 kernel 按调度, 数据移动, 同步, 计算和写回等阶段拆分. "
        "已存在的知识点关联现有实验, 新知识点增加独立 CUDA demo.",
        "完整的片段知识点, 全部关联课程, 命中符号, 字面原语及排除项见 [hpc_ops_curriculum.json](hpc_ops_curriculum.json).",
        "",
        f"- 自研 C/C++ 源码 {len(own)} 个文件, 共 {sum(len(f['fragments']) for f in own)} 个源码片段.",
        f"- 本轮新增 {len(mapping['new_lessons'])} 个实验.",
        f"- 内嵌 CUTLASS 扫描 {mapping['vendor']['source_files']} 个 C/C++ 源码文件, 实际使用的依赖能力在下方单列.",
        "",
        "## 算子学习入口", "",
    ]
    for family, ids in mapping["families"].items():
        lines.extend([f"<details><summary>{family}</summary>", ""])
        for key in ids:
            if key not in mapping["new_lessons"]:
                continue
            item = by_id[key]
            lines.append(f"- [{item['title']}]({item['path']}) ({item['target']})")
        lines.extend(["", "</details>", ""])
    lines.extend(["## 自研源码逐片段映射", ""])
    for file in own:
        path = file["path"]
        lines.extend([f"<details><summary>{path} ({len(file['fragments'])} fragments)</summary>", ""])
        for fragment in file["fragments"]:
            start, end = fragment["start"], fragment["end"]
            url = f"https://github.com/Tencent/hpc-ops/blob/{mapping['revision']}/{path}#L{start}-L{end}"
            links = ", ".join(f"[{by_id[key]['title']}]({by_id[key]['path']})" for key in fragment["lessons"][:3])
            if len(fragment["lessons"]) > 3:
                links += f" (+{len(fragment['lessons']) - 3}, 见完整映射)"
            note = fragment["concept"]
            if fragment.get("context"):
                note += " (构建/接口上下文)"
            lines.append(f"- [L{start}-L{end}]({url}) {note}" + (f" - {links}" if links else ""))
        lines.extend(["", "</details>", ""])
    lines.extend(["## 实际调用的 CUTLASS / CuTe 能力", ""])
    for item in mapping["vendor"]["used_dependencies"]:
        links = ", ".join(f"[{by_id[key]['title']}]({by_id[key]['path']})" for key in item["lessons"])
        source = f"https://github.com/Tencent/hpc-ops/blob/{mapping['revision']}/{item['path']}#L{item['start']}-L{item['end']}"
        lines.append(f"- [{item['symbols']}]({source}) - {links}")
    return "\n".join(lines).rstrip() + "\n"


def validate(mapping, lessons, source_root=None):
    keys = {item["id"] for item in lessons}
    mapped = set()
    files = set()
    for file in mapping["files"]:
        path = file["path"]
        if path in files or path.startswith("3rd/"):
            raise ValueError(f"invalid source entry {path}")
        files.add(path)
        next_line = 1
        for part in file["fragments"]:
            if part["start"] != next_line or part["end"] < part["start"]:
                raise ValueError(f"{path}: gap or overlap at line {next_line}")
            next_line = part["end"] + 1
            if not part["concept"] or not set(part["lessons"]) <= keys:
                raise ValueError(f"{path}:{part['start']}: invalid concept or lesson")
            if not part["lessons"] and not part.get("context"):
                raise ValueError(f"{path}:{part['start']}: CUDA fragment has no lesson")
            for anchor in part.get("anchors", []):
                if not part["start"] <= anchor["line"] <= part["end"] or not set(anchor["lessons"]) <= set(part["lessons"]):
                    raise ValueError(f"{path}:{part['start']}: invalid anchor")
            if bounds := part.get("enclosing_function"):
                if not 1 <= bounds[0] <= part["start"] <= part["end"] <= bounds[1] <= file["lines"]:
                    raise ValueError(f"{path}:{part['start']}: invalid enclosing function")
            mapped.update(part["lessons"])
        if next_line != file["lines"] + 1:
            raise ValueError(f"{path}: incomplete line coverage")
    family_lessons = {key for group in mapping["families"].values() for key in group}
    for item in mapping["vendor"]["used_dependencies"]:
        if not set(item["lessons"]) <= keys or not item["lessons"]:
            raise ValueError(f"invalid vendor mapping {item['path']}")
        mapped.update(item["lessons"])
    if not set(mapping["new_lessons"]) <= mapped or not set(mapping["new_lessons"]) <= family_lessons:
        raise ValueError("new lessons missing source trace or navigation")
    if not family_lessons <= keys:
        raise ValueError("unknown lesson in family navigation")
    for category, entries in mapping["literal_coverage"].items():
        for symbol, entry in entries.items():
            ids = entry.get("lessons", [])
            if entry["count"] < 1 or not set(ids) <= keys or not (ids or entry.get("excluded")):
                raise ValueError(f"unmapped {category}: {symbol}")
    if source_root is not None:
        actual = inventory(source_root)
        if actual["revision"] != mapping["revision"]:
            raise ValueError("source checkout does not match pinned revision")
        own_files = {p for p, record in actual["files"].items() if not record["vendored"]}
        if files != own_files:
            raise ValueError(f"source file difference: {sorted(files ^ own_files)}")
        used_atoms = set()
        for file in mapping["files"]:
            actual_file = actual["files"][file["path"]]
            if (file["lines"], file["sha256"]) != (actual_file["lines"], actual_file["sha256"]):
                raise ValueError(f"source changed: {file['path']}")
            lines = (source_root / file["path"]).read_text(errors="replace").splitlines()
            used_atoms.update(re.findall(r"\bSM(?:75|80|90|100|120)_[A-Za-z0-9_]+\b", "\n".join(lines)))
            for part in file["fragments"]:
                for anchor in part.get("anchors", []):
                    line = lines[anchor["line"] - 1]
                    if anchor["symbol"].lower() not in line.lower():
                        raise ValueError(f"invalid source anchor {file['path']}:{anchor['line']}: {anchor['symbol']}")
        for category, entries in mapping["literal_coverage"].items():
            counts = collections.Counter()
            for path in files:
                counts.update(actual["files"][path][category])
            if dict(counts) != {symbol: entry["count"] for symbol, entry in entries.items()}:
                raise ValueError(f"source literal inventory differs: {category}")
        if sum(record["vendored"] for record in actual["files"].values()) != mapping["vendor"]["source_files"]:
            raise ValueError("vendor inventory count differs")
        for dep in mapping["vendor"]["used_dependencies"]:
            if dep["path"] not in actual["files"] or not 1 <= dep["start"] <= dep["end"] <= actual["files"][dep["path"]]["lines"]:
                raise ValueError(f"invalid vendor source range {dep['path']}")
        mapped_atoms = {dep["symbols"] for dep in mapping["vendor"]["used_dependencies"]}
        if not used_atoms <= mapped_atoms:
            raise ValueError(f"unmapped CUTLASS atoms: {sorted(used_atoms - mapped_atoms)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["scan", "check", "index"])
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "codex-output/hpc-ops/inventory.json")
    args = parser.parse_args()
    if args.command == "scan":
        if args.source is None:
            parser.error("scan requires --source")
        result = inventory(args.source)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        count = sum(not x["vendored"] for x in result["files"].values())
        print(f"Scanned {count} first-party and {len(result['files']) - count} vendored source files")
        return
    mapping = json.loads((ROOT / MAP).read_text())
    _, lessons = load()
    validate(mapping, lessons, args.source)
    expected = navigation(mapping, lessons)
    if args.command == "index":
        (ROOT / PAGE).write_text(expected)
    elif not (ROOT / PAGE).exists() or (ROOT / PAGE).read_text() != expected:
        raise ValueError("HPC_OPS.md differs from source mapping; run index")
    print(f"Verified {len(mapping['files'])} paths, {sum(len(x['fragments']) for x in mapping['files'])} fragments, {len(mapping['new_lessons'])} new lessons")


if __name__ == "__main__":
    main()
