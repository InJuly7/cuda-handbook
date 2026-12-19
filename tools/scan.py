"""Inventory tracked LeetCUDA source, collecting CUDA calls and literal PTX."""
import argparse
import collections
import json
import re
import subprocess
from pathlib import Path

from catalog import ROOT, load

SUFFIXES = {".cu", ".cuh", ".h", ".hpp", ".cpp", ".ptx"}
CALL = re.compile(r"\b((?:__\w+|cuda[A-Z]\w+|atomic[A-Z]\w+|cuTensorMap\w+))\s*(?:<[^<>\n]*>)?\s*\(")
COMMENTS = re.compile(r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|//[^\n]*|/\*.*?\*/""", re.S)
QUALIFIERS = re.compile(r"\b(?:__forceinline__|__shared__|__global__|__device__|__host__|__restrict__|__constant__)\b")
PTX = re.compile(r'"\s*(?:@!?\w+\s+)?([a-z][\w]*(?:\.[\w:]+)+)(?=\s|;|\\n)')


def scan(root):
    paths = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "kernels", "song", "others"], text=True
    ).splitlines()
    calls = collections.defaultdict(collections.Counter)
    instructions = collections.defaultdict(collections.Counter)
    count = 0
    for relative in paths:
        path = root / relative
        if path.suffix not in SUFFIXES or not path.is_file():
            continue
        count += 1
        source = COMMENTS.sub(lambda match: match[1] or " ", path.read_text(errors="replace"))
        for call in CALL.findall(source) + QUALIFIERS.findall(source):
            calls[call][relative] += 1
        for instruction in PTX.findall(source):
            instructions[instruction][relative] += 1
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    return {"source_files": count, "revision": revision,
            "cuda_candidates": dict(calls), "ptx_candidates": dict(instructions)}


def coverage(data):
    _, lessons = load()
    exact = collections.defaultdict(list)
    for item in lessons:
        for primitive in item["primitives"] + item["variants"]:
            exact[primitive].append(item["id"])
    exceptions = {
        "__attribute__": "Compiler attribute syntax, not a CUDA runtime or PTX primitive.",
        "__builtin_ctz": "Host/compiler builtin; C++ prerequisite.",
        "__builtin_elementwise_fma": "Compiler builtin from non-NVIDIA source.",
        "__ballot": "Legacy or HIP spelling; CUDA uses __ballot_sync.",
        "cp.async.bulk.wait_all": "Unused upstream macro spelling; PTX defines cp.async.bulk.commit_group and cp.async.bulk.wait_group 0.",
        "cp.async.bulk.global.shared::cta.bulk_group.L2::128B": "Unused upstream macro spelling; documented bulk store uses .bulk_group and optional .L2::cache_hint.",
    }
    result = {}
    for category in ("cuda_candidates", "ptx_candidates"):
        result[category] = {}
        for name in data[category]:
            if name in exact:
                result[category][name] = {"lessons": exact[name]}
            elif name.startswith(("__builtin_amdgcn_", "__builtin_hcu_")):
                result[category][name] = {"excluded": "Non-NVIDIA GPU compiler intrinsic."}
            elif name in exceptions:
                result[category][name] = {"excluded": exceptions[name]}
            else:
                result[category][name] = {"unmapped": True}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "codex-output/source/leet_cuda.json")
    args = parser.parse_args()
    data = scan(args.root)
    data["coverage"] = coverage(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(f"{data['source_files']} files, {len(data['cuda_candidates'])} CUDA candidates, "
          f"{len(data['ptx_candidates'])} PTX candidates -> {args.output}")


if __name__ == "__main__":
    main()
