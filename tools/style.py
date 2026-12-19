"""Format CUDA code while preserving machine-readable demo metadata."""
import argparse
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

from catalog import META, ROOT, load


def repository_files():
    names = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT
    ).decode().split("\0")
    return sorted({ROOT / name for name in names if name and (ROOT / name).is_file()})


def bad_symbols(text):
    return sorted({
        char for char in text
        if ord(char) > 127 and (
            unicodedata.category(char).startswith(("P", "S"))
            or unicodedata.east_asian_width(char) == "F"
        )
    })


def formatted(path, clang_format):
    source = path.read_text()
    metadata = META.match(source)
    prefix = metadata[0] + "\n\n" if metadata else ""
    body = source[metadata.end():].strip() + "\n" if metadata else source
    code = subprocess.check_output(
        [clang_format, "--style=file", f"--assume-filename={path}"],
        input=body, text=True,
    )
    return prefix + code


def macro_problems(source):
    problems = []
    definitions = re.findall(r"^\s*#\s*define\s+(\w+)\([^\n]*", source, re.MULTILINE)
    if "CUDA_CHECK" not in definitions:
        problems.append("missing local CUDA_CHECK macro")
    if re.search(r"\bCUDA_DRIVER_CHECK\s*\(", source) and "CUDA_DRIVER_CHECK" not in definitions:
        problems.append("missing local CUDA_DRIVER_CHECK macro")
    # Remove macro definitions including their continuation lines.
    body = re.sub(r"^\s*#\s*define\s+(?:[^\n]*\\\n)*[^\n]*", "", source, flags=re.MULTILINE)
    if re.search(r"\b(?:asm|__asm__)\s+(?:volatile\s*)?\(", body):
        problems.append("inline assembly outside a local macro")
    if re.search(r"\bvoid\s+(?:check|driver_check)\s*\(", body):
        problems.append("use the local CUDA API check macro")
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "format"])
    parser.add_argument("--clang-format", default="clang-format")
    args = parser.parse_args()
    clang_format = shutil.which(args.clang_format)
    if not clang_format:
        parser.error(f"clang-format not found: {args.clang_format}")
    _, lessons = load()
    sources = [ROOT / item["path"] for item in lessons]
    sources.extend(sorted((ROOT / "include").glob("*.hpp")))
    problems = []
    for path in sources:
        text = path.read_text()
        if path.suffix == ".cu":
            problems.extend(f"{path.relative_to(ROOT)}: {problem}" for problem in macro_problems(text))
        expected = formatted(path, clang_format)
        if expected != text:
            if args.command == "format":
                path.write_text(expected)
            else:
                problems.append(f"{path.relative_to(ROOT)}: format")
        for name in re.findall(r"__global__\s+(?:__launch_bounds__\([^)]*\)\s+)?void\s+(?:__cluster_dims__\([^)]*\)\s+)?(\w+)\s*\(", text):
            if name in {"demo", "kernel"}:
                problems.append(f"{path.relative_to(ROOT)}: generic kernel name {name}")
    for path in repository_files():
        try:
            symbols = bad_symbols(path.read_text())
        except UnicodeDecodeError:
            continue
        if symbols:
            problems.append(f"{path.relative_to(ROOT)}: non-ASCII symbols {''.join(symbols)!r}")
    if problems:
        raise SystemExit("\n".join(problems))
    print(f"Checked {len(sources)} C++/CUDA files and repository punctuation")


if __name__ == "__main__":
    main()
