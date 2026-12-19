"""Compile each lesson and optionally execute it on an explicitly selected target."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from catalog import ROOT, load


def command(args, log, timeout):
    try:
        result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        log.write_text(result.stdout + result.stderr)
        return result.returncode
    except subprocess.TimeoutExpired as error:
        log.write_text(f"Timed out: {error}")
        return 124


def compile_lesson(item, args, nvcc):
    key = item["id"]
    output = args.output_dir / key
    output.mkdir(parents=True, exist_ok=True)
    target = item["target"]
    if args.h20 and target == "sm_80":
        target = "sm_90"
    binary = output / "demo"
    compile_args = [
        nvcc, "-std=c++17", f"-gencode=arch=compute_{target[3:]},code={target}", "-UNDEBUG", "-O2",
        "-I", str(ROOT / "include"),
        str(ROOT / item["path"]), "-o", str(binary),
    ]
    if item.get("rdc"):
        compile_args.append("-rdc=true")
    if item.get("extended_lambda"):
        compile_args.append("--extended-lambda")
    if item.get("driver_api"):
        compile_args.append("-lcuda")
    record = {"id": key, "target": target, "source_sha256": hashlib.sha256((ROOT / item["path"]).read_bytes()).hexdigest(),
              "compile": "failed", "run": "not_run"}
    result = command(compile_args, output / "compile.log", args.timeout)
    if result == 0:
        record["compile"] = "passed"
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"))
    parser.add_argument("--stage", choices=["sm80", "sm90", "blackwell"])
    parser.add_argument("--id", action="append")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--h20", action="store_true", help="Recompile SM80 lessons for the H20 SM90 target")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "codex-output/verification")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.jobs < 1 or args.timeout < 1:
        parser.error("jobs and timeout must be positive")
    nvcc = shutil.which(args.nvcc)
    if not nvcc:
        parser.error(f"nvcc not found: {args.nvcc}")
    _, lessons = load()
    selected = [item for item in lessons if (not args.stage or item["stage"] == args.stage)
                and (not args.id or item["id"] in args.id)]
    if not selected or (args.id and set(args.id) != {x["id"] for x in selected}):
        parser.error("no matching lesson or unknown id")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(compile_lesson, item, args, nvcc): item for item in selected}
        for future in concurrent.futures.as_completed(futures):
            record = future.result()
            records.append(record)
            item = futures[future]
            if args.run and record["compile"] == "passed" and not (args.h20 and item["stage"] == "blackwell"):
                folder = args.output_dir / item["id"]
                status = command([str(folder / "demo")], folder / "run.log", args.timeout)
                if status == 77 and item.get("may_skip"):
                    record["run"] = "skipped"
                    record["skip_reason"] = (folder / "run.log").read_text().strip()
                else:
                    record["run"] = "passed" if status == 0 else "failed"
            print(f"{record['id']}: {record['compile']} / {record['run']}", flush=True)
    records.sort(key=lambda x: x["id"])
    gpu = None
    if args.run:
        try:
            gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version",
                                           "--format=csv,noheader"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    report = {"gpu": gpu, "nvcc": subprocess.check_output([nvcc, "--version"], text=True),
              "h20": args.h20, "seconds": round(time.time() - started, 2),
              "verify_header_sha256": hashlib.sha256((ROOT / "include/verify.hpp").read_bytes()).hexdigest(),
              "results": records}
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    if any(x["compile"] != "passed" or x["run"] == "failed" for x in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
