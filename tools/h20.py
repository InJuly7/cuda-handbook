"""Compile and run lessons in the configured H20 container."""
import argparse
import io
import re
import shlex
import subprocess
import tarfile
from pathlib import Path

from catalog import ROOT, load


def remote(host, container, arguments, **kwargs):
    command = shlex.join(["docker", "exec", "-i", container, *arguments])
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, command],
        **kwargs,
    )


def source_archive():
    _, lessons = load()
    paths = [ROOT / x["path"] for x in lessons]
    paths.extend((ROOT / "tools").glob("*.py"))
    paths.append(ROOT / "curriculum.json")
    paths.extend((ROOT / "include").glob("*.hpp"))
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for path in paths:
            archive.add(path, arcname=str(path.relative_to(ROOT)))
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="h20")
    parser.add_argument("--container", default="song-ncu")
    parser.add_argument("--stage", choices=["sm80", "sm90"], required=True)
    parser.add_argument("--id", action="append", default=[])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or ROOT / "codex-output" / f"h20-{args.stage}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    kwargs = {"host": args.host, "container": args.container}
    result = remote(**kwargs, arguments=["mktemp", "-d", "/tmp/cuda-handbook.XXXXXXXX"],
                    capture_output=True, text=True, check=True)
    directory = result.stdout.strip()
    if not re.fullmatch(r"/tmp/cuda-handbook\.[a-zA-Z0-9]+", directory):
        raise ValueError(f"unexpected remote directory: {directory}")
    try:
        remote(**kwargs, arguments=["tar", "-xf", "-", "-C", directory],
               input=source_archive(), check=True)
        run_args = [
            "python3", f"{directory}/tools/run.py", "--stage", args.stage,
            "--h20", "--run", "--jobs", str(args.jobs),
        ]
        for key in args.id:
            run_args.extend(["--id", key])
        result = remote(**kwargs, arguments=run_args)
        report = remote(**kwargs, arguments=[
            "cat", f"{directory}/codex-output/verification/results.json"
        ], capture_output=True)
        if report.returncode == 0:
            (output / "results.json").write_bytes(report.stdout)
        logs = remote(**kwargs, arguments=["sh", "-c",
            'cd "$1/codex-output/verification" && find . -name "*.log" -print0 | tar --null -T - -cf -',
            "sh", directory], capture_output=True)
        if logs.returncode == 0:
            with tarfile.open(fileobj=io.BytesIO(logs.stdout), mode="r:") as archive:
                for member in archive.getmembers():
                    path = Path(member.name)
                    if member.isfile() and len(path.parts) == 2 and path.name in {"compile.log", "run.log"} and not path.is_absolute() and ".." not in path.parts:
                        destination = output / path
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        destination.write_bytes(archive.extractfile(member).read())
        if result.returncode or report.returncode:
            raise SystemExit(result.returncode or report.returncode)
    finally:
        remote(**kwargs, arguments=["rm", "-rf", "--", directory], check=True)


if __name__ == "__main__":
    main()
