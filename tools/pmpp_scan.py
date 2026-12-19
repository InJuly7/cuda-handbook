"""Create a local per-page evidence ledger from PMPP text and full-page OCR."""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from catalog import ROOT, load
from pmpp import MAP, validate

TOKEN = re.compile(
    r"\b(?:cuda[A-Z][A-Za-z0-9_]+|cuMem[A-Z]\w+|atomic[A-Z]\w+|__[A-Za-z]\w*"
    r"|dim3|float2|float3|float4|make_float[234]|warpSize|threadIdx|blockIdx|blockDim"
    r"|gridDim|cooperative_groups|MPI_\w+)\b"
)

# Text-layer misspellings and OCR fragments that were checked against the page.
ALIASES = {
    "__global_": "__global__", "__shared_": "__shared__",
    "__synchthreads": "__syncthreads", "__syncthread": "__syncthreads",
    "__cos": "__cosf", "__sin": "__sinf", "atomicCAs": "atomicCAS",
    "cudaMa1loc": "cudaMalloc", "cudaMal1oc": "cudaMalloc",
    "cudaMemCpyHostToDevice": "cudaMemcpyHostToDevice",
    "cudaMemcpyDeviceTHost": "cudaMemcpyDeviceToHost",
    "cudaMemcpyToSymb1le": "cudaMemcpyToSymbol", "cudaMemcpyToSymble": "cudaMemcpyToSymbol",
    "cudaMemcpyT": "cudaMemcpyToSymbol", "cudaMeme": "cudaMemcpy",
    "cudaMemepyAsync": "cudaMemcpyAsync", "cudaHostAl": "cudaHostAlloc",
    "cudaFreeH": "cudaFreeHost",
    "cudaLaunchCooperativeKkernel": "cudaLaunchCooperativeKernel",
    "cudaSuccess_t": "cudaSuccess", "cudaError": "cudaError_t",
}
EXCLUDED = {
    "__FILE__": "C/C++ diagnostic macro; existing runtime error-handling example.",
    "__LINE__": "C/C++ diagnostic macro; existing runtime error-handling example.",
    "__http": "OCR fragment of a reference URL.",
    "__per_node": "OCR fragment of a quadtree parameter name.",
    "__s__": "OCR artifact in the preface.",
    "cudaLaunchCooperativeKernelMultiDevice": "Deprecated in CUDA 12.x and removed in CUDA 13.0.",
}
EXTRA = {
    "cudaDeviceProp": "device_properties", "cudaError_t": "last_error",
    "cudaSuccess": "last_error", "cudaStream_t": "stream",
    "cooperative_groups": "cooperative_block", "make_float4": "vector_load",
    "float3": "vector_load", "make_float3": "vector_load",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def candidate_map(lessons):
    result = collections.defaultdict(set)
    short = {}
    for item in lessons:
        if item["stage"] != "sm80":
            continue
        short[item["id"].rsplit(".", 1)[-1]] = item["id"]
        for token in item["primitives"] + item["variants"]:
            result[token].add(item["id"])
    for token, name in EXTRA.items():
        result[token].add(short[name])
    return result


def disposition(token, candidates):
    canonical = ALIASES.get(token, token)
    if canonical.startswith("MPI_"):
        return {"canonical": canonical, "excluded": "External MPI API, not CUDA."}
    if canonical in EXCLUDED:
        return {"canonical": canonical, "excluded": EXCLUDED[canonical]}
    if canonical in candidates:
        return {"canonical": canonical, "lessons": sorted(candidates[canonical])}
    return {"canonical": canonical, "unmapped": True}


def audit(pdf, ocr_dir, output):
    _, lessons = load()
    curriculum = json.loads((ROOT / MAP).read_text())
    groups, _ = validate(curriculum, lessons)
    pdf_sha256 = digest(pdf.read_bytes())
    if pdf_sha256 != curriculum["source"]["sha256"]:
        raise ValueError("PDF does not match the mapped PMPP edition")
    raw = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True)
    pages = raw.split("\f")
    if not pages[-1].strip():
        pages.pop()
    if len(pages) != curriculum["source"]["pdf_pages"]:
        raise ValueError(f"Unexpected PDF page count: {len(pages)}")
    candidates = candidate_map(lessons)
    page_groups = {page: group for group in groups for page in range(group["first"], group["last"] + 1)}
    source_candidates = collections.defaultdict(set)
    records = []
    for number, text in enumerate(pages, 1):
        ocr_file = ocr_dir / f"{number:03}.txt"
        if not ocr_file.is_file():
            raise ValueError(f"Missing full-page OCR: {number}")
        ocr = ocr_file.read_text()
        if number != 1 and not (text.strip() or ocr.strip()):
            raise ValueError(f"No text or OCR on page {number}")
        combined = text + "\n" + ocr
        tokens = sorted(set(TOKEN.findall(combined)))
        for token in tokens:
            source_candidates[token].add(number)
        group = page_groups[number]
        record = {
            "pdf_page": number, "chapter": group["chapter"], "summary": group["summary"],
            "scope": group["scope"], "lesson_ids": group["lessons"],
            "text_chars": len(text.strip()), "ocr_chars": len(ocr.strip()),
            "text_sha256": digest(text.encode()), "ocr_sha256": digest(ocr.encode()),
            "figure_ids": sorted(set(re.findall(r"\b(?:FIGURE|TABLE)\s+([A-Z0-9]+\.\d+)", combined))),
            "candidates": {token: disposition(token, candidates) for token in tokens},
        }
        if group.get("note"):
            record["note"] = group["note"]
        if number == 1:
            record["note"] = "Illustrated cover, visually confirmed; no CUDA lesson."
        records.append(record)
    coverage = {token: {"pages": sorted(numbers), **disposition(token, candidates)}
                for token, numbers in sorted(source_candidates.items())}
    document = {
        "pdf_sha256": pdf_sha256, "page_count": len(pages),
        "page_text_count": len(pages), "full_page_ocr_count": len(records),
        "candidate_coverage": coverage, "pages": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    unmapped = [name for name, result in coverage.items() if result.get("unmapped")]
    print(f"{len(records)} pages, {len(coverage)} literal candidates, {len(unmapped)} unmapped")
    if unmapped:
        raise SystemExit("Unmapped candidates: " + ", ".join(unmapped))


def render_ocr(pdf, pages, ocr_dir, tesseract, jobs):
    ocr_dir = ocr_dir.resolve()
    ocr_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("OMP_THREAD_LIMIT", "1")
    with tempfile.TemporaryDirectory(prefix="pmpp-render-", dir=ocr_dir.parent) as temp:
        folder = Path(temp)

        def process(page):
            image = folder / f"{page:03}"
            subprocess.run(
                ["pdftoppm", "-f", str(page), "-l", str(page), "-singlefile", "-gray",
                 "-r", "280", "-png", str(pdf), str(image)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            subprocess.run(
                [tesseract, str(image.with_suffix(".png")), str(ocr_dir / f"{page:03}"),
                 "--psm", "3"],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env,
            )
            image.with_suffix(".png").unlink()
            return page

        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            for done, _ in enumerate(pool.map(process, range(1, pages + 1)), 1):
                if done % 25 == 0 or done == pages:
                    print(f"OCR {done}/{pages}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--ocr-dir", type=Path, default=ROOT / "codex-output/pmpp/page-ocr")
    parser.add_argument("--render-ocr", action="store_true")
    parser.add_argument("--tesseract", default="tesseract")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "codex-output/pmpp/page_coverage.json")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    if args.render_ocr:
        source = json.loads((ROOT / MAP).read_text())["source"]
        if digest(args.pdf.read_bytes()) != source["sha256"]:
            parser.error("PDF does not match the mapped PMPP edition")
        render_ocr(args.pdf.resolve(), source["pdf_pages"], args.ocr_dir, args.tesseract, args.jobs)
    audit(args.pdf, args.ocr_dir, args.output)


if __name__ == "__main__":
    main()
