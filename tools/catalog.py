"""Load and validate the independent lesson metadata."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = re.compile(r"\A/\* demo-meta\s*\n(.*?)\n\*/", re.S)
COMMENTS = re.compile(r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|//[^\n]*|/\*.*?\*/""", re.S)
REQUIRED = {
    "id", "title", "target", "stage", "kind", "topic", "learned",
    "primitives", "variants", "knowledge_points", "prerequisites", "references",
}


def load():
    curriculum = json.loads((ROOT / "curriculum.json").read_text())
    stages = {stage["id"]: stage for stage in curriculum["stages"]}
    lessons = {}
    for stage in stages:
        for path in sorted((ROOT / stage).rglob("*.cu")):
            content = path.read_text()
            match = META.match(content)
            if not match:
                raise ValueError(f"{path}: missing demo-meta")
            data = json.loads(match[1])
            if not REQUIRED <= data.keys():
                raise ValueError(f"{path}: missing fields {REQUIRED - data.keys()}")
            relative = path.relative_to(ROOT)
            expected = ".".join(relative.with_suffix("").parts)
            if data["id"] != expected or data["id"] in lessons:
                raise ValueError(f"{path}: invalid or duplicate id")
            if stage == "sm80" and len(content.splitlines()) > 200:
                raise ValueError(f"{path}: exceeds 200 lines")
            code = COMMENTS.sub(lambda match: match[1] or " ", content[match.end():])
            if re.search(r"[\u3400-\u9fff]", code):
                raise ValueError(f"{path}: Chinese text in source")
            if data["stage"] != stage or data["target"] not in stages[stage]["targets"]:
                raise ValueError(f"{path}: invalid architecture")
            if relative.parts[1:3] != (data["kind"], data["topic"]):
                raise ValueError(f"{path}: mismatched kind/topic")
            if data["kind"] not in {"cuda", "ptx", "combination"} or data["topic"] not in curriculum["topics"]:
                raise ValueError(f"{path}: invalid kind/topic")
            if not isinstance(data["learned"], bool) or not data["knowledge_points"]:
                raise ValueError(f"{path}: invalid learning metadata")
            if bool(data["primitives"]) == (data["kind"] == "combination"):
                raise ValueError(f"{path}: invalid primitive list")
            if not data["references"] or not all(url.startswith("https://docs.nvidia.com/") for url in data["references"]):
                raise ValueError(f"{path}: missing official references")
            data["path"] = str(relative)
            lessons[expected] = data
    order = curriculum["order"]
    if len(order) != len(set(order)) or set(order) != set(lessons):
        raise ValueError("curriculum must list every lesson exactly once")
    earlier = set()
    order_stage = 0
    for key in order:
        item = lessons[key]
        rank = list(stages).index(item["stage"])
        if rank < order_stage:
            raise ValueError(f"{key}: architecture out of order")
        order_stage = rank
        if not set(item["prerequisites"]) <= earlier:
            raise ValueError(f"{key}: missing or later prerequisite")
        earlier.add(key)
    return curriculum, [lessons[key] for key in order]


def set_learned(item, learned):
    path = ROOT / item["path"]
    original = path.read_text()
    match = META.match(original)
    data = json.loads(match[1])
    data["learned"] = learned
    metadata = json.dumps(data, ensure_ascii=False, indent=2)
    path.write_text("/* demo-meta\n" + metadata + "\n*/" + original[match.end():])
