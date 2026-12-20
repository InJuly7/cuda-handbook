"""Generate navigation, find primitives, and merge learning progress."""
import argparse
import datetime
import json
import os
import re
from collections import defaultdict

from catalog import ROOT, load, set_learned
from hpc_ops import MAP as HPC_MAP, PAGE as HPC_PAGE, navigation as hpc_navigation, validate as hpc_validate
from pmpp import MAP as PMPP_MAP, PAGE as PMPP_PAGE, navigation

CACHE = ROOT / "codex-output/learning/progress.json"
MARK = re.compile(r"\[([ xX])\].*?<!-- lesson: ([\w.]+) -->")


def times():
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    path = ROOT / "LEARNING.md"
    if not path.exists():
        return {}
    return {key: timestamp for timestamp, key in re.findall(
        r"\[x\].*?(\d{2}-\d{2} \d{2}:\d{2}) <!-- lesson: ([\w.]+) -->", path.read_text()
    )}


def save_times(values):
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(values, indent=2) + "\n")


def row(item, base, timestamps, detail=False, number=None):
    mark = "x" if item["learned"] else " "
    link = os.path.relpath(ROOT / item["path"], base)
    when = timestamps.get(item["id"], "") if item["learned"] else ""
    prefix = f"{number:03d}. " if number is not None else ""
    text = f"- [{mark}] {prefix}[{item['title']}]({link}) - `{item['target']}` {when} <!-- lesson: {item['id']} -->"
    if detail:
        text += "\n  - " + " / ".join(item["knowledge_points"])
        if item["prerequisites"]:
            text += "\n  - 先修 " + ", ".join(
                f"[{key.split('.')[-1]}]({os.path.relpath(ROOT / (key.replace('.', '/') + '.cu'), base)})"
                for key in item["prerequisites"]
            )
    return text.rstrip()


def outputs(curriculum, lessons, timestamps):
    result = {}
    result[ROOT / "index.json"] = json.dumps(lessons, ensure_ascii=False, indent=2) + "\n"
    numbers = {item["id"]: number for number, item in enumerate(lessons, 1)}
    order = ["# 完整学习顺序", ""]
    progress = ["# 学习进度", "", f"已学习 {sum(x['learned'] for x in lessons)} / {len(lessons)}", ""]
    for stage in curriculum["stages"]:
        base = ROOT / stage["id"]
        items = [x for x in lessons if x["stage"] == stage["id"]]
        total = f"{sum(x['learned'] for x in items)} / {len(items)}"
        order.extend([f"<details><summary>{stage['title']} ({total})</summary>", "",
                      *[row(x, ROOT, timestamps, number=numbers[x["id"]]) for x in items], "", "</details>", ""])
        progress.extend([f"<details><summary>{stage['title']} ({total})</summary>", ""])
        stage_doc = [f"# {stage['title']}", "", stage["description"], "", f"已学习 {total}", ""]
        grouped = defaultdict(list)
        for item in items:
            grouped[(item["kind"], item["topic"])].append(item)
        for (kind, topic), group in grouped.items():
            folder = base / kind / topic
            count = f"{sum(x['learned'] for x in group)} / {len(group)}"
            stage_doc.append(f"- [{kind}/{topic}]({kind}/{topic}/README.md) ({count})")
            topic_doc = [f"# {stage['title']} / {kind} / {topic}", "", f"已学习 {count}", ""]
            topic_doc.extend(row(x, folder, timestamps, True) for x in group)
            result[folder / "README.md"] = "\n".join(topic_doc) + "\n"
            progress.extend([f"<details><summary>{kind}/{topic} ({count})</summary>", "",
                             *[row(x, ROOT, timestamps, number=numbers[x["id"]]) for x in group], "", "</details>", ""])
        progress.extend(["</details>", ""])
        result[base / "README.md"] = "\n".join(stage_doc) + "\n"
    result[ROOT / "LEARNING_ORDER.md"] = "\n".join(order).rstrip() + "\n"
    result[ROOT / "LEARNING.md"] = "\n".join(progress).rstrip() + "\n"
    if (ROOT / PMPP_MAP).exists():
        result[ROOT / PMPP_PAGE] = navigation(ROOT, lessons)
    if (ROOT / HPC_MAP).exists():
        mapping = json.loads((ROOT / HPC_MAP).read_text())
        hpc_validate(mapping, lessons)
        result[ROOT / HPC_PAGE] = hpc_navigation(mapping, lessons)
    return result


def write_outputs():
    curriculum, items = load()
    for path, content in outputs(curriculum, items, times()).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


def progress():
    curriculum, items = load()
    learned = {x["id"] for x in items if x["learned"]}
    docs = [ROOT / "LEARNING.md", ROOT / "LEARNING_ORDER.md"]
    docs.extend({(ROOT / x["path"]).parent / "README.md" for x in items})
    for path in docs:
        if path.exists():
            learned.update(key for mark, key in MARK.findall(path.read_text()) if mark.lower() == "x")
    values = times()
    now = datetime.datetime.now().strftime("%m-%d %H:%M")
    for item in items:
        if item["id"] in learned:
            values.setdefault(item["id"], now)
            if not item["learned"]:
                set_learned(item, True)
    save_times(values)
    write_outputs()


def reset(keys):
    _, items = load()
    known = {key for item in items for key in (item["id"], item["path"])}
    if set(keys) - known:
        raise ValueError(f"unknown lessons: {set(keys) - known}")
    progress()
    _, items = load()
    values = times()
    for item in items:
        if {item["id"], item["path"]} & set(keys):
            set_learned(item, False)
            values.pop(item["id"], None)
    save_times(values)
    write_outputs()


def check():
    curriculum, items = load()
    stale = [str(path.relative_to(ROOT)) for path, content in outputs(curriculum, items, times()).items()
             if not path.exists() or path.read_text() != content]
    if stale:
        raise SystemExit("Stale files (run progress or index): " + ", ".join(stale))
    print(f"Checked {len(items)} lessons")


def find(query):
    _, items = load()
    term = query.casefold()
    exact = [x for x in items if term in [s.casefold() for s in x["primitives"] + x["variants"]]]
    matches = exact or [x for x in items if term in json.dumps(x, ensure_ascii=False).casefold()]
    for item in matches:
        print(f"{item['id']} [{item['target']}] {item['path']}")
        for point in item["knowledge_points"]:
            print(f"  {point}")
    if not matches:
        raise SystemExit("No matching lesson")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("index", "check", "progress"):
        sub.add_parser(command)
    sub.add_parser("find").add_argument("query")
    sub.add_parser("reset").add_argument("keys", nargs="+")
    args = parser.parse_args()
    if args.command == "find":
        find(args.query)
    elif args.command == "reset":
        reset(args.keys)
    else:
        {"index": progress, "check": check, "progress": progress}[args.command]()


if __name__ == "__main__":
    main()
