#!/usr/bin/env python3
"""Run bilingual annotation, whole-tree type review and attribute clustering."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from hardware_profiles import PROFILES, default_profile_name


BASE_DIR = Path(__file__).resolve().parent
TREE_PATH = BASE_DIR / "objects" / "new_library_work" / "dedup_tree_layout.json"
ATTR_CACHE = BASE_DIR / "objects" / "new_library_work" / "attributes.jsonl"
PROGRESS_PREFIX = "@@PROGRESS "


def emit_progress(percent: float, message: str) -> None:
    payload = {
        "percent": round(max(0.0, min(100.0, percent)), 1),
        "message": message,
    }
    print(PROGRESS_PREFIX + json.dumps(payload, ensure_ascii=False), flush=True)


def run_stage(command: list[str], start: float, end: float, label: str) -> None:
    process = subprocess.Popen(
        command,
        cwd=BASE_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        if PROGRESS_PREFIX in line:
            prefix_text, event_text = line.rsplit(PROGRESS_PREFIX, 1)
            try:
                event = json.loads(event_text)
                if prefix_text:
                    print(prefix_text, end="", flush=True)
                child_percent = float(event["percent"])
                percent = start + (end - start) * child_percent / 100
                emit_progress(percent, str(event["message"]))
                continue
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                pass
        print(line, end="", flush=True)
    return_code = process.wait()
    if return_code != 0:
        raise SystemExit(f"{label} failed with exit code {return_code}")


def preserve_existing_tree_fingerprint_baseline() -> None:
    """Capture old image fingerprints before attribute cache refresh changes them."""
    if not TREE_PATH.is_file() or not ATTR_CACHE.is_file():
        return
    from dedup_tree import (
        backfill_layout_instance_fingerprints,
        load_layout,
        save_layout,
    )

    items = []
    for line in ATTR_CACHE.read_text().splitlines():
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    layout, added = backfill_layout_instance_fingerprints(load_layout(), items)
    if added:
        save_layout(layout)
        print(f"Captured fingerprint baseline for {added} existing tree object(s).")


def build_preview_attributes(limit: int, tracker: str) -> Path:
    """Write exactly N current, successful annotations for a preview tree."""
    from stage3_attribute import WORDNET_SELECTION_VERSION, find_instances

    cached = {}
    for line in ATTR_CACHE.read_text().splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            "attributes" in item
            and item.get("wordnet_selection_version") == WORDNET_SELECTION_VERSION
        ):
            cached[str(item.get("instance_id", ""))] = line
    selected_lines = []
    for instance in find_instances(tracker):
        instance_id = str(instance["instance_id"])
        if instance_id in cached:
            selected_lines.append((instance_id, cached[instance_id]))
            if len(selected_lines) == limit:
                break
    preview_path = ATTR_CACHE.with_name(f"attributes.preview_{limit}.jsonl")
    temporary = preview_path.with_suffix(preview_path.suffix + ".tmp")
    temporary.write_text("\n".join(line for _, line in selected_lines) + "\n")
    temporary.replace(preview_path)
    print(f"Preview subset: {len(selected_lines)}/{limit} object(s) -> {preview_path}")
    return preview_path


def merge_preview_translations(preview_path: Path) -> None:
    """Copy translated preview rows back without disturbing other cache rows."""
    translated = {}
    for line in preview_path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        translated[str(item.get("instance_id", ""))] = item
    if not translated:
        return
    merged = []
    for line in ATTR_CACHE.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            merged.append(line)
            continue
        replacement = translated.get(str(item.get("instance_id", "")))
        merged.append(json.dumps(replacement, ensure_ascii=False) if replacement else line)
    temporary = ATTR_CACHE.with_suffix(ATTR_CACHE.suffix + ".merge.tmp")
    temporary.write_text("\n".join(merged) + "\n", encoding="utf-8")
    temporary.replace(ATTR_CACHE)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracker", choices=("sam3",), default="sam3")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="本次最多重新标注多少个物体；0 表示不限制。随后执行全树类别去重、细分和属性聚类。",
    )
    parser.add_argument(
        "--hardware-profile", choices=tuple(PROFILES), default=default_profile_name()
    )
    parser.add_argument('--classify-existing', action='store_true', help='补全新物体后重新分类全部有效物体并重建树和物体库')
    args = parser.parse_args()

    preserve_existing_tree_fingerprint_baseline()

    annotation = [
        sys.executable,
        str(BASE_DIR / "stage3_attribute.py"),
        "--tracker",
        args.tracker,
        "--hardware-profile",
        args.hardware_profile,
    ]
    if args.force:
        annotation.append("--force")
    if args.limit:
        annotation.extend(["--limit", str(args.limit)])
    emit_progress(0, "开始检查VLM属性缓存")
    run_stage(annotation, 0, 73, "VLM object and attribute annotation")

    if args.classify_existing:
        if args.limit:raise ValueError('完整流程不支持样本数量限制')
        run_stage([sys.executable,str(BASE_DIR/'classify_fixed_tree.py')],73,100,'GLM重新分类、属性聚类及建库')
        emit_progress(100,'全流程完成：新物体标注、GLM重新分类、重新建树和物体库更新')
        return

    active_attributes = (
        build_preview_attributes(args.limit, args.tracker)
        if args.limit else ATTR_CACHE
    )

    emit_progress(73, "按固定树归属进行节点内五项属性聚类，不修改类别节点")
    run_stage(
        [sys.executable, str(BASE_DIR / "whole_tree_category_dedup.py"),
         "--attributes", str(active_attributes), *(["--skip-library"] if args.limit else [])],
        73,
        100,
        "whole-tree category review, refinement and clustering",
    )
    if args.limit:
        merge_preview_translations(active_attributes)

    emit_progress(100, "固定树分类与节点内属性聚类已完成，类别节点保持固定")


if __name__ == "__main__":
    main()
