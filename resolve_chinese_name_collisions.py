#!/usr/bin/env python3
"""Resolve only Chinese-name collisions, with GLM deciding every merge/split."""
from __future__ import annotations

import argparse
import json
import shutil
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from manual_taxonomy import ManualTaxonomy, ROOT_ID, TAXONOMY_VERSION
from project_paths import resolve_project_path
from vlm_backend import openai_backend_from_env

WORK_DIR = Path(__file__).resolve().parent / "objects" / "new_library_work"


def collision_groups(nodes: dict[str, dict]) -> list[list[str]]:
    names = defaultdict(list)
    for node_id, node in nodes.items():
        label = " ".join(str(node.get("label_zh", "")).split())
        if not label:
            raise ValueError(f"Node is missing its Chinese name: {node_id}")
        names[label].append(node_id)
    return [sorted(ids) for ids in names.values() if len(ids) > 1]


def collision_prompt(nodes: list[dict], evidence: list[dict], classes: list[dict]) -> str:
    return f"""The following object-type nodes currently have the same Chinese name.
Use their bilingual names, definitions and representative object descriptions
and images (when present) to decide which denote the same basic object type.
Merge nodes that denote one type and give that type one unified English and
Simplified Chinese name. Keep different types separate and give them distinct,
natural Chinese names that clarify their identities. Do not distinguish types
by instance attributes, usage, artificial suffixes or dictionary sense numbers.
Return a partition covering every source ID exactly once. Each group is one
resulting type; choose its broad category from the supplied categories.

Nodes: {json.dumps(nodes, ensure_ascii=False)}
Evidence (image_index is zero-based): {json.dumps(evidence, ensure_ascii=False)}
Categories: {json.dumps(classes, ensure_ascii=False)}

Return JSON:
{{"groups":[{{"source_ids":["<source node ID>"],
"name_en":"<unified basic noun>","name_zh":"<distinct Chinese noun>",
"definition_en":"<type definition>","definition_zh":"<中文类型定义>",
"parent_id":"<listed category ID>"}}]}}"""


def validate_partition(answer: dict, source_ids: list[str], class_ids: set[str]) -> list[dict]:
    groups = answer.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("GLM must return nonempty groups")
    seen, chinese, english = set(), set(), set()
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError("Invalid group")
        ids = group.get("source_ids")
        if not isinstance(ids, list) or not ids or any(not isinstance(i, str) for i in ids):
            raise ValueError("Each group must contain source node IDs")
        if len(ids) != len(set(ids)) or seen.intersection(ids) or not set(ids) <= set(source_ids):
            raise ValueError("Repeated or unknown source node ID")
        seen.update(ids)
        for key in ("name_en", "name_zh", "definition_en", "definition_zh"):
            if not isinstance(group.get(key), str) or not group[key].strip():
                raise ValueError("Missing bilingual name or definition")
        if group.get("parent_id") not in class_ids:
            raise ValueError("Unknown broad category")
        en = " ".join(group["name_en"].casefold().split())
        zh = " ".join(group["name_zh"].split())
        if en in english or zh in chinese:
            raise ValueError("Different resulting types must have distinct names")
        english.add(en)
        chinese.add(zh)
    if seen != set(source_ids):
        raise ValueError("GLM omitted source node IDs")
    return groups


def resolve_collisions(attributes_path: Path, backend=None,
                       dynamic_path: Path | None = None) -> dict:
    dynamic_path = dynamic_path or attributes_path.parent / "manual_taxonomy_dynamic.json"
    rows = [json.loads(line) for line in attributes_path.read_text().splitlines() if line.strip()]
    nodes, evidence_by_id = {}, defaultdict(list)
    for row in rows:
        path = row.get("category_path", [])
        if "error" in row or not row.get("annotation_complete") or len(path) != 3:
            continue
        if path[0].get("id") != ROOT_ID:
            continue
        node = dict(path[-1])
        node["parent_id"] = path[-2]["id"]
        nodes[node["id"]] = node
        evidence_by_id[node["id"]].append(row)
    groups = collision_groups(nodes)
    if not groups:
        print('@@PROGRESS {"percent":100,"message":"中文节点名称无冲突，无需额外GLM调用"}', flush=True)
        return {"requests": 0, "merged_nodes": 0, "changed_rows": 0}
    backend = backend or openai_backend_from_env()
    taxonomy = ManualTaxonomy(dynamic_path)
    root = taxonomy.node(ROOT_ID)
    classes = taxonomy.children(ROOT_ID)
    class_by_id = {n["id"]: n for n in classes}
    assignments = {node_id: node_id for node_id in nodes}
    decisions, requests, initial_count = [], 0, len(nodes)
    for round_number in range(5):
        groups = collision_groups(nodes)
        if not groups:
            break
        for index, source_ids in enumerate(groups):
            images, evidence = [], []
            for node_id in source_ids:
                for row in evidence_by_id[node_id][:2]:
                    record = {"node_id": node_id, "description": row.get("object_description", ""),
                              "description_zh": row.get("object_description_zh", "")}
                    source = resolve_project_path(row.get("best_quality_path", ""))
                    if source.is_file():
                        with Image.open(source) as im:
                            record["image_index"] = len(images)
                            images.append(im.convert("RGB").copy())
                    evidence.append(record)
            prompt = collision_prompt([nodes[i] for i in source_ids], evidence, classes)
            for attempt in range(3):
                requests += 1
                answer, raw = backend.generate_json(
                    images or None, prompt, max_new_tokens=max(512, 160 * len(source_ids))
                )
                try:
                    partition = validate_partition(answer, source_ids, set(class_by_id))
                    break
                except ValueError as exc:
                    if attempt == 2:
                        raise
                    prompt += "\nCorrect this structural error: " + str(exc)
            decisions.append({"source_ids": source_ids, "answer": answer, "raw": raw})
            for group in partition:
                target_id = min(group["source_ids"])
                target = {**nodes[target_id], "label": group["name_en"].strip(),
                          "label_zh": group["name_zh"].strip(),
                          "definition": group["definition_en"].strip(),
                          "definition_zh": group["definition_zh"].strip(),
                          "parent_id": group["parent_id"]}
                target.pop("display_label_zh", None)
                combined = []
                for old_id in group["source_ids"]:
                    combined.extend(evidence_by_id[old_id])
                    nodes.pop(old_id)
                nodes[target_id] = target
                evidence_by_id[target_id] = combined
                for original_id, current_id in list(assignments.items()):
                    if current_id in group["source_ids"]:
                        assignments[original_id] = target_id
            print("@@PROGRESS " + json.dumps({
                "percent": min(95, 95 * (index + 1) / len(groups)),
                "message": f"GLM中文同名节点核对，第{round_number + 1}轮 {index + 1}/{len(groups)}"
            }, ensure_ascii=False), flush=True)
    if collision_groups(nodes):
        raise RuntimeError("GLM did not resolve all Chinese-name collisions; original files preserved")
    changed = 0
    for row in rows:
        path = row.get("category_path", [])
        if "error" in row or len(path) != 3 or path[-1].get("id") not in assignments:
            continue
        original_id = path[-1]["id"]
        node = nodes[assignments[original_id]]
        if node == {**path[-1], "parent_id": path[-2]["id"]}:
            continue
        row["category_path"] = [root, class_by_id[node["parent_id"]], node]
        row["category_node_id"] = row["category_synset"] = node["id"]
        row["attributes"]["category"] = node["label"]
        row.setdefault("attributes_zh", {})["category"] = node["label_zh"]
        row["object_name_hint"] = node["label"]
        row["display_name_zh"] = node["label_zh"]
        changed += 1
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = attributes_path.parent / "name_collision_backups" / (stamp + "_" + uuid.uuid4().hex[:6])
    backup.mkdir(parents=True)
    for path in (attributes_path, dynamic_path):
        if path.is_file():
            shutil.copy2(path, backup / path.name)
    result = {"requests": requests, "merged_nodes": initial_count - len(nodes),
              "changed_rows": changed, "backup": str(backup), "decisions": decisions}
    payloads = [
        (attributes_path.parent / "chinese_name_collision_report.json", json.dumps(result, ensure_ascii=False, indent=2)),
        (dynamic_path, json.dumps({"version": TAXONOMY_VERSION, "nodes": list(nodes.values())}, ensure_ascii=False, indent=2)),
        (attributes_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)),
    ]
    for path, content in payloads:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
    print('@@PROGRESS {"percent":100,"message":"中文同名节点已核对，准备按属性去重"}', flush=True)
    return {key: value for key, value in result.items() if key != "decisions"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attributes", type=Path, default=WORK_DIR / "attributes.jsonl")
    args = parser.parse_args()
    print(json.dumps(resolve_collisions(args.attributes.resolve()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
