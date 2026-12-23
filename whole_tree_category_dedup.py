#!/usr/bin/env python3
"""GLM review of the whole three-level type tree, with reversible snapshots."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import signal
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from manual_taxonomy import ROOT_ID, TAXONOMY_VERSION, _base_nodes
from vlm_backend import openai_backend_from_env

WORK_DIR = Path(__file__).resolve().parent / "objects" / "new_library_work"
REVIEW_POLICY_VERSION = 'chinese-parent-fallback-v3'


def progress(percent, message):
    print("@@PROGRESS " + json.dumps({"percent": percent, "message": message}, ensure_ascii=False), flush=True)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def fingerprint(path):
    if not path.exists():
        return None
    digest = hashlib.sha256()
    paths = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    for item in paths:
        digest.update(str(item.relative_to(path) if path.is_dir() else item.name).encode())
        with item.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def tree_from_rows(rows):
    fixed = {n["id"]: n for n in _base_nodes()}
    nodes = deepcopy(fixed)
    for row in rows:
        path = row.get("category_path", [])
        if not 1 <= len(path) <= 3 or path[0].get("id") != ROOT_ID or (len(path) > 1 and fixed.get(path[1].get('id'), {}).get('parent_id') != ROOT_ID):
            raise ValueError("物体不在合法三层树中：" + str(row.get("instance_id")))
        if len(path) < 3:
            continue
        leaf = {**path[2], "parent_id": path[1]["id"]}
        if leaf["id"] in fixed:
            raise ValueError("具体类型不能使用固定节点ID")
        previous = nodes.get(leaf["id"])
        if previous and any(previous.get(k) != leaf.get(k) for k in ("parent_id", "label", "label_zh")):
            raise ValueError("同一节点ID有冲突的名称或父节点")
        nodes[leaf["id"]] = leaf
    validate_tree(nodes, fixed)
    return nodes, fixed


def path_to_node(nodes, node_id):
    path = []
    while node_id is not None:
        node = nodes[node_id]
        path.append(deepcopy(node))
        node_id = node.get('parent_id')
    return path[::-1]


def validate_tree(nodes, fixed):
    for node_id, node in fixed.items():
        if node_id not in nodes or any(nodes[node_id].get(key) != value for key, value in node.items()
                                      if key not in {"category_review_required", "category_review_reason_zh"}):
            raise ValueError("根节点和固定大类不可修改")
    for node_id, node in nodes.items():
        current, seen, depth = node_id, set(), 0
        while current is not None:
            if current in seen or current not in nodes:
                raise ValueError("类别树存在循环或悬空父节点")
            seen.add(current)
            depth += 1
            current = nodes[current].get("parent_id")
        if depth > 3 or (node_id not in fixed and depth != 3):
            raise ValueError("类别树必须保持根、大类、具体类型三层")


def prepare_tree(rows, layout_path):
    """Use an up-to-date displayed tree so manual placements are included."""
    from stage4_dedup import items_fingerprint
    original_nodes, original_fixed = tree_from_rows(rows)
    if not layout_path.is_file():
        return rows, original_nodes, original_fixed
    layout = json.loads(layout_path.read_text())
    if layout.get("source_fingerprint") != items_fingerprint(rows):
        return rows, original_nodes, original_fixed
    nodes = {n["id"]: deepcopy(n) for n in layout.get("nodes", [])}
    if len(nodes) != len(layout.get("nodes", [])):
        raise ValueError("现有树存在重复节点ID")
    for node_id, node in original_fixed.items():
        nodes.setdefault(node_id, deepcopy(node))
    fixed = {node_id: deepcopy(nodes[node_id]) for node_id in original_fixed}
    validate_tree(nodes, fixed)
    placements = {}
    for cluster in layout.get("clusters", []):
        if cluster["node_id"] not in nodes:
            raise ValueError("现有物体簇引用不存在的节点")
        for instance_id in cluster.get("member_ids", []):
            if instance_id in placements:
                raise ValueError("现有树中的物体有多个归属")
            placements[instance_id] = cluster["node_id"]
    trash = set(layout.get("trash_instance_ids", []))
    if trash.intersection(placements):
        raise ValueError("现有物体同时位于类别和垃圾桶")
    rows = deepcopy(rows)
    for row in rows:
        instance_id = row["instance_id"]
        if instance_id in trash:
            # Keep its original type metadata and trash status, never restore
            # a discarded object into a visible cluster.
            node = original_nodes[row["category_path"][-1]["id"]]
            nodes.setdefault(node["id"], node)
        else:
            if instance_id not in placements:
                raise ValueError("现有树有未归属物体：" + instance_id)
            node = nodes[placements[instance_id]]
        row["category_path"] = path_to_node(nodes, node['id'])
    validate_tree(nodes, fixed)
    return rows, nodes, fixed


def whole_tree_prompt(nodes, fixed):
    compact_nodes = [
        {**{key: node.get(key) for key in ("id", "parent_id", "label_zh")},
         "role": "fixed_context" if node['id'] in fixed else "concrete_type",
         **({"is_fallback": True} if node.get("is_fallback") else {})}
        for node in nodes.values()
    ]
    return f"""仅检查当前大类下的中文物体类型，按中文名称判断同义、重复与包含关系。
同义名称合并为一个基础类型；上位类型与细分类型并存时，将细分类型并入上位类型，
保留上位类型节点，统一为基础物体名词。不得把上位类型拆分为具体类型。
目标是粗粒度归类，而不是精细物种或款式目录。同属常用日常上位类型的具体种类应统一，
不能因为具体种类名称不同就认为它们必须独立。上位名词尚不存在时，也要选组内一个ID保留，
将其统一命名为共同的日常上位类型，并合并其余ID；不要求先有这个上位节点。
不使用泛指一切的抽象词、固定大类本身或“物体/用品”作为合并后的类型。
不同实体、仅功能相似或整体与部件关系，不据此合并。
只允许合并当前大类下的类型，不检查跨大类重复，不修改根和固定大类。
不存在待核对节点，不能创建或改名为待核对。无法分类的物体直接属于父节点，不参与具体类型合并。
不生成黄色人工审核标记，不能确定的关系保持原样，review 和 refinements 必须为空。
合并后的英文名称仅作附属输出，不作为语义判断依据。定义只在输出时生成，输入不含节点说明。
同一基础身份应复用上位基础类型，不建立属性、用途、功能、配置修饰的变体。
只做当前大类内的类型合并与必要统一命名，不将物体簇或五项属性混合。
每组source_ids必须包含至少两个不同的现有具体类型ID，包含keep_id本身。
keep_id必须逐字复制source_ids中的一个ID。不同组不能共享任何ID。
没有重复时merges返回空数组，不返回单节点合并组。每组四个双语名称/定义字段均不能为空。
这里的“上位类型”仅指第三层具体类型之间的包含关系，不包括第一层固定大类。
role=fixed_context的根与大类绝对不能出现在source_ids、keep_id、renames中。
固定大类与第三层类型即使中文同名也是正常的层级关系，不属于需要消除的重复，保留两层。
如果只有一个非兜底的第三层具体类型，则无需合并，merges应为空。

Fixed IDs: {json.dumps(sorted(fixed), ensure_ascii=False)}
All nodes (id, parent_id, label_zh in Chinese):
{json.dumps(compact_nodes, ensure_ascii=False, separators=(',', ':'))}
parent_id encodes the complete hierarchy; null denotes the root.

Return JSON with these arrays (empty when not needed):
{{"merges":[{{"source_ids":["<leaf ID A>","<leaf ID B>"],"keep_id":"<leaf ID A>",
"name_en":"<basic noun>","name_zh":"<统一中文名>",
"definition_en":"<type definition>","definition_zh":"<类型定义>","reason":"<中文理由>"}}],
"refinements":[{{"node_id":"<overly broad leaf ID>","candidate_ids":["<specific leaf ID>"],"reason":"<中文理由>"}}],
"review":[{{"node_id":"<uncertain or overlapping node ID>","reason":"<中文理由>"}}],
"renames":[{{"node_id":"<distinct leaf ID>","name_en":"<clear noun>","name_zh":"<明确中文名>",
"definition_en":"<definition>","definition_zh":"<定义>","reason":"<中文理由>"}}]}}"""


def bilingual(value):
    return all(isinstance(value.get(k), str) and value[k].strip()
               for k in ("name_en", "name_zh", "definition_en", "definition_zh")) and value['name_zh'].strip() != '待核对'


def validate_plan(plan, nodes, fixed):
    leaves = set(nodes) - set(fixed)
    occupied = set()
    for field in ("merges", "refinements", "review"):
        if not isinstance(plan.get(field), list):
            raise ValueError("GLM方案必须包含合并、细分、待核对三个数组")
    for group in plan["merges"]:
        if not isinstance(group, dict):
            raise ValueError("无效合并组")
        ids = group.get("source_ids")
        if (not isinstance(ids, list) or any(not isinstance(i, str) for i in ids)
                or len(ids) < 2 or len(ids) != len(set(ids))
                or not set(ids) <= leaves or occupied.intersection(ids)
                or group.get("keep_id") not in ids or not bilingual(group)):
            raise ValueError("无效合并组；要求至少2个不同现有叶ID，包含keep_id且各组互斥，双语字段非空。"
                             + json.dumps({'group': group, 'previously_used_ids': sorted(occupied)}, ensure_ascii=False))
        occupied.update(ids)
    refined = set()
    for refinement in plan["refinements"]:
        if not isinstance(refinement, dict):
            raise ValueError("无效细分方案")
        node_id = refinement.get("node_id")
        ids = refinement.get("candidate_ids")
        if (node_id not in leaves or node_id in occupied or node_id in refined
                or not isinstance(ids, list) or any(not isinstance(i, str) for i in ids)
                or len(ids) != len(set(ids)) or not set(ids) <= leaves or node_id in ids):
            raise ValueError("上位节点细分有无效、重复或自引用ID")
        refined.add(node_id)
    for refinement in plan["refinements"]:
        if refined.intersection(refinement["candidate_ids"]):
            raise ValueError("细分目标不能仍是待细分的上位节点")
    if any(n.get("requires_instance_refinement") and node_id not in refined for node_id, n in nodes.items()):
        raise ValueError("未归属具体类型的物体必须逐个细分")
    marked = set()
    for entry in plan["review"]:
        if (not isinstance(entry, dict) or entry.get("node_id") not in nodes
                or entry["node_id"] in occupied or entry["node_id"] in marked):
            raise ValueError("待核对节点无效或与合并方案冲突")
        marked.add(entry["node_id"])
    renamed = set()
    renames = plan.setdefault("renames", [])
    if not isinstance(renames, list):
        raise ValueError("分名方案必须为数组")
    for entry in renames:
        if (not isinstance(entry, dict) or entry.get("node_id") not in leaves
                or entry["node_id"] in occupied | refined | renamed or not bilingual(entry)):
            raise ValueError("分名节点无效、重复或与合并细分方案冲突")
        renamed.add(entry["node_id"])
    return plan


def ask_json(backend, images, prompt, validate, budget):
    for attempt in range(3):
        try:
            answer, raw = backend.generate_json(images, prompt, max_new_tokens=budget)
            return validate(answer), raw
        except (ValueError, TypeError, KeyError) as exc:
            if attempt == 2:
                raise
            prompt += "\nCorrect this invalid response: " + str(exc)


def review_categories(backend, nodes, fixed, snapshot):
    """Independent per-category requests; commit only after all plans validate."""
    branches = []
    for parent in fixed.values():
        if parent.get("parent_id") != ROOT_ID:
            continue
        leaves = {i: n for i, n in nodes.items() if n.get("parent_id") == parent["id"] and i not in fixed}
        if leaves:
            context = {ROOT_ID: nodes[ROOT_ID], parent["id"]: nodes[parent["id"]]}
            branches.append((parent, {**context, **leaves}, context))

    cached = {}
    for candidate in sorted(snapshot.parent.glob('*/category_plans.json'), key=lambda p: p.stat().st_mtime, reverse=True):
        if candidate.parent == snapshot:
            continue
        try:
            initial = json.loads((candidate.parent / 'initial_tree.json').read_text())
            if initial.get('review_policy_version') == REVIEW_POLICY_VERSION and {n['id']: n for n in initial['nodes']} == nodes:
                cached = json.loads(candidate.read_text())
                break
        except (OSError, ValueError, KeyError, TypeError):
            continue

    def inspect(branch):
        parent, subset, context = branch
        def validate(answer):
            answer = validate_plan(answer, subset, context)
            if answer['review'] or answer['refinements']:
                raise ValueError('不生成审核标记，不拆分上位类型；请返回空review和refinements数组')
            protected = {i for i, n in subset.items() if n.get('is_fallback')}
            if any(protected.intersection(g['source_ids']) for g in answer['merges']) or any(r['node_id'] in protected for r in answer.get('renames', [])):
                raise ValueError('待核对兜底节点不可合并或改名')
            if any(r["node_id"] in context for r in answer["review"]):
                raise ValueError("仅可核对本大类下的具体类型")
            return answer
        if parent['id'] in cached:
            try:
                entry = cached[parent['id']]
                return parent['id'], validate(deepcopy(entry['plan'])), entry.get('raw_output', '')
            except (ValueError, KeyError, TypeError):
                pass
        if all(n.get('is_fallback') for i, n in subset.items() if i not in context):
            return parent['id'], {'merges': [], 'refinements': [], 'review': [], 'renames': []}, ''
        def validate_and_record(answer):
            write_json(snapshot / 'responses' / (parent['id'] + '.json'), answer)
            return validate(answer)
        plan, raw = ask_json(backend, None, whole_tree_prompt(subset, context), validate_and_record,
                             min(8192, max(2048, 40 * len(subset))))
        return parent["id"], plan, raw

    results = {}
    errors = {}
    workers = min(len(branches), max(1, int(getattr(backend, "concurrency", 1))), 50)
    if branches:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(inspect, branch): branch[0] for branch in branches}
            for future in as_completed(futures):
                try:
                    parent_id, plan, raw = future.result()
                except Exception as exc:
                    errors[futures[future]['id']] = str(exc)
                    continue
                results[parent_id] = {"plan": plan, "raw_output": raw}
                write_json(snapshot / "category_plans.json", results)
                progress(5 + 35 * len(results) / len(branches),
                         f"大类并行去重 {len(results)}/{len(branches)}：{futures[future].get('label_zh', parent_id)}")
    if errors:
        write_json(snapshot / 'category_errors.json', errors)
        raise ValueError('部分大类方案无效，已保留其余方案，可重试：' + json.dumps(errors, ensure_ascii=False))
    combined = {key: [] for key in ("merges", "refinements", "review", "renames")}
    for parent_id in sorted(results):
        for key in combined:
            combined[key].extend(results[parent_id]["plan"].get(key, []))
    return validate_plan(combined, nodes, fixed), results


def refinement_prompt(objects, candidates, broad, source_type):
    return f"""These objects are assigned to an overly broad type. Determine the
specific basic object type for EACH object using its name and description.
Select a candidate ID when it fits. Otherwise select NEW and return a specific
basic object type with bilingual name and definition and a listed broad parent ID.
Do not use the broad concept itself, an attribute-modified subtype or a guessed
identity. If the evidence cannot establish a specific type, select UNRESOLVED.
Every input instance ID must appear exactly once. Supplied image indices, if
present, refer to the images in this request; other objects have text only.
Overly broad source type: {json.dumps(source_type, ensure_ascii=False)}
Objects: {json.dumps(objects, ensure_ascii=False)}
Specific candidates: {json.dumps(candidates, ensure_ascii=False)}
Broad categories: {json.dumps(broad, ensure_ascii=False)}
Return JSON: {{"assignments":{{"<instance ID>":{{"target_id":"<candidate ID, NEW or UNRESOLVED>",
"new_type":null}}}}}}. For NEW, new_type must contain name_en, name_zh,
definition_en, definition_zh and parent_id. Use null for other decisions."""


def validate_assignments(answer, ids, candidates, classes):
    values = answer.get("assignments")
    if not isinstance(values, dict) or set(values) != set(ids):
        raise ValueError("细分必须覆盖每个物体ID且不能新增物体ID")
    for value in values.values():
        if not isinstance(value, dict):
            raise ValueError("无效物体归属")
        target = value.get("target_id")
        if target == "NEW":
            new = value.get("new_type")
            if not isinstance(new, dict) or not bilingual(new) or new.get("parent_id") not in classes:
                raise ValueError("新具体类型缺少双语名称或合法大类")
        elif target != "UNRESOLVED" and target not in candidates:
            raise ValueError("具体类型引用不存在、仍为上位概念或不在候选集中")
    return values


def apply_plan(rows, original_nodes, fixed, plan, backend):
    """Pure in-memory edits; all instance attributes and IDs are conserved."""
    rows, nodes = deepcopy(rows), deepcopy(original_nodes)
    for node in nodes.values():
        node.pop("category_review_required", None)
        node.pop("category_review_reason_zh", None)
    mapping = {node_id: node_id for node_id in nodes}
    for rename in plan.get("renames", []):
        nodes[rename["node_id"]].update(label=rename["name_en"].strip(), label_zh=rename["name_zh"].strip(),
            definition=rename["definition_en"].strip(), definition_zh=rename["definition_zh"].strip())
    for group in plan["merges"]:
        keep = group["keep_id"]
        node = nodes[keep]
        node.update(label=group["name_en"].strip(), label_zh=group["name_zh"].strip(),
                    definition=group["definition_en"].strip(), definition_zh=group["definition_zh"].strip())
        for node_id in group["source_ids"]:
            mapping[node_id] = keep
            if node_id != keep:
                del nodes[node_id]
    for row in rows:
        row["category_path"][-1] = nodes[mapping[row["category_path"][-1]["id"]]]
        row.pop("category_review", None)
    for entry in plan["review"]:
        nodes[entry["node_id"]]["category_review_required"] = True
        nodes[entry["node_id"]]["category_review_reason_zh"] = entry.get("reason") or "GLM无法确定类别关系"
    refined_ids = {r["node_id"] for r in plan["refinements"]}
    classes = {n["id"]: n for n in fixed.values() if n.get("parent_id") == ROOT_ID}
    records = []
    for refinement in plan["refinements"]:
        node_id = refinement["node_id"]
        branch_classes = {i: n for i, n in classes.items() if i == nodes[node_id]["parent_id"]}
        affected = [r for r in rows if r["category_path"][-1]["id"] == node_id]
        candidate_ids = {mapping[i] for i in refinement["candidate_ids"]} if refinement["candidate_ids"] else set(nodes) - set(fixed) - refined_ids
        candidate_ids -= refined_ids
        candidate_ids = {i for i in candidate_ids if nodes[i]["parent_id"] in branch_classes}
        candidates = [nodes[i] for i in sorted(candidate_ids)]
        for start in range(0, len(affected), 50):
            chunk = affected[start:start + 50]
            objects = [{"instance_id": r["instance_id"], "name_en": r.get("object_name_hint", ""),
                        "name_zh": r.get("display_name_zh", ""), "description_en": r.get("object_description", ""),
                        "description_zh": r.get("object_description_zh", "")} for r in chunk]
            ids = [r["instance_id"] for r in chunk]
            prompt = refinement_prompt(objects, candidates, list(branch_classes.values()), nodes[node_id])
            assignments, raw = ask_json(backend, None, prompt,
                lambda a: validate_assignments(a, ids, candidate_ids, branch_classes), max(2048, 100 * len(ids)))
            def inspect_uncertain(row, obj):
                decision = assignments[row["instance_id"]]
                if row.get("best_quality_path"):
                    from project_paths import resolve_project_path
                    from PIL import Image
                    image_path = resolve_project_path(row["best_quality_path"])
                    if image_path.is_file():
                        with Image.open(image_path) as im:
                            image = im.convert("RGB").copy()
                        retry, _ = ask_json(backend, [image],
                            refinement_prompt([{**obj, "image_index": 0}], candidates, list(branch_classes.values()), nodes[node_id]),
                            lambda a: validate_assignments(a, [row["instance_id"]], candidate_ids, branch_classes), 2048)
                        return retry[row["instance_id"]]
                return decision
            # Independent image requests can use the account concurrency;
            # semantic assignments and tree edits remain on the main thread.
            unresolved = [(r, o) for r, o in zip(chunk, objects)
                          if assignments[r["instance_id"]]["target_id"] == "UNRESOLVED"]
            if unresolved:
                with ThreadPoolExecutor(max_workers=min(50, max(1, int(getattr(backend, "concurrency", 1))))) as pool:
                    futures = {pool.submit(inspect_uncertain, r, o): r["instance_id"] for r, o in unresolved}
                    for future in as_completed(futures):
                        assignments[futures[future]] = future.result()
            for row, obj in zip(chunk, objects):
                decision = assignments[row["instance_id"]]
                target = decision["target_id"]
                if target == "UNRESOLVED":
                    row["category_review"] = {"required": True, "reason_zh": "上位类别下的具体物体类型仍无法确定"}
                    nodes[node_id]["category_review_required"] = True
                    nodes[node_id]["category_review_reason_zh"] = "部分物体待确认具体类型"
                else:
                    if target == "NEW":
                        new = decision["new_type"]
                        if any(new["name_en"].strip().casefold() == nodes[i]["label"].strip().casefold()
                               or new["name_zh"].strip() == nodes[i].get("label_zh") for i in refined_ids):
                            raise ValueError("具体类型不能再次使用待细分的上位类别名称")
                        digest = hashlib.sha256((new["parent_id"] + "|" + new["name_en"]).encode()).hexdigest()[:16]
                        target = "manual.dynamic." + digest
                        if target in fixed or target in refined_ids:
                            raise ValueError("新具体类型ID与固定或上位节点冲突")
                        nodes.setdefault(target, {"id": target, "parent_id": new["parent_id"],
                            "label": new["name_en"], "label_zh": new["name_zh"],
                            "definition": new["definition_en"], "definition_zh": new["definition_zh"], "origin": "glm_created"})
                    row["category_path"][-1] = nodes[target]
                records.append({"instance_id": row["instance_id"], "source_id": node_id, "decision": decision})
            progress(40 + 25 * min(start + len(chunk), len(affected)) / max(1, len(affected)),
                     f"上位类别物体细分 {min(start + len(chunk), len(affected))}/{len(affected)}")
    for row in rows:
        node = row["category_path"][-1]
        row["category_path"] = path_to_node(nodes, node['id'])
        row["category_node_id"] = row["category_synset"] = node["id"]
        row["attributes"]["category"] = node["label"]
        row.setdefault("attributes_zh", {})["category"] = node.get("label_zh", "待核对")
        if node.get("category_review_required"):
            row.setdefault("category_review", {"required": True, "reason_zh": node.get("category_review_reason_zh", "类别待核对")})
        for fixed_id in (ROOT_ID, node["parent_id"]):
            if fixed_id is not None and nodes[fixed_id].get("category_review_required"):
                row.setdefault("category_review", {"required": True,
                    "reason_zh": nodes[fixed_id].get("category_review_reason_zh", "固定大类的分类边界待核对")})
    occupied = {r["category_path"][-1]["id"] for r in rows}
    for node_id in refined_ids - occupied:
        nodes.pop(node_id, None)
    validate_tree(nodes, fixed)
    if Counter(r["instance_id"] for r in rows) != Counter(r["instance_id"] for r in rows if r["category_path"][-1]["id"] in nodes):
        raise ValueError("存在失去归属的物体")
    return rows, nodes, records


def selected_rows(raw_rows):
    result = [r for r in raw_rows if "error" not in r and r.get("annotation_complete") and r.get("library_eligible", True)]
    ids = [r["instance_id"] for r in result]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("物体ID重复或没有可处理物体")
    return result


def tracked_paths(attributes_path, work, include_library):
    paths = {"attributes": attributes_path, "dynamic": work / "manual_taxonomy_dynamic.json",
             "tree": work / "dedup_tree_layout.json", "overrides": work / "attribute_overrides.json",
             "state": work / "whole_tree_dedup_state.json"}
    if include_library:
        paths.update(library=work.parent / "new_library", registry=work.parent / "object_id_registry.json")
    return paths


def restore_snapshot(snapshot, paths):
    manifest = json.loads((snapshot / "manifest.json").read_text())
    for role, path in paths.items():
        source = snapshot / "before" / role
        if path.is_dir():
            recovery = snapshot / ("recovered_after_" + role + "_" + uuid.uuid4().hex[:6])
            path.replace(recovery)
        if manifest["before"][role] is None:
            if path.is_file():
                path.unlink()
        elif source.is_dir():
            shutil.copytree(source, path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(path.suffix + ".restore.tmp")
            shutil.copy2(source, temp)
            temp.replace(path)


def undo(work=WORK_DIR):
    state = json.loads((work / "whole_tree_dedup_state.json").read_text())
    snapshot = work / "whole_tree_dedup_history" / state["run_id"]
    if snapshot.resolve().parent != (work / "whole_tree_dedup_history").resolve():
        raise ValueError("无效快照路径")
    manifest = json.loads((snapshot / "manifest.json").read_text())
    paths = {k: Path(v) for k, v in manifest["paths"].items()}
    if manifest.get("status") != "applied":
        raise ValueError("本次类别去重没有可撤销的已保存结果")
    if any(fingerprint(path) != manifest["after"][role] for role, path in paths.items()):
        raise ValueError("类别去重后数据已有新修改，请先撤销后续修改；不能覆盖新成果")
    restore_snapshot(snapshot, paths)
    manifest["status"] = "undone"
    write_json(snapshot / "manifest.json", manifest)
    progress(100, "已恢复全树类别去重前的类别、标注、物体库和稳定ID记录")


def run(attributes_path, backend=None, skip_library=False):
    from fixed_taxonomy import CLASSIFICATION_VERSION
    current=[json.loads(line) for line in attributes_path.read_text().splitlines() if line.strip()]
    from attribute_values import assert_no_parse_errors
    assert_no_parse_errors(current)
    if all(str(r.get('wordnet_selection_version','')).startswith('fixed-object-tree-') for r in selected_rows(current)):
        from classify_fixed_tree import run as rebuild_fixed
        return rebuild_fixed(attributes_path,reclassify=False,skip_library=skip_library)
    import dedup_tree
    import stage4_dedup
    work = attributes_path.parent
    if not skip_library and work.resolve() != WORK_DIR.resolve():
        raise ValueError("独立预览目录必须使用 --skip-library，避免修改正式物体库")
    paths = tracked_paths(attributes_path, work, not skip_library)
    raw = [json.loads(line) for line in attributes_path.read_text().splitlines() if line.strip()]
    rows = selected_rows(raw)
    nodes, fixed = tree_from_rows(rows)
    # Capture effective human attribute edits as well as the raw cache.
    overrides = json.loads(paths["overrides"].read_text()) if paths["overrides"].is_file() else {}
    for row in rows:
        override = overrides.get(row["instance_id"], {})
        values = override.get("attributes", override)
        for key in dedup_tree.ATTRIBUTE_KEYS:
            if isinstance(values, dict) and key in values:
                row["attributes"][key] = values[key]
                row.get("attribute_paths", {}).pop(key, None)
    rows, nodes, fixed = prepare_tree(rows, paths["tree"])
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:6]
    snapshot = work / "whole_tree_dedup_history" / run_id
    (snapshot / "before").mkdir(parents=True)
    manifest = {"status": "reviewing", "run_id": run_id, "paths": {k: str(v) for k, v in paths.items()},
                "before": {k: fingerprint(v) for k, v in paths.items()}}
    for role, path in paths.items():
        if path.is_dir():
            shutil.copytree(path, snapshot / "before" / role)
        elif path.is_file():
            shutil.copy2(path, snapshot / "before" / role)
    write_json(snapshot / "manifest.json", manifest)
    write_json(snapshot / "initial_tree.json", {"nodes": list(nodes.values()), 'review_policy_version': REVIEW_POLICY_VERSION})
    progress(5, f"初步树已建立：{len(nodes)}个节点，快照已保存")
    backend = backend or openai_backend_from_env()
    plan, raw_output = review_categories(backend, nodes, fixed, snapshot)
    write_json(snapshot / "plan.json", {"plan": plan, "raw_output": raw_output})
    progress(40, "各大类方案已通过校验，正在将细分类型并入上位基础类型")
    updated, final_nodes, refinement_records = apply_plan(rows, nodes, fixed, plan, backend)
    if Counter(r["instance_id"] for r in rows) != Counter(r["instance_id"] for r in updated):
        raise ValueError("方案改变了物体集合")
    for old, new in zip(rows, updated):
        if any(old["attributes"].get(k) != new["attributes"].get(k) for k in dedup_tree.ATTRIBUTE_KEYS):
            raise ValueError("类别去重不能修改五项物体属性")
    layout = dedup_tree.generate_layout(updated)
    layout["nodes"] = list(final_nodes.values())
    previous = json.loads(paths["tree"].read_text()) if paths["tree"].is_file() else {}
    trash = set(previous.get("trash_instance_ids", [])) & {r["instance_id"] for r in updated}
    for cluster in layout["clusters"]:
        cluster["member_ids"] = [i for i in cluster["member_ids"] if i not in trash]
        cluster["id"] = dedup_tree._cluster_id(cluster["node_id"], cluster["member_ids"])
    layout["clusters"] = [c for c in layout["clusters"] if c["member_ids"]]
    layout["trash_instance_ids"] = sorted(trash)
    assigned = Counter(i for c in layout["clusters"] for i in c["member_ids"])
    assigned.update(trash)
    if assigned != Counter(r["instance_id"] for r in updated):
        raise ValueError("重新聚类后物体归属不完整或重复")
    if skip_library:
        layout["preview_instance_ids"] = sorted(assigned)
    layout["whole_tree_review"] = {"run_id": run_id, "review_nodes": len(plan["review"]),
                                   "review_objects": sum(bool(r.get("category_review")) for r in updated)}
    report = {"run_id": run_id, "before_nodes": len(nodes), "after_nodes": len(final_nodes),
              "objects": len(updated), "clusters": len(layout["clusters"]), "plan": plan,
              "refinements": refinement_records, "review_objects": layout["whole_tree_review"]["review_objects"]}
    write_json(snapshot / "report.json", report)
    write_json(snapshot / "final_tree.json", layout)
    if any(fingerprint(path) != manifest["before"][role] for role, path in paths.items()):
        raise RuntimeError("处理期间数据被修改，未保存类别去重结果")
    by_id = {r["instance_id"]: r for r in updated}
    updated_raw = [by_id.get(r.get("instance_id"), r) for r in raw]
    progress(70, "方案有效，正在保存类别并按五项属性重新聚类")
    manifest["status"] = "applying"
    write_json(snapshot / "manifest.json", manifest)
    try:
        temp = attributes_path.with_suffix(attributes_path.suffix + ".tree.tmp")
        temp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in updated_raw))
        temp.replace(attributes_path)
        write_json(paths["dynamic"], {"version": TAXONOMY_VERSION,
            "nodes": [n for i, n in final_nodes.items() if i not in fixed]})
        write_json(paths["tree"], layout)
        if paths["overrides"].is_file():
            updated_overrides = deepcopy(overrides)
            for row in updated:
                override = updated_overrides.get(row["instance_id"], {})
                values = override.get("attributes", override)
                if isinstance(values, dict) and "category" in values:
                    values["category"] = row["attributes"]["category"]
                    if isinstance(override.get("attributes_zh"), dict):
                        override["attributes_zh"]["category"] = row["attributes_zh"]["category"]
            write_json(paths["overrides"], updated_overrides)
        if not skip_library:
            stage4_dedup.ATTR_CACHE = attributes_path
            dedup_tree.rebuild_library(layout)
        write_json(paths["state"], {"run_id": run_id})
        manifest["after"] = {k: fingerprint(v) for k, v in paths.items()}
        manifest["status"] = "applied"
        write_json(snapshot / "manifest.json", manifest)
    except BaseException:
        restore_snapshot(snapshot, paths)
        manifest["status"] = "rolled_back"
        write_json(snapshot / "manifest.json", manifest)
        raise
    progress(100, f"全树类别去重完成：{len(final_nodes)}个节点，{len(layout['clusters'])}个物体簇")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attributes", type=Path, default=WORK_DIR / "attributes.jsonl")
    parser.add_argument("--skip-library", action="store_true")
    parser.add_argument("--undo", action="store_true")
    args = parser.parse_args()
    def cancelled(_signum, _frame):
        raise InterruptedError("全树类别任务已取消，保存阶段将恢复快照")
    signal.signal(signal.SIGTERM, cancelled)
    if args.undo:
        undo(args.attributes.resolve().parent)
    else:
        report = run(args.attributes.resolve(), skip_library=args.skip_library)
        print(json.dumps({k: v for k, v in report.items() if k not in {"plan", "refinements"}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
