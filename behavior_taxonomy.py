#!/usr/bin/env python3
"""Map an existing review layout onto the BEHAVIOR Object Taxonomy safely."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
from nltk.corpus import wordnet as wn
from nltk.corpus.reader.wordnet import WordNetError

from noun_translations import prompt_zh


ROOT_ID = "behavior.visible_entity"
ROOT_NODE = {
    "id": ROOT_ID,
    "label": "BEHAVIOR visible object",
    "label_zh": "BEHAVIOR可见物体",
    "definition": "Visible object concepts used by the BEHAVIOR household robotics taxonomy",
    "definition_zh": "面向家务与具身智能任务的可见物体分类",
    "parent_id": None,
}
PLACEHOLDERS = {
    "", "object", "manual_box", "manual_merge", "unknown", "unnamed",
    "trash", "thing", "item", "物体", "未命名物体", "待核对物体",
}
LABEL_OVERRIDES = {
    "object.n.01": "独立物体",
    "whole.n.02": "完整物体",
    "artifact.n.01": "人工制品",
    "living_thing.n.01": "生物",
    "natural_object.n.01": "自然物",
    "matter.n.03": "材料、食品与可分物质",
    "substance.n.07": "物质与食品",
    "food.n.01": "食品",
}


def _latest_attributes(path: Path) -> dict[str, dict]:
    latest = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                latest[str(item["instance_id"])] = item
    return latest


def _clean(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).lower()


def _name_candidates(item: dict) -> list[str]:
    values = [
        item.get("attributes", {}).get("category"),
        item.get("object_name_hint"),
    ]
    values.extend(
        match.get("prompt") for match in item.get("matched_prompts", [])
        if isinstance(match, dict)
    )
    result = []
    for value in values:
        cleaned = _clean(value)
        if cleaned not in PLACEHOLDERS and cleaned not in result:
            result.append(cleaned)
    return result


def _is_behavior_object(taxonomy, synset_id: str) -> bool:
    if not taxonomy.is_valid_synset(synset_id):
        return False
    graph = taxonomy.taxonomy
    in_visible_branch = synset_id in {"object.n.01", "matter.n.03"} or (
        nx.has_path(graph, "object.n.01", synset_id)
        or nx.has_path(graph, "matter.n.03", synset_id)
    )
    abilities = taxonomy.get_abilities(synset_id)
    substance_markers = {"substance", "physicalSubstance", "macroPhysicalSubstance"}
    return in_visible_branch and not substance_markers.intersection(abilities)


def _behavior_synset_for_item(taxonomy, item: dict) -> tuple[str, str]:
    stored = str(item.get("category_synset", "")).strip()
    if stored and _is_behavior_object(taxonomy, stored):
        return stored, "stored_behavior_synset"

    for name in _name_candidates(item):
        terms = [name.replace(" ", "_")]
        if " " in name:
            terms.append(name.rsplit(" ", 1)[-1])
        for term in terms:
            normalized = term.replace(" ", "_").lower()
            synsets = [
                synset for synset in wn.synsets(term, pos=wn.NOUN)
                if _is_behavior_object(taxonomy, synset.name())
            ]
            synsets.sort(key=lambda synset: (
                synset.lemmas()[0].name().lower() != normalized,
                synset.name(),
            ))
            candidates = [synset.name() for synset in synsets]
            if candidates:
                return candidates[0], "name_lookup"

    stored_path = item.get("category_path", [])
    for node in reversed(stored_path if isinstance(stored_path, list) else []):
        synset_id = str(node.get("id", "")) if isinstance(node, dict) else ""
        if taxonomy.is_valid_synset(synset_id):
            return synset_id, "nearest_behavior_ancestor"
    return ROOT_ID, "unresolved"


def _primary_path(taxonomy, target: str) -> list[str]:
    if target == ROOT_ID or not taxonomy.is_valid_synset(target):
        return []
    graph = taxonomy.taxonomy
    if target == "object.n.01" or nx.has_path(graph, "object.n.01", target):
        branch_root = "object.n.01"
    elif target == "matter.n.03" or nx.has_path(graph, "matter.n.03", target):
        branch_root = "matter.n.03"
    else:
        return []
    try:
        paths = list(nx.all_shortest_paths(graph, branch_root, target))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []
    chosen = min(paths, key=lambda path: tuple(path))
    return chosen


def _known_translations(attributes: dict[str, dict]) -> dict[str, dict]:
    result = {}
    for item in attributes.values():
        for node in item.get("category_path", []):
            if not isinstance(node, dict) or not node.get("id"):
                continue
            translated = {
                key: node[key]
                for key in ("label_zh", "definition_zh")
                if node.get(key)
            }
            if translated:
                result.setdefault(str(node["id"]), translated)
    return result


def _node(taxonomy, synset_id: str, translations: dict[str, dict]) -> dict:
    try:
        synset = wn.synset(synset_id)
        label = synset.lemmas()[0].name().replace("_", " ")
        definition = synset.definition()
    except (ValueError, LookupError, WordNetError):
        data = taxonomy.taxonomy.nodes[synset_id]
        categories = data.get("categories", [])
        label = str(categories[0]).replace("_", " ") if categories else (
            synset_id.rsplit(".", 2)[0].replace("__", " ").replace("_", " ")
        )
        definition = f"BEHAVIOR-1K object category: {label}"
    translated = translations.get(synset_id, {})
    label_zh = LABEL_OVERRIDES.get(synset_id) or translated.get("label_zh") or prompt_zh(label)
    if label_zh == "待核对物体":
        label_zh = label
    return {
        "id": synset_id,
        "label": label,
        "label_zh": label_zh,
        "definition": definition,
        "definition_zh": translated.get("definition_zh", ""),
        "behavior_abilities": sorted(taxonomy.get_abilities(synset_id)),
    }


def build_behavior_layout(layout: dict, attributes: dict[str, dict], taxonomy=None) -> dict:
    if taxonomy is None:
        from bddl.object_taxonomy import ObjectTaxonomy
        taxonomy = ObjectTaxonomy()

    translations = _known_translations(attributes)
    choices = {
        instance_id: _behavior_synset_for_item(taxonomy, item)
        for instance_id, item in attributes.items()
    }
    nodes = {ROOT_ID: dict(ROOT_NODE)}
    clusters = []
    methods = Counter()
    for original in layout.get("clusters", []):
        member_choices = [
            choices[member_id]
            for member_id in original.get("member_ids", [])
            if member_id in choices
        ]
        if member_choices:
            target_counts = Counter(target for target, _method in member_choices)
            target = sorted(
                target_counts, key=lambda value: (-target_counts[value], value)
            )[0]
            method = next(
                method for selected, method in member_choices if selected == target
            )
        else:
            target, method = ROOT_ID, "unresolved"
        methods[method] += 1

        parent_id = ROOT_ID
        for synset_id in _primary_path(taxonomy, target):
            node = _node(taxonomy, synset_id, translations)
            node["parent_id"] = parent_id
            if synset_id not in nodes:
                nodes[synset_id] = node
            parent_id = synset_id
        copied = dict(original)
        copied["node_id"] = parent_id
        clusters.append(copied)

    result = dict(layout)
    result.update({
        "version": 5,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "taxonomy": "behavior-1k-bddl-3.6",
        "nodes": list(nodes.values()),
        "clusters": clusters,
        "behavior_mapping": dict(methods),
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--attributes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    old = json.loads(args.layout.read_text(encoding="utf-8"))
    new = build_behavior_layout(old, _latest_attributes(args.attributes))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "clusters": len(new["clusters"]),
        "nodes": len(new["nodes"]),
        "members": sum(len(c.get("member_ids", [])) for c in new["clusters"]),
        "mapping": new["behavior_mapping"],
        "output": str(args.output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
