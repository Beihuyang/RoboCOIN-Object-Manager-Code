#!/usr/bin/env python3
"""Category-local exact-attribute clustering with an editable tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
WORK_DIR = BASE_DIR / "objects" / "new_library_work"
LIBRARY_DIR = BASE_DIR / "objects" / "new_library"
EMBEDDINGS_PATH = WORK_DIR / "clip_embeddings.npz"
TREE_PATH = WORK_DIR / "dedup_tree_layout.json"
TREE_ARCHIVE_DIR = WORK_DIR / "dedup_tree_archive"
DEFAULT_CLIP_THRESHOLD = 0.75
DEFAULT_ATTRIBUTE_THRESHOLD = 0.50
ATTRIBUTE_KEYS = ("color", "size", "material", "shape", "texture")
PROGRESS_PREFIX = "@@PROGRESS "
VISIBLE_OBJECT_ROOT = {
    "id": "entity.n.01",
    "label": "entity",
    "definition": "that which is perceived or known or inferred to have its own distinct existence",
    "label_zh": "实体",
    "definition_zh": "能够被感知、认识或推断为独立存在的事物",
}


def emit_progress(percent: float, message: str) -> None:
    payload = {
        "percent": round(max(0.0, min(100.0, percent)), 1),
        "message": message,
    }
    print(PROGRESS_PREFIX + json.dumps(payload, ensure_ascii=False), flush=True)


def _node_summary(node: dict) -> dict:
    result = {
        key: node[key]
        for key in ("id", "label", "definition", "label_zh", "definition_zh",
                    "category_review_required", "category_review_reason_zh", "is_fallback")
        if key in node
    }
    translated = _wordnet_translations().get(str(result.get("id", "")), {})
    # Bilingual GLM output is authoritative; old standalone translation caches
    # may only fill absent display fields, never overwrite current names.
    for key, value in translated.items():
        if not result.get(key):
            result[key] = value
    return result


@lru_cache(maxsize=1)
def _wordnet_translations() -> dict[str, dict[str, str]]:
    from wordnet_translations import load_cache

    return load_cache()


def _free_category_node(category: str) -> dict:
    label = category.strip() or "unknown"
    digest = hashlib.sha1(label.lower().encode()).hexdigest()[:12]
    return {
        "id": f"category.free.{digest}",
        "label": label,
        "definition": "legacy or manually supplied category",
    }


def category_path(item: dict) -> list[dict]:
    stored = item.get("category_path")
    if isinstance(stored, list) and stored:
        summarized = [_node_summary(node) for node in stored if isinstance(node, dict)]
        if summarized and str(summarized[0].get("id", "")).startswith("manual."):
            return summarized
        entity_index = next(
            (index for index, node in enumerate(summarized)
             if node.get("id") == VISIBLE_OBJECT_ROOT["id"]),
            None,
        )
        if entity_index is not None:
            return [
                _node_summary(VISIBLE_OBJECT_ROOT),
                *summarized[entity_index + 1:],
            ]
    return [
        _node_summary(VISIBLE_OBJECT_ROOT),
        _free_category_node(str(item.get("attributes", {}).get("category", "unknown"))),
    ]


def _wordnet_paths_for_leaf(leaf_id: str) -> list[list[dict]]:
    """Return every allowed original WordNet-DAG path to one selected node."""
    try:
        from stage3_attribute import (
            WORDNET_ALLOWED_PHYSICAL_ROOTS,
            WORDNET_ROOT,
            _synset_option,
            _wordnet,
        )
        wordnet = _wordnet()
        root = wordnet.synset(WORDNET_ROOT)
        leaf = wordnet.synset(leaf_id)
        allowed = {wordnet.synset(value) for value in WORDNET_ALLOWED_PHYSICAL_ROOTS}
        paths = []
        for source in leaf.hypernym_paths():
            if root not in source or not allowed.intersection(source):
                continue
            path = source[source.index(root):]
            paths.append([_node_summary(_synset_option(node)) for node in path])
        return sorted(
            paths,
            key=lambda path: (len(path), tuple(node["id"] for node in path)),
        )
    except (LookupError, ValueError):
        return []


def wordtree_paths(items: list[dict]) -> dict[str, list[dict]]:
    """Treeify selected WordNet DAG nodes with WordTree's minimum-growth rule.

    Nodes having only one legal root path are installed first. For every
    remaining selected node we repeatedly choose the compatible path that adds
    the fewest new tree nodes. This preserves original WordNet edges while
    assigning exactly one display parent to a multiply-inherited synset.
    """
    leaves = {
        category_path(item)[-1]["id"]: category_path(item)
        for item in items
    }
    # The human-designed taxonomy is already a persistent tree. WordTree is
    # only needed when converting WordNet's multiple-parent DAG.
    if leaves and all(str(leaf_id).startswith("manual.") for leaf_id in leaves):
        return leaves
    candidates = {
        leaf_id: (_wordnet_paths_for_leaf(leaf_id) or [fallback])
        for leaf_id, fallback in leaves.items()
    }
    selected: dict[str, list[dict]] = {}
    parent_by_id: dict[str, str | None] = {VISIBLE_OBJECT_ROOT["id"]: None}

    def compatible(path: list[dict]) -> bool:
        parent = None
        for node in path:
            node_id = node["id"]
            if node_id in parent_by_id and parent_by_id[node_id] != parent:
                return False
            parent = node_id
        return True

    def install(leaf_id: str, path: list[dict]) -> None:
        parent = None
        for node in path:
            parent_by_id.setdefault(node["id"], parent)
            parent = node["id"]
        selected[leaf_id] = path

    # The published WordTree construction starts with unambiguous paths.
    for leaf_id in sorted(candidates):
        if len(candidates[leaf_id]) == 1:
            install(leaf_id, candidates[leaf_id][0])

    remaining = set(candidates) - set(selected)
    while remaining:
        choices = []
        for leaf_id in sorted(remaining):
            legal = [path for path in candidates[leaf_id] if compatible(path)]
            pool = legal or candidates[leaf_id]
            for path in pool:
                added = sum(node["id"] not in parent_by_id for node in path)
                choices.append((
                    added,
                    len(path),
                    tuple(node["id"] for node in path),
                    leaf_id,
                    path,
                    bool(legal),
                ))
        _added, _length, _ids, leaf_id, chosen, was_compatible = min(choices)
        if not was_compatible:
            # This is only a defensive fallback for malformed/custom paths.
            # Keep the complete official path so the selected leaf remains
            # addressable; existing nodes retain their first installed parent.
            chosen = min(
                candidates[leaf_id],
                key=lambda path: (
                    sum(node["id"] not in parent_by_id for node in path),
                    len(path),
                    tuple(node["id"] for node in path),
                ),
            )
        install(leaf_id, chosen)
        remaining.remove(leaf_id)
    return selected


def _attribute_family(item: dict, key: str) -> tuple[str, str]:
    value = str(item.get("attributes", {}).get(key, "unknown")).strip().lower()
    paths = item.get("attribute_paths", {})
    path = paths.get(key) if isinstance(paths, dict) else None
    if isinstance(path, list) and len(path) >= 2 and isinstance(path[1], dict):
        return str(path[1].get("id", value)), value
    return value, value


def attribute_similarity(left: dict, right: dict) -> float:
    scores = []
    for key in ATTRIBUTE_KEYS:
        left_family, left_value = _attribute_family(left, key)
        right_family, right_value = _attribute_family(right, key)
        if "unknown" in {left_value, right_value}:
            scores.append(0.5)
        elif left_value == right_value:
            scores.append(1.0)
        elif left_family == right_family:
            scores.append(0.65)
        else:
            scores.append(0.0)
    return float(sum(scores) / len(scores))


def _embedding_map() -> dict[str, np.ndarray]:
    if not EMBEDDINGS_PATH.is_file():
        return {}
    data = np.load(EMBEDDINGS_PATH)
    return {
        str(instance_id): vector
        for instance_id, vector in zip(data["instance_ids"], data["visual"])
    }


def _visual_similarity(left_id: str, right_id: str,
                       embeddings: dict[str, np.ndarray]) -> float:
    if left_id not in embeddings or right_id not in embeddings:
        return -1.0
    return float(embeddings[left_id] @ embeddings[right_id])


def _cluster_node(items: list[dict], embeddings: dict[str, np.ndarray],
                  clip_threshold: float, attribute_threshold: float) -> list[list[str]]:
    exact_groups: dict[tuple[str, ...], list[str]] = {}
    for item in items:
        if item.get('attribute_parse_complete') is False or item.get('attribute_parse_errors'):
            exact_groups[('__parse_error__',str(item['instance_id']))]=[str(item['instance_id'])]
            continue
        paths = item.get("attribute_paths", {})
        signature_values = []
        for key in ATTRIBUTE_KEYS:
            path = paths.get(key, []) if isinstance(paths, dict) else []
            leaf_id = (
                str(path[-1].get("id", "")).strip()
                if isinstance(path, list) and path and isinstance(path[-1], dict)
                else ""
            )
            signature_values.append(
                leaf_id or str(
                    item.get("attributes", {}).get(key, "unknown")
                ).strip().lower()
            )
        signature = tuple(signature_values)
        exact_groups.setdefault(signature, []).append(str(item["instance_id"]))

    # CLIP is intentionally not consulted: within one final object node, the
    # five structured attributes are the complete cluster identity.
    return [sorted(member_ids) for _signature, member_ids in sorted(exact_groups.items())]


def _cluster_id(node_id: str, members: list[str]) -> str:
    digest = hashlib.sha1((node_id + "|" + "|".join(sorted(members))).encode()).hexdigest()[:14]
    return f"cluster_{digest}"


def _instance_fingerprints(items: list[dict]) -> dict[str, str]:
    return {
        str(item["instance_id"]): str(item.get("fingerprint", ""))
        for item in items
        if item.get("instance_id") and item.get("fingerprint")
    }


def backfill_layout_instance_fingerprints(
    layout: dict, items: list[dict]
) -> tuple[dict, int]:
    """Add a per-instance baseline to legacy layouts without changing placement."""
    fingerprints = dict(layout.get("instance_fingerprints", {}))
    current = _instance_fingerprints(items)
    known_ids = {
        value
        for cluster in layout.get("clusters", [])
        for value in cluster.get("member_ids", [])
    } | set(layout.get("trash_instance_ids", []))
    added = 0
    for instance_id in known_ids:
        if instance_id not in fingerprints and current.get(instance_id):
            fingerprints[instance_id] = current[instance_id]
            added += 1
    layout["instance_fingerprints"] = fingerprints
    return layout, added


def inherit_unchanged_adjustments(previous: dict, generated: dict) -> dict:
    """Keep old tree placement only for instances whose image fingerprint is unchanged."""
    old_fingerprints = previous.get("instance_fingerprints", {})
    new_fingerprints = generated.get("instance_fingerprints", {})
    unchanged = {
        instance_id for instance_id, fingerprint in new_fingerprints.items()
        if fingerprint and old_fingerprints.get(instance_id) == fingerprint
    }
    old_assigned = {
        value
        for cluster in previous.get("clusters", [])
        for value in cluster.get("member_ids", [])
    } | set(previous.get("trash_instance_ids", []))
    preserved_trash_ids = (
        set(previous.get("trash_instance_ids", [])) & set(new_fingerprints)
    )
    preserved_ids = (unchanged & old_assigned) | preserved_trash_ids
    if not preserved_ids:
        generated["inheritance"] = {
            "unchanged_instances": 0,
            "changed_or_new_instances": len(new_fingerprints),
        }
        return generated

    auto_clusters = []
    for cluster in generated.get("clusters", []):
        members = [
            value for value in cluster.get("member_ids", [])
            if value not in preserved_ids
        ]
        if not members:
            continue
        updated = {**cluster, "member_ids": sorted(members)}
        updated["id"] = _cluster_id(updated["node_id"], updated["member_ids"])
        auto_clusters.append(updated)

    preserved_clusters = []
    required_node_ids = set()
    generated_node_ids = {
        node["id"] for node in generated.get("nodes", [])
    }
    for cluster in previous.get("clusters", []):
        members = [
            value for value in cluster.get("member_ids", [])
            if value in preserved_ids
        ]
        if not members:
            continue
        target_node_id = cluster["node_id"]
        if target_node_id not in generated_node_ids:
            target_node_id = VISIBLE_OBJECT_ROOT["id"]
        preserved_clusters.append({
            **cluster,
            "node_id": target_node_id,
            "member_ids": sorted(members),
        })
        required_node_ids.add(target_node_id)

    # Only generated nodes belong to the visible-object branch. This prevents
    # preserved manual clusters from pulling entity/physical/matter/process
    # ancestors back into the rebuilt tree.
    old_nodes = {node["id"]: node for node in generated.get("nodes", [])}
    pending = list(required_node_ids)
    while pending:
        node = old_nodes.get(pending.pop())
        if not node:
            continue
        parent_id = node.get("parent_id")
        if parent_id and parent_id not in required_node_ids:
            required_node_ids.add(parent_id)
            pending.append(parent_id)
    nodes_by_id = {node["id"]: node for node in generated.get("nodes", [])}
    for node_id in required_node_ids:
        if node_id in old_nodes:
            nodes_by_id.setdefault(node_id, old_nodes[node_id])

    generated["nodes"] = list(nodes_by_id.values())
    generated["clusters"] = preserved_clusters + auto_clusters
    generated["trash_instance_ids"] = sorted(preserved_trash_ids)
    generated["inheritance"] = {
        "unchanged_instances": len(preserved_ids),
        "changed_or_new_instances": len(new_fingerprints) - len(preserved_ids),
    }
    return generated


def generate_layout(items: list[dict], clip_threshold: float = DEFAULT_CLIP_THRESHOLD,
                    attribute_threshold: float = DEFAULT_ATTRIBUTE_THRESHOLD,
                    progress_callback=None) -> dict:
    embeddings = {}
    nodes = {}
    items_by_leaf = {}
    display_paths = wordtree_paths(items)
    for item in items:
        original_path = category_path(item)
        path = display_paths.get(original_path[-1]["id"], original_path)
        parent_id = None
        for node in path:
            node_id = node["id"]
            nodes.setdefault(node_id, {**node, "parent_id": parent_id})
            parent_id = node_id
        items_by_leaf.setdefault(path[-1]["id"], []).append(item)
    clusters = []
    leaf_groups = sorted(items_by_leaf.items())
    for completed, (node_id, node_items) in enumerate(leaf_groups, start=1):
        for members in _cluster_node(
            node_items, embeddings, clip_threshold, attribute_threshold
        ):
            clusters.append({
                "id": _cluster_id(node_id, members),
                "node_id": node_id,
                "member_ids": members,
                "origin": "same_node_exact_attributes",
            })
        if progress_callback is not None:
            progress_callback(completed, len(leaf_groups))
    from stage4_dedup import items_fingerprint

    fingerprint = items_fingerprint(items)
    layout = {
        "version": 2,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_fingerprint": fingerprint,
        "instance_fingerprints": _instance_fingerprints(items),
        "settings": {
            "dedup_method": "same_node_exact_five_attributes",
            "attribute_keys": list(ATTRIBUTE_KEYS),
        },
        "nodes": list(nodes.values()),
        "clusters": clusters,
        "trash_instance_ids": [],
    }
    # Stage 3 provides the human-designed tree path. Objects in the same final
    # node merge if and only if all five structured attributes are identical.
    from fixed_taxonomy import FixedTaxonomy,CLASSIFICATION_VERSION
    if items and all(item.get('wordnet_selection_version')==CLASSIFICATION_VERSION for item in items):
        layout['nodes']=FixedTaxonomy().all_nodes()
        layout['fixed_taxonomy_version']=CLASSIFICATION_VERSION
    return layout


def load_layout() -> dict:
    if not TREE_PATH.is_file():
        raise FileNotFoundError(f"Tree layout not found: {TREE_PATH}")
    return json.loads(TREE_PATH.read_text())


def save_layout(layout: dict, archive_existing: bool = False) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if archive_existing and TREE_PATH.is_file():
        TREE_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        target = TREE_ARCHIVE_DIR / f"layout_{stamp}_{uuid.uuid4().hex[:6]}.json"
        shutil.copy2(TREE_PATH, target)
    temp = TREE_PATH.with_name(TREE_PATH.name + f".{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(layout, indent=2, ensure_ascii=False))
    temp.replace(TREE_PATH)


def _remove_from_clusters(layout: dict, instance_id: str) -> None:
    for cluster in layout["clusters"]:
        cluster["member_ids"] = [
            value for value in cluster["member_ids"] if value != instance_id
        ]
    layout["clusters"] = [cluster for cluster in layout["clusters"] if cluster["member_ids"] or cluster.get('keep_empty')]


def move_instance(layout: dict, instance_id: str, target_cluster_id: str | None,
                  target_node_id: str | None = None) -> dict:
    if target_cluster_id and any(
        cluster["id"] == target_cluster_id
        and instance_id in cluster.get("member_ids", [])
        for cluster in layout["clusters"]
    ):
        return layout
    _remove_from_clusters(layout, instance_id)
    layout["trash_instance_ids"] = [
        value for value in layout.get("trash_instance_ids", []) if value != instance_id
    ]
    if target_cluster_id:
        cluster = next(
            (item for item in layout["clusters"] if item["id"] == target_cluster_id), None
        )
        if cluster is None:
            raise KeyError("Target cluster does not exist")
        cluster["member_ids"].append(instance_id)
        cluster["member_ids"].sort()
        cluster["origin"] = "manual"
    else:
        node_ids = {node["id"] for node in layout["nodes"]}
        if target_node_id not in node_ids:
            raise KeyError("Target category node does not exist")
        cluster_id = f"cluster_manual_{uuid.uuid4().hex[:12]}"
        layout["clusters"].append({
            "id": cluster_id,
            "node_id": target_node_id,
            "member_ids": [instance_id],
            "origin": "manual",
        })
    return layout


def trash_instance(layout: dict, instance_id: str) -> dict:
    _remove_from_clusters(layout, instance_id)
    trash = set(layout.get("trash_instance_ids", []))
    trash.add(instance_id)
    layout["trash_instance_ids"] = sorted(trash)
    return layout


def rebuild_library(layout: dict, progress_callback=None) -> dict:
    from incremental_library import sync_tree
    import stage4_dedup as stage
    return sync_tree(layout,stage.load_attributes(),LIBRARY_DIR,stage.ID_REGISTRY_PATH,progress_callback)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="不继承旧树的人工调整")
    parser.add_argument("--skip-library", action="store_true", help="只生成预览树，不改物体库")
    parser.add_argument("--attributes", type=Path, default=WORK_DIR / "attributes.jsonl")
    parser.add_argument("--clip-threshold", type=float, default=DEFAULT_CLIP_THRESHOLD)
    parser.add_argument("--attribute-threshold", type=float, default=DEFAULT_ATTRIBUTE_THRESHOLD)
    args = parser.parse_args()
    import stage4_dedup

    stage4_dedup.ATTR_CACHE = args.attributes.expanduser().resolve()
    load_attributes = stage4_dedup.load_attributes

    if args.regenerate or not TREE_PATH.is_file():
        emit_progress(0, "正在按WordNet类别和完全相同的属性生成物体组")

        previous_layout = (
            load_layout() if TREE_PATH.is_file() and not args.fresh else None
        )
        current_items = load_attributes()
        if previous_layout is not None:
            previous_layout, _ = backfill_layout_instance_fingerprints(
                previous_layout, current_items
            )

        def report_layout(completed: int, total: int) -> None:
            emit_progress(
                55 * completed / max(1, total),
                f"类别节点聚类 {completed}/{total}",
            )

        layout = generate_layout(
            current_items, args.clip_threshold, args.attribute_threshold,
            progress_callback=report_layout,
        )
        if args.skip_library:
            layout["preview_instance_ids"] = sorted(
                item["instance_id"] for item in current_items
            )
        if previous_layout is not None:
            layout = inherit_unchanged_adjustments(previous_layout, layout)
            inheritance = layout.get("inheritance", {})
            print(
                "Tree inheritance: "
                f"{inheritance.get('unchanged_instances', 0)} unchanged object(s) "
                "kept their manual placement; "
                f"{inheritance.get('changed_or_new_instances', 0)} changed/new "
                "object(s) regenerated.",
                flush=True,
            )
        save_layout(layout, archive_existing=args.regenerate)
    else:
        layout = load_layout()
        emit_progress(55, "已读取现有类别树")

    def report_library(completed: int, total: int) -> None:
        emit_progress(
            55 + 45 * completed / max(1, total),
            f"同步物体库 {completed}/{total}",
        )

    if args.skip_library:
        emit_progress(
            100,
            f"{len(current_items)}样本预览树已生成，正式物体库未修改",
        )
        print(
            f"Preview tree: {len(layout['nodes'])} nodes, "
            f"{len(layout['clusters'])} clusters"
        )
        return

    library = rebuild_library(layout, progress_callback=report_library)
    emit_progress(100, "类别树和物体库已更新")
    print(
        f"Dedup tree: {len(layout['nodes'])} nodes, {len(layout['clusters'])} clusters, "
        f"{len(layout.get('trash_instance_ids', []))} trashed"
    )
    print(f"New library: {len(library)} object(s)")


if __name__ == "__main__":
    main()
