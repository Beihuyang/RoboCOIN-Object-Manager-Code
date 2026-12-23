#!/usr/bin/env python3
"""Restore the review tree to WordNet without reclustering objects."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from dedup_tree import VISIBLE_OBJECT_ROOT, category_path


def _latest_attributes(path: Path) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                latest[str(item["instance_id"])] = item
    return latest


def build_wordnet_layout(layout: dict, attributes: dict[str, dict]) -> dict:
    """Replace category nodes while preserving every existing cluster."""
    nodes: dict[str, dict] = {}
    paths_by_instance = {
        instance_id: category_path(item)
        for instance_id, item in attributes.items()
    }
    clusters = []
    for original in layout.get("clusters", []):
        member_paths = [
            paths_by_instance[member_id]
            for member_id in original.get("member_ids", [])
            if member_id in paths_by_instance
        ]
        if member_paths:
            leaf_counts = Counter(path[-1]["id"] for path in member_paths)
            chosen_leaf = sorted(
                leaf_counts, key=lambda leaf: (-leaf_counts[leaf], leaf)
            )[0]
            chosen_path = next(
                path for path in member_paths if path[-1]["id"] == chosen_leaf
            )
        else:
            chosen_path = [dict(VISIBLE_OBJECT_ROOT)]

        parent_id = None
        for source in chosen_path:
            node = dict(source)
            node["parent_id"] = parent_id
            nodes.setdefault(node["id"], node)
            parent_id = node["id"]

        copied = dict(original)
        copied["node_id"] = chosen_path[-1]["id"]
        clusters.append(copied)

    result = dict(layout)
    result.update({
        "version": 4,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "taxonomy": "wordnet-visible-physical-v2",
        "nodes": list(nodes.values()),
        "clusters": clusters,
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--attributes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    old = json.loads(args.layout.read_text(encoding="utf-8"))
    new = build_wordnet_layout(old, _latest_attributes(args.attributes))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(new, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "clusters": len(new["clusters"]),
        "nodes": len(new["nodes"]),
        "members": sum(len(c.get("member_ids", [])) for c in new["clusters"]),
        "taxonomy": new["taxonomy"],
        "output": str(args.output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
