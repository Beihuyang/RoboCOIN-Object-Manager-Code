#!/usr/bin/env python3
"""Batch-translate taxonomy nodes and object identities for the review UI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from vlm_backend import openai_backend_from_env


BASE_DIR = Path(__file__).resolve().parent
WORK_DIR = BASE_DIR / "objects" / "new_library_work"
ATTR_CACHE = WORK_DIR / "attributes.jsonl"
TRANSLATION_CACHE = WORK_DIR / "wordnet_translations.json"
PROGRESS_PREFIX = "@@PROGRESS "
TRANSLATION_PROMPT_VERSION = "concise-faithful-noun-translation-v5"
ROOT_TRANSLATION = {
    "entity.n.01": {
        "label_zh": "实体",
        "definition_zh": "能够被感知、认识或推断为独立存在的事物",
    },
    "physical_entity.n.01": {
        "label_zh": "有形实体",
        "definition_zh": "在物理世界中实际存在的实体",
    },
    "object.n.01": {
        "label_zh": "独立物体",
        "definition_zh": "具有相对明确边界、可以作为一个整体识别的物体",
    },
    "matter.n.03": {
        "label_zh": "物质",
        "definition_zh": "具有质量并占据空间的物质，包括液体、固体、食物和粉末等",
    },
    "substance.n.04": {
        "label_zh": "材料",
        "definition_zh": "具有某种特定组成或性质、但暂时无法进一步细分的材料",
    },
}


def emit_progress(percent: float, message: str) -> None:
    print(PROGRESS_PREFIX + json.dumps({
        "percent": round(max(0.0, min(100.0, percent)), 1),
        "message": message,
    }, ensure_ascii=False), flush=True)


def load_cache(path: Path = TRANSLATION_CACHE) -> dict[str, dict[str, str]]:
    cached = dict(ROOT_TRANSLATION)
    if not path.is_file():
        return cached
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return cached
    if not isinstance(raw, dict):
        return cached
    for node_id, value in raw.items():
        if not isinstance(value, dict):
            continue
        label = str(value.get("label_zh", "")).strip()
        definition = str(value.get("definition_zh", "")).strip()
        if label and definition:
            cached[str(node_id)] = {
                "label_zh": label,
                "definition_zh": definition,
                **({"source_fingerprint": str(value["source_fingerprint"])}
                   if value.get("source_fingerprint") else {}),
            }
    cached.update(ROOT_TRANSLATION)
    return cached


def save_cache(translations: dict[str, dict[str, str]], path: Path = TRANSLATION_CACHE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(sorted(translations.items())), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def _source_fingerprint(node: dict[str, str]) -> str:
    """Bind a Chinese translation to the English text it translates."""
    source = json.dumps({
        "translation_prompt_version": TRANSLATION_PROMPT_VERSION,
        "label": str(node.get("label", "")).strip(),
        "definition": str(node.get("definition", "")).strip(),
    }, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def collect_nodes(attributes_path: Path = ATTR_CACHE) -> dict[str, dict[str, str]]:
    nodes: dict[str, dict[str, str]] = {}
    if not attributes_path.is_file():
        return nodes
    for line in attributes_path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        for node in item.get("category_path", []):
            if not isinstance(node, dict):
                continue
            node_id = str(node.get("id", "")).strip()
            label = str(node.get("label", "")).strip()
            definition = str(node.get("definition", "")).strip()
            if node_id and label and definition:
                nodes[node_id] = {
                    "id": node_id,
                    "label": label,
                    "definition": definition,
                }
        instance_id = str(item.get("instance_id", "")).strip()
        object_name = str(item.get("object_name_hint", "")).strip()
        object_description = str(item.get("object_description", "")).strip()
        if instance_id and object_name and object_description:
            nodes[f"identity.{instance_id}"] = {
                "id": f"identity.{instance_id}",
                "label": object_name,
                "definition": object_description,
            }
    return nodes


def translation_prompt(nodes: list[dict[str, str]]) -> str:
    return f"""Translate the supplied names and definitions into concise, natural Simplified Chinese.
Use each definition to resolve the name's meaning while preserving its basic identity and level of specificity. Keep explanatory details in the definition, not the name. Use one clear noun, without dictionary sense numbers, parenthetical explanations or alternative names. Translate the definitions faithfully.
Preserve every input ID exactly once.

Input:
{json.dumps(nodes, ensure_ascii=False)}

Return JSON:
{{"translations": {{"<input ID>": {{"label_zh": "<Chinese name>", "definition_zh": "<Chinese definition>"}}}}}}"""


def parse_translations(answer: dict, offered: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    raw = answer.get("translations", {})
    if not isinstance(raw, dict):
        return {}
    accepted = {}
    for node_id in offered:
        value = raw.get(node_id)
        if not isinstance(value, dict):
            continue
        label = str(value.get("label_zh", "")).strip()
        definition = str(value.get("definition_zh", "")).strip()
        if label and definition:
            accepted[node_id] = {
                "label_zh": label,
                "definition_zh": definition,
            }
    return accepted


def translate_missing(
    nodes: dict[str, dict[str, str]],
    cached: dict[str, dict[str, str]],
    backend,
    batch_size: int,
    output_path: Path | None = None,
    concurrency: int = 1,
) -> dict[str, dict[str, str]]:
    missing = [
        node_id for node_id in sorted(nodes)
        if node_id not in cached
        or (
            node_id not in ROOT_TRANSLATION
            and cached[node_id].get("source_fingerprint")
            != _source_fingerprint(nodes[node_id])
        )
    ]
    total = len(missing)
    if not missing:
        emit_progress(100, f"英文名称与节点中文缓存已完整：{len(nodes)} 项")
        return cached
    emit_progress(0, f"开始批量翻译 {total} 个英文名称、描述和类别节点")
    def translate_batch(ids: list[str]) -> dict[str, dict[str, str]]:
        offered = {node_id: nodes[node_id] for node_id in ids}
        try:
            answer, _raw = backend.generate_json(
                None,
                translation_prompt(list(offered.values())),
                max_new_tokens=max(512, 48 * len(ids)),
            )
            accepted = parse_translations(answer, offered)
            absent = sorted(set(ids) - set(accepted))
            if not absent:
                return accepted
            if len(absent) == 1:
                raise RuntimeError("GLM 未返回翻译：" + absent[0])
            midpoint = max(1, len(absent) // 2)
            accepted.update(translate_batch(absent[:midpoint]))
            accepted.update(translate_batch(absent[midpoint:]))
            return accepted
        except Exception:
            # Long JSON responses can be truncated by the API. Preserve large
            # batches for speed, but automatically bisect malformed/failed
            # responses until each compact package succeeds.
            if len(ids) <= 1:
                raise
            midpoint = len(ids) // 2
            result = translate_batch(ids[:midpoint])
            result.update(translate_batch(ids[midpoint:]))
            return result

    batches = [
        missing[start:start + batch_size]
        for start in range(0, total, batch_size)
    ]
    workers = min(len(batches), max(1, int(concurrency)))
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(translate_batch, ids): ids
            for ids in batches
        }
        for future in as_completed(futures):
            ids = futures[future]
            accepted = future.result()
            still_absent = sorted(set(ids) - set(accepted))
            if still_absent:
                raise RuntimeError(
                    "GLM 未返回完整中文翻译：" + ", ".join(still_absent)
                )
            for node_id, translated in accepted.items():
                cached[node_id] = {
                    **translated,
                    "source_fingerprint": _source_fingerprint(nodes[node_id]),
                }
            # Only the main thread mutates and persists the shared cache. A
            # completed package is therefore resumable even if another request
            # is interrupted or rejected by the API.
            save_cache(cached, output_path or TRANSLATION_CACHE)
            completed += len(ids)
            emit_progress(
                100 * completed / total,
                f"英文内容并行翻译 {completed}/{total}（并发 {workers}）",
            )
    return cached


def apply_translations_to_attributes(
    attributes_path: Path, translations: dict[str, dict[str, str]],
) -> None:
    """Attach final batched translations without changing English evidence."""
    if not attributes_path.is_file():
        return
    rendered = []
    for line in attributes_path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            rendered.append(line)
            continue
        for node in item.get("category_path", []):
            if not isinstance(node, dict):
                continue
            translated = translations.get(str(node.get("id", "")), {})
            if translated:
                node.update(translated)
        category_path = item.get("category_path", [])
        if category_path and isinstance(category_path[-1], dict):
            leaf_translation = translations.get(
                str(category_path[-1].get("id", "")), {}
            )
            if leaf_translation:
                attributes_zh = item.get("attributes_zh", {})
                attributes_zh = (
                    dict(attributes_zh) if isinstance(attributes_zh, dict) else {}
                )
                attributes_zh["category"] = leaf_translation["label_zh"]
                item["attributes_zh"] = attributes_zh
        identity = translations.get(f"identity.{item.get('instance_id', '')}", {})
        if identity:
            item["display_name_zh"] = identity["label_zh"]
            item["object_description_zh"] = identity["definition_zh"]
        # Detector/reviewer candidates, scene labels and purpose labels are not
        # part of the identity result and are intentionally not persisted here.
        item.pop("sam_name_candidates", None)
        item.pop("selected_sam_candidate_number", None)
        item.pop("scene", None)
        item.pop("scene_label", None)
        item.pop("purpose", None)
        item.pop("purpose_label", None)
        rendered.append(json.dumps(item, ensure_ascii=False))
    temporary = attributes_path.with_suffix(attributes_path.suffix + ".translate.tmp")
    temporary.write_text("\n".join(rendered) + "\n", encoding="utf-8")
    temporary.replace(attributes_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attributes", type=Path, default=ATTR_CACHE)
    parser.add_argument("--output", type=Path, default=TRANSLATION_CACHE)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.environ.get("WORDNET_TRANSLATION_BATCH_SIZE", "100")),
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=int(os.environ.get(
            "WORDNET_TRANSLATION_CONCURRENCY",
            str(min(8, int(os.environ.get("VLM_API_CONCURRENCY", "4")))),
        )),
    )
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.concurrency <= 0:
        parser.error("--concurrency must be positive")
    nodes = collect_nodes(args.attributes)
    cached = load_cache(args.output)
    backend = openai_backend_from_env() if any(
        node_id not in cached
        or (
            node_id not in ROOT_TRANSLATION
            and cached[node_id].get("source_fingerprint")
            != _source_fingerprint(nodes[node_id])
        )
        for node_id in nodes
    ) else None
    translations = translate_missing(
        nodes, cached, backend, args.batch_size, output_path=args.output,
        concurrency=args.concurrency,
    )
    save_cache(translations, args.output)
    apply_translations_to_attributes(args.attributes, translations)
    print(json.dumps({
        "nodes": len(nodes),
        "translations": sum(node_id in translations for node_id in nodes),
        "output": str(args.output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
