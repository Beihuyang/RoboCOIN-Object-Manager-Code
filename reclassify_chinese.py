#!/usr/bin/env python3
"""Migrate existing annotations to Chinese scope taxonomy without rerunning attributes."""
import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone

import stage3_attribute as stage
import whole_tree_category_dedup as review
from manual_taxonomy import ManualTaxonomy, TAXONOMY_VERSION
from vlm_backend import openai_backend_from_env


def migrate_row(row, backend):
    row = deepcopy(row)
    images = stage._judgment_images(row)
    if not row.get('display_name_zh') or not row.get('object_description_zh'):
        answer, _ = backend.generate_json(images, stage._object_name_prompt(), max_new_tokens=2048)
        for key in ('object_name', 'object_name_zh', 'object_description', 'object_description_zh'):
            if not isinstance(answer.get(key), str) or not answer[key].strip():
                raise ValueError('中文名称或描述缺失')
        row.update(object_name_hint=answer['object_name'], display_name_zh=answer['object_name_zh'],
                   object_description=answer['object_description'], object_description_zh=answer['object_description_zh'])
    path, steps, _, _ = stage._manual_taxonomy_choice(
        images, row.get('object_name_hint', ''), row.get('object_description', ''),
        None, None, 'api', row['display_name_zh'], row['object_description_zh'])
    row.update(category_path=path, category_node_id=path[-1]['id'], category_synset=path[-1]['id'],
               category_steps=steps, wordnet_selection_version=stage.WORDNET_SELECTION_VERSION)
    row['attributes']['category'] = path[-1]['label']
    row.setdefault('attributes_zh', {})['category'] = path[-1]['label_zh']
    row.pop('category_review', None)
    row.pop('wordnet_warning', None)
    return row


def main():
    work = review.WORK_DIR
    path = work / 'attributes.jsonl'
    paths = review.tracked_paths(path, work, True)
    snapshot = work / 'chinese_migration_history' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    snapshot.mkdir(parents=True)
    before = {role: review.fingerprint(p) for role, p in paths.items()}
    review.write_json(snapshot / 'manifest.json', {'before': before, 'paths': {k: str(v) for k, v in paths.items()}})
    for role, p in paths.items():
        if p.is_dir(): shutil.copytree(p, snapshot / role)
        elif p.is_file(): shutil.copy2(p, snapshot / role)
    raw = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = review.selected_rows(raw)
    backend = openai_backend_from_env()
    stage.set_vlm_api_backend(backend)
    stage._MANUAL_TAXONOMY = ManualTaxonomy(snapshot / 'new_dynamic.json')
    completed = {}
    failures = {}
    review.progress(0, f'中文分类迁移：{len(rows)}个物体，五项属性保持不变，快照已保存')
    with ThreadPoolExecutor(max_workers=min(50, backend.concurrency)) as pool:
        futures = {pool.submit(migrate_row, r, backend): r for r in rows}
        for future in as_completed(futures):
            original = futures[future]
            try:
                updated = future.result()
            except Exception as exc:
                # Preserve the instance and attributes in the explicit fallback.
                updated = deepcopy(original)
                taxonomy = stage._MANUAL_TAXONOMY
                leaf = taxonomy.node('manual.root')
                updated.update(category_path=taxonomy.path_to(leaf['id']), category_node_id=leaf['id'],
                               category_synset=leaf['id'], wordnet_selection_version=stage.WORDNET_SELECTION_VERSION)
                updated['attributes']['category'] = leaf['label']
                updated.setdefault('attributes_zh', {})['category'] = leaf['label_zh']
                updated.pop('category_review', None)
                failures[original['instance_id']] = f'{type(exc).__name__}: {exc}'
            completed[original['instance_id']] = updated
            if len(completed) % 25 == 0 or len(completed) == len(rows):
                review.write_json(snapshot / 'checkpoint.json', {'rows': list(completed.values()), 'failures': failures})
            review.progress(65 * len(completed) / len(rows), f'中文分类 {len(completed)}/{len(rows)}，失败兜底{len(failures)}')
    if any(review.fingerprint(p) != before[k] for k, p in paths.items()):
        raise RuntimeError('迁移期间原数据发生修改，保留检查点但不覆盖')
    temporary = path.with_suffix('.migration.tmp')
    temporary.write_text(''.join(json.dumps(completed.get(r.get('instance_id'), r), ensure_ascii=False) + '\n' for r in raw))
    stage._MANUAL_TAXONOMY._save()
    shutil.copy2(snapshot / 'new_dynamic.json', paths['dynamic'])
    temporary.replace(path)
    # Old category-only human overrides cannot override the new taxonomy.
    if paths['overrides'].is_file():
        overrides = json.loads(paths['overrides'].read_text())
        for i, entry in overrides.items():
            if i not in completed: continue
            for values in (entry.get('attributes', entry), entry.get('attributes_zh', {})):
                if isinstance(values, dict): values.pop('category', None)
        review.write_json(paths['overrides'], overrides)
    review.progress(65, '中文分类完成，开始各大类并行去重与聚类')
    report = review.run(path, backend)
    review.write_json(snapshot / 'result.json', {'report': report, 'failures': failures})


if __name__ == '__main__':
    main()
