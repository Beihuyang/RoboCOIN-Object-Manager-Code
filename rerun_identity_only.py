#!/usr/bin/env python3
"""Refresh names/descriptions only; never classify, label attributes or rebuild."""
import json
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone

import stage3_attribute as stage
import whole_tree_category_dedup as storage
from vlm_backend import openai_backend_from_env


IDENTITY_FIELDS = {
    'object_name_hint', 'display_name_zh', 'object_description', 'object_description_zh',
    'sam_name_candidates', 'selected_sam_candidate_number', 'identity_only_raw_output',
    'identity_only_version', 'identity_only_run_id',
}


def name_one(row, backend, run_id, images=None):
    candidates = stage._sam_prompt_candidates(row)
    images = stage._judgment_images(row) if images is None else images
    prompt = stage._object_name_prompt(candidates)
    last_error = None
    for attempt in range(3):
        try:
            answer, raw = backend.generate_json(images, prompt, max_new_tokens=1024 * (attempt + 1))
            for key in ('object_name', 'object_name_zh', 'object_description', 'object_description_zh'):
                if not isinstance(answer.get(key), str) or not answer[key].strip():
                    raise ValueError('名称或描述字段缺失')
            if candidates and 'candidate_index' not in answer:
                raise ValueError('必须返回candidate_index，选候选词为1起始编号，全部不符为0')
            name, index = stage._choose_object_name(answer, candidates)
            updated = deepcopy(row)
            updated.update(object_name_hint=name, display_name_zh=answer['object_name_zh'].strip(),
                           object_description=answer['object_description'].strip(),
                           object_description_zh=answer['object_description_zh'].strip(),
                           sam_name_candidates=candidates, selected_sam_candidate_number=index,
                           identity_only_raw_output=raw, identity_only_version=stage.PROMPT_VERSION,
                           identity_only_run_id=run_id)
            assert {k:v for k,v in updated.items() if k not in IDENTITY_FIELDS} == {
                k:v for k,v in row.items() if k not in IDENTITY_FIELDS}
            return updated
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            last_error = exc
            prompt += '\n请修正输出：' + str(exc)
    raise RuntimeError(str(last_error))


def run(work=storage.WORK_DIR, backend=None):
    path = work/'attributes.jsonl'
    paths = storage.tracked_paths(path, work, True)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:6]
    snapshot = work/'identity_only_history'/run_id
    (snapshot/'before').mkdir(parents=True)
    before = {k:storage.fingerprint(p) for k,p in paths.items()}
    storage.write_json(snapshot/'manifest.json', {'status':'running','before':before,'paths':{k:str(v) for k,v in paths.items()}})
    for k,p in paths.items():
        if p.is_dir():shutil.copytree(p,snapshot/'before'/k)
        elif p.is_file():shutil.copy2(p,snapshot/'before'/k)
    raw = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = storage.selected_rows(raw)
    backend = backend or openai_backend_from_env()
    completed, failures = {}, {}
    storage.progress(0,f'仅重跑名称和描述：{len(rows)}个物体；不会运行分类、属性、去重或重建')
    with ThreadPoolExecutor(max_workers=min(50,max(1,int(getattr(backend,'concurrency',1))))) as pool:
        futures = {pool.submit(name_one,r,backend,run_id):r['instance_id'] for r in rows}
        for future in as_completed(futures):
            i = futures[future]
            try:completed[i] = future.result()
            except Exception as exc:failures[i] = f'{type(exc).__name__}: {exc}'
            done = len(completed)+len(failures)
            if done % 25 == 0 or done == len(rows):
                storage.write_json(snapshot/'checkpoint.json',{'rows':list(completed.values()),'failures':failures})
            storage.progress(95*done/len(rows),f'名称与描述 {done}/{len(rows)}，成功{len(completed)}，失败{len(failures)}')
    if any(storage.fingerprint(p)!=before[k] for k,p in paths.items()):
        raise RuntimeError('处理期间原数据发生修改，结果保存在检查点，未覆盖')
    updated_raw = [completed.get(r.get('instance_id'),r) for r in raw]
    overrides = json.loads(paths['overrides'].read_text()) if paths['overrides'].is_file() else None
    if overrides is not None:
        for i,r in completed.items():
            if isinstance(overrides.get(i),dict) and 'display_name_zh' in overrides[i]:
                overrides[i]['display_name_zh'] = r['display_name_zh']
    try:
        tmp = path.with_suffix('.identity.tmp')
        tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in updated_raw))
        tmp.replace(path)
        if overrides is not None:storage.write_json(paths['overrides'],overrides)
        protected = {k:p for k,p in paths.items() if k not in ('attributes','overrides')}
        if any(storage.fingerprint(p)!=before[k] for k,p in protected.items()):
            raise RuntimeError('仅命名任务不得修改分类树、属性库或稳定ID记录')
    except BaseException:
        # Only the two written files are restored. Other data is never rewritten.
        storage.restore_snapshot(snapshot,{k:paths[k] for k in ('attributes','overrides')})
        raise
    report = {'run_id':run_id,'objects':len(rows),'updated':len(completed),'failures':failures,
              'selected_candidates':sum(bool(r['selected_sam_candidate_number']) for r in completed.values())}
    storage.write_json(snapshot/'result.json',report)
    storage.write_json(snapshot/'manifest.json',{'status':'applied','before':before,'report':report})
    storage.progress(100,f'仅名称和描述完成：{len(completed)}/{len(rows)}；后续流程未运行')
    return report


if __name__=='__main__':run()
