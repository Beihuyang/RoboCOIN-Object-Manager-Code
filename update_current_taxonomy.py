#!/usr/bin/env python3
"""Remove fallback/medical categories, migrate paper, and reclassify medical objects."""
import json
import shutil
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import stage3_attribute as stage
import whole_tree_category_dedup as review
from manual_taxonomy import ROOT_ID, TAXONOMY_VERSION, ManualTaxonomy, _base_nodes
from vlm_backend import openai_backend_from_env


def transform(rows, layout):
    rows = deepcopy(rows)
    fixed = {n['id']:n for n in _base_nodes()}
    nodes = {n['id']:n for n in layout['nodes']}
    placements = {i:c['node_id'] for c in layout['clusters'] for i in c['member_ids']}
    tissue = next(n for n in fixed.values() if n.get('label_zh') == '纸巾与纸板')
    knife = next((n for n in nodes.values() if n.get('label_zh') == '刀' and nodes.get(n.get('parent_id'),{}).get('label_zh') == '武器'), None)
    affected = []
    for row in rows:
        node = deepcopy(nodes.get(placements.get(row['instance_id'])) or nodes[row['category_path'][-1]['id']])
        old_path = review.path_to_node(nodes,node['id'])
        if any(n.get('label_zh') == '医护用品' for n in old_path):
            affected.append(row['instance_id'])
            node = fixed[ROOT_ID]
        elif node.get('label_zh') in ('纸', '纸板', '纸巾'):
            node.update(parent_id=tissue['id'])
        elif node.get('label_zh') == '刀刃' and knife is not None and any(n.get('label_zh')=='武器' for n in old_path):
            node = deepcopy(knife)
        elif any(n.get('label_zh') == '待核对' and n.get('parent_id') == ROOT_ID for n in old_path):
            node = fixed[ROOT_ID]
        elif node.get('is_fallback') or node.get('label_zh') == '待核对':
            node = deepcopy(nodes[node['parent_id']])
        if node['id'] in fixed:
            path = review.path_to_node(fixed,node['id'])
        else:
            path = [fixed[ROOT_ID],fixed[node['parent_id']],node]
        row.update(category_path=path, category_node_id=node['id'],category_synset=node['id'],
                   wordnet_selection_version=stage.WORDNET_SELECTION_VERSION)
        row['attributes']['category'] = path[-1]['label']
        row.setdefault('attributes_zh',{})['category'] = path[-1]['label_zh']
        row.pop('category_review',None)
        row.pop('wordnet_warning',None)
    return rows, affected


def main():
    w=review.WORK_DIR
    path=w/'attributes.jsonl'
    paths=review.tracked_paths(path,w,True)
    snapshot=w/'parent_fallback_migration_history'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    (snapshot/'before').mkdir(parents=True)
    before={k:review.fingerprint(p) for k,p in paths.items()}
    review.write_json(snapshot/'manifest.json',{'before':before,'paths':{k:str(v) for k,v in paths.items()}})
    for k,p in paths.items():
        if p.is_dir():shutil.copytree(p,snapshot/'before'/k)
        elif p.is_file():shutil.copy2(p,snapshot/'before'/k)
    raw=[json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    original=review.selected_rows(raw)
    rows,affected=transform(original,json.loads(paths['tree'].read_text()))
    review.progress(0,f'待核对物体已移至父节点，开始重新分类{len(affected)}个医护物体')
    dynamic={r['category_path'][-1]['id']:r['category_path'][-1] for r in rows if len(r['category_path'])==3}
    temp_dynamic=snapshot/'new_dynamic.json'
    review.write_json(temp_dynamic,{'version':TAXONOMY_VERSION,'nodes':list(dynamic.values())})
    stage._MANUAL_TAXONOMY=ManualTaxonomy(temp_dynamic)
    backend=openai_backend_from_env()
    stage.set_vlm_api_backend(backend)
    by_id={r['instance_id']:r for r in rows}
    def classify(i):
        r=by_id[i]
        path,steps,_,_=stage._manual_taxonomy_choice(stage._judgment_images(r),r.get('object_name_hint',''),r.get('object_description',''),None,None,'api',r.get('display_name_zh',''),r.get('object_description_zh',''))
        return i,path,steps
    completed={}
    with ThreadPoolExecutor(max_workers=min(50,backend.concurrency)) as pool:
        futures=[pool.submit(classify,i) for i in affected]
        for future in as_completed(futures):
            i,chosen,steps=future.result()
            r=by_id[i]
            r.update(category_path=chosen,category_node_id=chosen[-1]['id'],category_synset=chosen[-1]['id'],category_steps=steps)
            r['attributes']['category']=chosen[-1]['label']
            r['attributes_zh']['category']=chosen[-1]['label_zh']
            completed[i]=chosen
            review.write_json(snapshot/'checkpoint.json',completed)
            review.progress(30*len(completed)/max(1,len(affected)),f'医护物体重新分类 {len(completed)}/{len(affected)}')
    assert {r['instance_id'] for r in rows}=={r['instance_id'] for r in original}
    for a,b in zip(original,rows):
        assert all(a['attributes'].get(k)==b['attributes'].get(k) for k in ('color','size','material','shape','texture'))
    review.tree_from_rows(rows)
    if any(review.fingerprint(p)!=before[k] for k,p in paths.items()):raise RuntimeError('原数据已改变，未覆盖')
    try:
        tmp=path.with_suffix('.parent.tmp')
        tmp.write_text(''.join(json.dumps(by_id.get(r.get('instance_id'),r),ensure_ascii=False)+'\n' for r in raw))
        tmp.replace(path)
        stage._MANUAL_TAXONOMY._save()
        shutil.copy2(temp_dynamic,paths['dynamic'])
        if paths['overrides'].is_file():
            overrides=json.loads(paths['overrides'].read_text())
            for i,v in overrides.items():
                if i in by_id:
                    for attrs in (v.get('attributes',v),v.get('attributes_zh',{})):
                        if isinstance(attrs,dict):attrs.pop('category',None)
            review.write_json(paths['overrides'],overrides)
    except BaseException:
        review.restore_snapshot(snapshot,paths)
        raise
    review.progress(30,'类别调整完成，继续类内去重与重建')
    result=review.run(path,backend)
    review.write_json(snapshot/'result.json',result)


if __name__=='__main__':main()
