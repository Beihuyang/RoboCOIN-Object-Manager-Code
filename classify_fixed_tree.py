#!/usr/bin/env python3
"""Classify existing named objects in the immutable tree, then cluster attributes."""
import json
import shutil
import uuid
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path

from fixed_taxonomy import FixedTaxonomy,CLASSIFICATION_VERSION,TAXONOMY_PATH
import whole_tree_category_dedup as storage


def snapshot_for(path,include_library,include_taxonomy=False):
    paths=storage.tracked_paths(path,path.parent,include_library)
    if include_taxonomy:paths['fixed_taxonomy']=TAXONOMY_PATH
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_'+uuid.uuid4().hex[:6]
    snapshot=path.parent/'whole_tree_dedup_history'/run_id
    (snapshot/'before').mkdir(parents=True)
    manifest={'status':'classifying','run_id':run_id,'mode':CLASSIFICATION_VERSION,
              'taxonomy_fingerprint':storage.fingerprint(TAXONOMY_PATH),
              'before':{k:storage.fingerprint(p) for k,p in paths.items()},'paths':{k:str(v) for k,v in paths.items()}}
    for k,p in paths.items():
        if p.is_dir():shutil.copytree(p,snapshot/'before'/k)
        elif p.is_file():shutil.copy2(p,snapshot/'before'/k)
    shutil.copy2(TAXONOMY_PATH,snapshot/'fixed_taxonomy.json')
    storage.write_json(snapshot/'manifest.json',manifest)
    return snapshot,paths,manifest


def effective_rows(raw,paths):
    rows=deepcopy(storage.selected_rows(raw))
    overrides=json.loads(paths['overrides'].read_text()) if paths['overrides'].is_file() else {}
    for r in rows:
        v=overrides.get(r['instance_id'],{});v=v.get('attributes',v)
        for k in ('color','size','material','shape','texture'):
            if k in v:r['attributes'][k]=v[k]
    return rows,overrides


def assign(row,taxonomy,node_id,steps=None):
    row=deepcopy(row);path=taxonomy.path_to(node_id)
    row.update(category_path=path,category_node_id=node_id,category_synset=node_id,
               wordnet_selection_version=CLASSIFICATION_VERSION,
               category_is_leaf=not taxonomy.children(node_id),wordnet_is_leaf=not taxonomy.children(node_id))
    if steps is not None:row['category_steps']=steps
    row['attributes']['category']=path[-1]['label']
    row.setdefault('attributes_zh',{})['category']=path[-1]['label_zh']
    row.pop('category_review',None);row.pop('wordnet_warning',None)
    return row


def commit(path,raw,rows,overrides,taxonomy,snapshot,paths,manifest,skip_library,allow_identity_updates=False,taxonomy_payload=None):
    import dedup_tree,stage4_dedup
    if taxonomy_payload is not None:
        if paths.get('fixed_taxonomy')!=TAXONOMY_PATH or taxonomy_payload.get('nodes')!=taxonomy.all_nodes():
            raise ValueError('修改固定树必须将原定义纳入快照，且新定义与结果树完全一致')
    layout=dedup_tree.generate_layout(rows)
    layout['nodes']=taxonomy.all_nodes()
    previous=json.loads(paths['tree'].read_text()) if paths['tree'].is_file() else {}
    ids={r['instance_id'] for r in rows}
    trash=set(previous.get('trash_instance_ids',[])) & ids
    for c in layout['clusters']:
        c['member_ids']=[i for i in c['member_ids'] if i not in trash]
        c['id']=dedup_tree._cluster_id(c['node_id'],c['member_ids'])
    layout['clusters']=[c for c in layout['clusters'] if c['member_ids']]
    layout['trash_instance_ids']=sorted(trash)
    assigned=[i for c in layout['clusters'] for i in c['member_ids']]+list(trash)
    if len(assigned)!=len(ids) or set(assigned)!=ids:raise ValueError('固定树聚类丢失或重复物体')
    if skip_library:layout['preview_instance_ids']=sorted(ids)
    layout['fixed_taxonomy_version']=CLASSIFICATION_VERSION
    plan={'merges':[],'renames':[],'review':[],'refinements':[]}
    report={'run_id':manifest['run_id'],'mode':CLASSIFICATION_VERSION,'objects':len(rows),
            'before_nodes':len(previous.get('nodes',[])),'after_nodes':len(taxonomy.nodes),
            'clusters':len(layout['clusters']),'plan':plan,'refinements':[],'review_objects':0,
            'leaf_objects':sum(not taxonomy.children(r['category_node_id']) for r in rows)}
    report['stopped_at_parent']=len(rows)-report['leaf_objects']
    if allow_identity_updates:
        report['identity_updated']=len(rows)
        report['selected_candidates']=sum(bool(r.get('selected_sam_candidate_number')) for r in rows)
    storage.write_json(snapshot/'report.json',report)
    storage.write_json(snapshot/'final_tree.json',layout)
    if storage.fingerprint(TAXONOMY_PATH)!=manifest['taxonomy_fingerprint'] or any(storage.fingerprint(p)!=manifest['before'][k] for k,p in paths.items()):
        raise RuntimeError('运行期间数据或固定树发生修改，结果已保留但未覆盖')
    lookup={r['instance_id']:r for r in rows}
    originals={r['instance_id']:r for r in storage.selected_rows(raw)}
    if lookup.keys()!=originals.keys():raise ValueError('固定树分类改变了物体ID集合')
    for i,r in lookup.items():
        values=overrides.get(i,{});values=values.get('attributes',values)
        if any(r['attributes'].get(k)!=values.get(k,originals[i]['attributes'].get(k)) for k in ('color','size','material','shape','texture')):
            raise ValueError('固定树分类不得修改五项物体属性')
        for k in ('object_name_hint','display_name_zh','object_description','object_description_zh'):
            if not allow_identity_updates and r.get(k)!=originals[i].get(k):raise ValueError('固定树分类不得改名或改描述')
    storage.progress(95,'固定树分类完成，按同节点五项属性聚类并保存')
    manifest['status']='applying';storage.write_json(snapshot/'manifest.json',manifest)
    try:
        tmp=path.with_suffix('.fixed.tmp')
        tmp.write_text(''.join(json.dumps(lookup.get(r.get('instance_id'),r),ensure_ascii=False)+'\n' for r in raw))
        tmp.replace(path)
        if taxonomy_payload is not None:storage.write_json(TAXONOMY_PATH,taxonomy_payload)
        if paths['overrides'].is_file():
            for i,v in overrides.items():
                if i in lookup:
                    if allow_identity_updates and 'display_name_zh' in v:
                        v['display_name_zh']=lookup[i]['display_name_zh']
                    for attrs in (v.get('attributes',v),v.get('attributes_zh',{})):
                        if isinstance(attrs,dict):attrs.pop('category',None)
            storage.write_json(paths['overrides'],overrides)
        storage.write_json(paths['tree'],layout)
        if not skip_library:
            stage4_dedup.ATTR_CACHE=path
            dedup_tree.rebuild_library(layout)
        storage.write_json(paths['state'],{'run_id':manifest['run_id']})
        manifest['after']={k:storage.fingerprint(p) for k,p in paths.items()}
        manifest['status']='applied';storage.write_json(snapshot/'manifest.json',manifest)
    except BaseException:
        storage.restore_snapshot(snapshot,paths)
        manifest['status']='rolled_back';storage.write_json(snapshot/'manifest.json',manifest)
        raise
    suffix='固定树定义已同步更新' if taxonomy_payload is not None else '没有新增或修改类别节点'
    storage.progress(100,f'固定树完成：{len(rows)}个物体，{len(layout["clusters"])}个簇；{suffix}')
    return report


def run(path=None,backend=None,reclassify=True,skip_library=False,rename=False):
    import stage3_attribute as stage
    from rerun_identity_only import name_one,IDENTITY_FIELDS
    if rename and not reclassify:raise ValueError('重新命名必须接续分类')
    path=Path(path or storage.WORK_DIR/'attributes.jsonl').resolve()
    if not skip_library and path.parent!=storage.WORK_DIR.resolve():raise ValueError('预览目录必须skip_library')
    taxonomy=FixedTaxonomy()
    snapshot,paths,manifest=snapshot_for(path,not skip_library)
    manifest['operation']='identity_classify' if rename else 'classify'
    manifest['prompt_version']=stage.PROMPT_VERSION
    storage.write_json(snapshot/'manifest.json',manifest)
    raw=[json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    from attribute_values import assert_no_parse_errors
    assert_no_parse_errors(raw)
    rows,overrides=effective_rows(raw,paths)
    if not reclassify:
        old=json.loads(paths['tree'].read_text()) if paths['tree'].is_file() else {}
        from stage4_dedup import items_fingerprint
        placements={i:c['node_id'] for c in old.get('clusters',[]) for i in c['member_ids']} if old.get('source_fingerprint')==items_fingerprint(rows) else {}
        updated=[]
        for r in rows:
            item=assign(r,taxonomy,placements.get(r['instance_id'],r['category_path'][-1]['id']))
            item['wordnet_selection_version']=r['wordnet_selection_version']
            updated.append(item)
        rows=updated
        return commit(path,raw,rows,overrides,taxonomy,snapshot,paths,manifest,skip_library)
    from vlm_backend import openai_backend_from_env
    backend=backend or openai_backend_from_env()
    stage.set_vlm_api_backend(backend);stage._MANUAL_TAXONOMY=taxonomy
    cached={};cached_identities={}
    for p in sorted(snapshot.parent.glob('*/classification_checkpoint.json'),key=lambda p:p.stat().st_mtime,reverse=True):
        try:
            m=json.loads((p.parent/'manifest.json').read_text())
            if (m.get('mode')==CLASSIFICATION_VERSION and m.get('operation','classify')==manifest['operation']
                and m.get('prompt_version')==stage.PROMPT_VERSION
                and m.get('before')==manifest['before']
                and m.get('taxonomy_fingerprint')==manifest['taxonomy_fingerprint']):
                cached=json.loads(p.read_text()).get('decisions',{})
                if rename:
                    for identity_file in (p.parent/'identities').glob('*.json'):
                        saved=json.loads(identity_file.read_text())
                        if IDENTITY_FIELDS<=saved.keys():cached_identities[identity_file.stem]=saved
                break
        except (OSError,ValueError,KeyError):pass
    decisions={};failures={}
    def classify(row):
        i=row['instance_id']
        if i in cached and cached[i].get('node_id') in taxonomy.nodes and (not rename or IDENTITY_FIELDS<=cached[i].get('identity',{}).keys()):return i,cached[i]
        images=stage._judgment_images(row)
        identity={}
        if rename:
            row={**row,**cached_identities[i]} if i in cached_identities else name_one(row,backend,manifest['run_id'],images=images)
            identity={k:row[k] for k in IDENTITY_FIELDS}
            # Keep the completed naming call even if classification fails.
            storage.write_json(snapshot/'identities'/f'{i}.json',identity)
        for attempt in range(3):
            try:
                path,steps,_,_=stage._manual_taxonomy_choice(images,row.get('object_name_hint',''),row.get('object_description',''),None,None,'api',row.get('display_name_zh',''),row.get('object_description_zh',''))
                break
            except RuntimeError as exc:
                if attempt==2 or not any(s in str(exc) for s in ('1210','空 content')):raise
        return i,{'node_id':path[-1]['id'],'steps':steps,'identity':identity}
    label='重新命名、描述并分类' if rename else '固定树分类'
    storage.progress(0,f'{label}：{len(rows)}个物体，每次分类输入全部{len(taxonomy.nodes)}节点，保留五项属性，并发{min(50,max(1,int(backend.concurrency)))}')
    with ThreadPoolExecutor(max_workers=min(50,max(1,int(backend.concurrency)))) as pool:
        futures={pool.submit(classify,r):r['instance_id'] for r in rows}
        for future in as_completed(futures):
            try:
                i,decision=future.result();decisions[i]=decision
            except Exception as exc:failures[futures[future]]=f'{type(exc).__name__}: {exc}'
            done=len(decisions)+len(failures)
            if done%25==0 or done==len(rows):storage.write_json(snapshot/'classification_checkpoint.json',{'decisions':decisions,'failures':failures})
            storage.progress(90*done/len(rows),f'{label} {done}/{len(rows)}，失败{len(failures)}')
    if failures:raise RuntimeError('部分分类请求失败，未覆盖数据；成功结果可续跑：'+json.dumps(failures,ensure_ascii=False))
    rows=[assign({**r,**decisions[r['instance_id']].get('identity',{})},taxonomy,decisions[r['instance_id']]['node_id'],decisions[r['instance_id']]['steps']) for r in rows]
    return commit(path,raw,rows,overrides,taxonomy,snapshot,paths,manifest,skip_library,allow_identity_updates=rename)


if __name__=='__main__':run()
