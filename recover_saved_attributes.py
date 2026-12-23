#!/usr/bin/env python3
"""Recover discarded controlled values from saved responses, with no model calls."""
import json
import shutil
import uuid
from copy import deepcopy
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

from attribute_values import ATTRIBUTE_KEYS,parse_attributes,resolve_attribute,saved_attribute_answer
import whole_tree_category_dedup as storage

ONTOLOGY=Path(__file__).resolve().parent/'ontology/attribute_taxonomies.json'


def compact_path(path):return [{k:v for k,v in n.items() if k!='children'} for n in path]


def recover_row(original,roots,override=None):
    row=deepcopy(original)
    override=override or {};manual=override.get('attributes',override)
    answer,provenance=saved_attribute_answer(row)
    parsed=parse_attributes(answer,roots)
    records=[];validation={};errors={}
    for key,root in roots.items():
        result=parsed[key];current_value=manual.get(key,row['attributes'].get(key))
        current=resolve_attribute(root,current_value)
        can_restore=key not in manual and current['status'] in ('model_unknown','parse_error') and result['status'] not in ('model_unknown','parse_error')
        if can_restore:
            current=result;node=result['path'][-1]
            records.append({'field':key,'before':row['attributes'].get(key),'received':result['received'],
                            'accepted_id':node['id'],'after':node['label'],'source':provenance})
            row['attributes'][key]=node['label']
            row.setdefault('attributes_zh',{})[key]=node['label_zh']
            row.setdefault('attribute_paths',{})[key]=compact_path(result['path'])
        is_error=current['status']=='parse_error' or (current['status']=='model_unknown' and result['status']=='parse_error' and key not in manual)
        if is_error:
            errors[key]=result.get('error',current.get('error','属性无法解析'))
            row.setdefault('attributes_zh',{})[key]='解析失败'
        status='parse_error' if is_error else ('model_unknown' if current['status']=='model_unknown' else current['status'])
        validation[key]={'status':status,'accepted_id':None if is_error else current['accepted_id'],
                         'model_status':result['status'],'received':result['received'],
                         'source':'manual_override' if key in manual else provenance if can_restore or status in ('model_unknown','parse_error') else 'preserved_existing'}
    row['attribute_validation']=validation
    row['attribute_parse_complete']=not errors
    row['attribute_parse_errors']=errors
    row['annotation_complete']=bool(original.get('annotation_complete') or original.get('attribute_parse_complete') is False) and not errors
    if records:row['attribute_recovery']={'source':provenance,'fields':records}
    return row,records


def stats(rows):
    return {'objects':len(rows),
            'unknown_fields':sum(r.get('attributes_zh',{}).get(k)=='无法判断' for r in rows for k in ATTRIBUTE_KEYS),
            'all_unknown_objects':sum(all(r.get('attributes_zh',{}).get(k)=='无法判断' for k in ATTRIBUTE_KEYS) for r in rows),
            'parse_error_objects':sum(bool(r.get('attribute_parse_errors')) for r in rows)}


def migrate_texture_row(original,roots,override=None):
    row=deepcopy(original);override=override if override is not None else {}
    manual=override.get('attributes',override)
    value=manual.get('texture',row['attributes'].get('texture'))
    result=resolve_attribute(roots['texture'],value)
    if result['status']=='parse_error':raise ValueError('纹理无法明确映射，未迁移：'+str(value))
    node=result['path'][-1]
    old_path=row.get('attribute_paths',{}).get('texture',[])
    old_id=old_path[-1].get('id') if old_path else None
    changed=old_id!=node['id'] or row['attributes'].get('texture')!=node['label'] or row.get('attributes_zh',{}).get('texture')!=node['label_zh']
    row['attributes']['texture']=node['label']
    row.setdefault('attributes_zh',{})['texture']=node['label_zh']
    row.setdefault('attribute_paths',{})['texture']=compact_path(result['path'])
    previous=row.get('attribute_validation',{}).get('texture',{})
    row.setdefault('attribute_validation',{})['texture']={
        'status':result['status'],'accepted_id':node['id'],'received':previous.get('received',value),
        'previous_accepted_id':old_id,'source':'texture_schema_migration',
    }
    errors=row.get('attribute_parse_errors',{}).copy();errors.pop('texture',None)
    row['attribute_parse_errors']=errors;row['attribute_parse_complete']=not errors
    row['annotation_complete']=bool(original.get('annotation_complete') or original.get('attribute_parse_complete') is False) and not errors
    row['texture_schema_version']='texture5-v1'
    if 'texture' in manual:
        manual['texture']=node['label']
        override.setdefault('attributes_zh',{})['texture']=node['label_zh']
    records=[{'field':'texture','before':original['attributes'].get('texture'),'received':value,
              'accepted_id':node['id'],'after':node['label'],'source':'texture_schema_migration'}] if changed else []
    return row,records


def run(work=storage.WORK_DIR,skip_library=False,mode='recover'):
    import dedup_tree,stage4_dedup
    work=Path(work).resolve()
    if mode not in ('recover','texture'):raise ValueError('未知属性迁移模式')
    if not skip_library and work!=storage.WORK_DIR.resolve():raise ValueError('独立目录必须skip_library')
    path=work/'attributes.jsonl';paths=storage.tracked_paths(path,work,not skip_library)
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_'+uuid.uuid4().hex[:6]
    snapshot=work/('texture_migration_history' if mode=='texture' else 'attribute_recovery_history')/run_id;(snapshot/'before').mkdir(parents=True)
    manifest={'status':'preparing','run_id':run_id,'before':{k:storage.fingerprint(p) for k,p in paths.items()},'paths':{k:str(v) for k,v in paths.items()},'ontology_fingerprint':storage.fingerprint(ONTOLOGY)}
    for k,p in paths.items():
        if p.is_dir():shutil.copytree(p,snapshot/'before'/k)
        elif p.is_file():shutil.copy2(p,snapshot/'before'/k)
    storage.write_json(snapshot/'manifest.json',manifest)
    legacy_schema=work/'attribute_schema_before_texture5.json'
    if mode=='texture' and legacy_schema.is_file():shutil.copy2(legacy_schema,snapshot/'before/previous_texture_schema.json')
    roots=json.loads(ONTOLOGY.read_text())['attributes']
    raw=[json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    rows=[r for r in raw if 'error' not in r and 'attributes' in r and r.get('library_eligible',True) and r.get('category_path')]
    overrides=json.loads(paths['overrides'].read_text()) if paths['overrides'].is_file() else {}
    updated=[];changes={}
    for r in rows:
        new,records=(migrate_texture_row if mode=='texture' else recover_row)(r,roots,overrides.get(r['instance_id']))
        if mode=='texture':
            for key in ATTRIBUTE_KEYS:
                if key!='texture' and r['attributes'].get(key)!=new['attributes'].get(key):raise ValueError('纹理迁移不能修改其他属性')
        for field in ('instance_id','object_name_hint','display_name_zh','object_description','object_description_zh','category_path','category_node_id','category_synset','raw_output'):
            if r.get(field)!=new.get(field):raise ValueError('属性恢复不能修改分类、名称、描述或原始返回')
        updated.append(new)
        if records:changes[r['instance_id']]=records
    before_layout=json.loads(paths['tree'].read_text())
    nodes={n['id']:n for n in before_layout['nodes']}
    placements={i:c['node_id'] for c in before_layout['clusters'] for i in c['member_ids']}
    ids={r['instance_id'] for r in updated};trash=set(before_layout.get('trash_instance_ids',[])) & ids
    grouping=deepcopy(updated)
    for r in grouping:
        values=overrides.get(r['instance_id'],{});values=values.get('attributes',values)
        for key in ATTRIBUTE_KEYS:
            if key in values:
                r['attributes'][key]=values[key]
                r.get('attribute_paths',{}).pop(key,None)
        if r['instance_id'] not in trash:
            node_id=placements[r['instance_id']]
            r['category_path']=storage.path_to_node(nodes,node_id)
            r['attributes']['category']=nodes[node_id]['label']
    layout=dedup_tree.generate_layout(grouping)
    layout['nodes']=deepcopy(before_layout['nodes'])
    for c in layout['clusters']:
        c['member_ids']=[i for i in c['member_ids'] if i not in trash]
        c['id']=dedup_tree._cluster_id(c['node_id'],c['member_ids'])
    layout['clusters']=[c for c in layout['clusters'] if c['member_ids']]
    layout['trash_instance_ids']=sorted(trash)
    # Preserve human node placements and names, but not the erroneous old merges.
    old_groups={(c['node_id'],tuple(sorted(c['member_ids']))):c for c in before_layout['clusters']}
    for c in layout['clusters']:
        old=old_groups.get((c['node_id'],tuple(sorted(c['member_ids']))))
        if old:
            for key in ('manual_name','name','name_zh','label','label_zh'):
                if key in old:c[key]=old[key]
    effective=deepcopy(updated)
    for r in effective:
        v=overrides.get(r['instance_id'],{});v=v.get('attributes',v)
        for k in ATTRIBUTE_KEYS:
            if k in v:r['attributes'][k]=v[k];r.get('attribute_paths',{}).pop(k,None)
    layout['source_fingerprint']=stage4_dedup.items_fingerprint(effective)
    assigned=Counter(i for c in layout['clusters'] for i in c['member_ids']);assigned.update(trash)
    if assigned!=Counter(ids):raise ValueError('恢复后物体归属不完整或重复')
    if {i:c['node_id'] for c in layout['clusters'] for i in c['member_ids']}!=placements:raise ValueError('恢复属性不能改变类别归属')
    report={'run_id':run_id,'operation':mode,'before':stats(rows),'after':stats(updated),'restored_objects':len(changes),
            'restored_fields':sum(len(v) for v in changes.values()),'clusters_before':len(before_layout['clusters']),
            'clusters_after':len(layout['clusters']),'changes':changes,'glm_calls':0}
    if mode=='texture':
        report['texture_counts_before']=dict(Counter(r.get('attributes_zh',{}).get('texture') for r in rows))
        report['texture_counts_after']=dict(Counter(r.get('attributes_zh',{}).get('texture') for r in updated))
    storage.write_json(snapshot/'report.json',report)
    if storage.fingerprint(ONTOLOGY)!=manifest['ontology_fingerprint'] or any(storage.fingerprint(p)!=manifest['before'][k] for k,p in paths.items()):raise RuntimeError('处理期间原数据发生修改，未覆盖')
    storage.progress(70,f'纹理归并完成，重新分簇；未调用GLM' if mode=='texture' else f'从原始返回恢复{report["restored_fields"]}项属性，重新分簇；未调用GLM')
    manifest['status']='applying';storage.write_json(snapshot/'manifest.json',manifest)
    cache_path=stage4_dedup.ATTR_CACHE
    try:
        lookup={r['instance_id']:r for r in updated};tmp=path.with_suffix('.recovery.tmp')
        tmp.write_text(''.join(json.dumps(lookup.get(r.get('instance_id'),r),ensure_ascii=False)+'\n' for r in raw));tmp.replace(path)
        if mode=='texture' and paths['overrides'].is_file():storage.write_json(paths['overrides'],overrides)
        storage.write_json(paths['tree'],layout)
        if not skip_library:
            stage4_dedup.ATTR_CACHE=path;dedup_tree.rebuild_library(layout)
        manifest['after']={k:storage.fingerprint(p) for k,p in paths.items()};manifest['status']='applied';storage.write_json(snapshot/'manifest.json',manifest)
    except BaseException:
        storage.restore_snapshot(snapshot,paths);manifest['status']='rolled_back';storage.write_json(snapshot/'manifest.json',manifest);raise
    finally:stage4_dedup.ATTR_CACHE=cache_path
    storage.progress(100,f'纹理归并完成：5种加无法判断，{len(layout["clusters"])}个簇' if mode=='texture' else f'属性恢复完成：{report["restored_fields"]}项，{len(layout["clusters"])}个簇')
    return report


if __name__=='__main__':run()
