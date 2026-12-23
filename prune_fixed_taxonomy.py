#!/usr/bin/env python3
"""Remove requested fixed branches, reclassify their members and prune empty leaves."""
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import classify_fixed_tree as pipeline
import whole_tree_category_dedup as storage
from fixed_taxonomy import FixedTaxonomy, ROOT_ID, TAXONOMY_PATH

REMOVED_BRANCHES = ('武器', '烟草制品', '交通工具')


def taxonomy_from(data):
    with TemporaryDirectory() as work:
        path = Path(work)/'taxonomy.json'
        path.write_text(json.dumps(data, ensure_ascii=False))
        return FixedTaxonomy(path)


def remove_branches(taxonomy, names):
    removed = {n['id'] for n in taxonomy.all_nodes()
               if any(a['label_zh'] in names for a in taxonomy.path_to(n['id']))}
    if ROOT_ID in removed:raise ValueError('不能删除根节点')
    return removed


def prune_empty(taxonomy, occupied):
    # Keep occupied nodes and every ancestor: this also removes newly empty parents.
    keep = {ROOT_ID}
    for node_id in occupied:
        keep.update(n['id'] for n in taxonomy.path_to(node_id))
    return [n for n in taxonomy.all_nodes() if n['id'] in keep]


def run(path=None, backend=None, skip_library=False, taxonomy_path=None):
    import stage3_attribute as stage
    from attribute_values import assert_no_parse_errors
    from stage4_dedup import items_fingerprint
    from vlm_backend import openai_backend_from_env

    path = Path(path or storage.WORK_DIR/'attributes.jsonl').resolve()
    taxonomy_path = Path(taxonomy_path or TAXONOMY_PATH)
    if taxonomy_path != pipeline.TAXONOMY_PATH:raise ValueError('固定树快照路径不匹配')
    if not skip_library and path.parent != storage.WORK_DIR.resolve():raise ValueError('预览目录必须skip_library')
    original_data = json.loads(taxonomy_path.read_text())
    original = FixedTaxonomy(taxonomy_path)
    snapshot, paths, manifest = pipeline.snapshot_for(path, not skip_library, include_taxonomy=True)
    manifest.update(operation='prune_fixed_branches', removed_branch_names=list(REMOVED_BRANCHES),
                    prompt_version=stage.PROMPT_VERSION)
    storage.write_json(snapshot/'manifest.json', manifest)
    raw = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert_no_parse_errors(raw)
    rows, overrides = pipeline.effective_rows(raw, paths)
    previous = json.loads(paths['tree'].read_text()) if paths['tree'].is_file() else {}
    if previous and previous.get('source_fingerprint') != items_fingerprint(rows):
        raise RuntimeError('当前树与标注不一致，未修改数据，请先完成同步')
    placements = {i:c['node_id'] for c in previous.get('clusters',[]) for i in c['member_ids']}
    rows = [pipeline.assign(r, original, placements.get(r['instance_id'], r['category_path'][-1]['id'])) for r in rows]
    removed = remove_branches(original, REMOVED_BRANCHES)
    candidate_data = {**original_data, 'version':original_data.get('version',1)+1,
                      'nodes':[n for n in original.all_nodes() if n['id'] not in removed]}
    for node in candidate_data['nodes']:
        if node['label_zh']=='球体':
            node['definition_zh']='几何球形玩具、玩具弹珠；体育用球归球类用品，排除真实弹药，有其他明确实体身份时按其本体归类。'
    candidate = taxonomy_from(candidate_data)
    affected = [r for r in rows if r['category_node_id'] in removed]
    decisions = {};failures = {}
    manifest['affected_instance_ids'] = [r['instance_id'] for r in affected]
    storage.write_json(snapshot/'manifest.json', manifest)
    storage.progress(0,f'删除三个分支：重新分类{len(affected)}个物体，其他{len(rows)-len(affected)}个保留归属')
    if affected:
        backend = backend or openai_backend_from_env()
        stage.set_vlm_api_backend(backend)
        stage._MANUAL_TAXONOMY = candidate
        def classify(row):
            images = stage._judgment_images(row)
            path, steps, _, _ = stage._manual_taxonomy_choice(
                images, row.get('object_name_hint',''), row.get('object_description',''), None,None,'api',
                row.get('display_name_zh',''),row.get('object_description_zh',''))
            return {'node_id':path[-1]['id'], 'steps':steps}
        with ThreadPoolExecutor(max_workers=min(50,max(1,int(backend.concurrency)))) as pool:
            futures = {pool.submit(classify,r):r['instance_id'] for r in affected}
            for future in as_completed(futures):
                i = futures[future]
                try:decisions[i] = future.result()
                except Exception as exc:failures[i] = f'{type(exc).__name__}: {exc}'
                storage.write_json(snapshot/'branch_checkpoint.json',{'decisions':decisions,'failures':failures})
                storage.progress(80*(len(decisions)+len(failures))/len(affected),f'分支物体重新分类 {len(decisions)+len(failures)}/{len(affected)}，失败{len(failures)}')
    if failures:raise RuntimeError('部分请求失败，原树和数据均未修改：'+json.dumps(failures,ensure_ascii=False))
    rows = [pipeline.assign(r,candidate,decisions[r['instance_id']]['node_id'],decisions[r['instance_id']]['steps'])
            if r['instance_id'] in decisions else r for r in rows]
    # Every stored record keeps a valid category reference, including records in the review trash.
    occupied = {r['category_node_id'] for r in rows}
    final_data = {**candidate_data, 'nodes':prune_empty(candidate, occupied)}
    final = taxonomy_from(final_data)
    rows = [pipeline.assign(r,final,r['category_node_id']) for r in rows]
    old_ids = set(original.nodes); final_ids = set(final.nodes)
    audit = {'removed_branches':[n for n in original.all_nodes() if n['id'] in removed],
             'empty_nodes_removed':[n for n in original.all_nodes() if n['id'] in old_ids-final_ids-removed],
             'reclassifications':[{'instance_id':r['instance_id'],'name':r.get('display_name_zh',''),
                 'before':original.path_to(r['category_node_id']),
                 'after':final.path_to(decisions[r['instance_id']]['node_id'])} for r in affected]}
    storage.write_json(snapshot/'taxonomy_changes.json',audit)
    report = pipeline.commit(path,raw,rows,overrides,final,snapshot,paths,manifest,skip_library,taxonomy_payload=final_data)
    report.update(reclassified_objects=len(affected),removed_branch_nodes=len(removed),
                  empty_nodes_removed=len(audit['empty_nodes_removed']))
    storage.write_json(snapshot/'report.json',report)
    return report


if __name__ == '__main__':run()
