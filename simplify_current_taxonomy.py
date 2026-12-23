#!/usr/bin/env python3
"""Apply approved category moves to current rows, then run coarse GLM dedup."""
import json
import shutil
from copy import deepcopy
from datetime import datetime, timezone

import whole_tree_category_dedup as review
from manual_taxonomy import ROOT_ID, TAXONOMY_VERSION, _base_nodes


# These are the user's explicit corrections, not a general semantic dictionary.
APPROVED_MOVES = {
    '电子秤': ('机电设备', '电子秤'), '卷尺': ('工具', '卷尺'),
    '直尺': ('文具', '直尺'), '量杯': ('容器', '杯子'),
    '移液管': ('工具', '移液管'), '簸箕': ('容器', '簸箕'),
    '锅': ('容器', '锅'), '蒸笼': ('容器', '蒸笼'),
    '衬衫': ('服装', '衣物'), '夹克': ('服装', '衣物'),
    '毛衣': ('服装', '衣物'), '衣服': ('服装', '衣物'),
}


def transform(rows, layout):
    rows = deepcopy(rows)
    fixed = {n['id']: n for n in _base_nodes()}
    broads = {n['label_zh']: n for n in fixed.values() if n.get('parent_id') == ROOT_ID}
    nodes = {n['id']: deepcopy(n) for n in layout['nodes']}
    placements = {i: c['node_id'] for c in layout['clusters'] for i in c['member_ids']}
    choices = {}
    for node in list(nodes.values()):
        parent = nodes.get(node.get('parent_id'), {})
        if parent.get('parent_id') != ROOT_ID:
            continue
        zh = node.get('label_zh', '')
        target = APPROVED_MOVES.get(zh)
        if parent.get('label_zh') == '灯具': target = ('机电设备', zh)
        if node.get('is_fallback') and parent['id'] not in fixed: target = ('待核对', '待核对')
        if not target and parent['id'] not in fixed:
            raise ValueError('已删除大类存在未处理类型：' + zh)
        if not target:
            target = (parent['label_zh'], zh)
        broad_zh, leaf_zh = target
        key = (broad_zh, leaf_zh)
        if key not in choices:
            # Prefer an already correctly placed target, preserving its node ID.
            existing = next((n for n in nodes.values() if n.get('parent_id') == broads[broad_zh]['id']
                             and n.get('label_zh') == leaf_zh), None)
            selected = deepcopy(existing or node)
            selected.pop('_new_leaf', None)
            selected.update(parent_id=broads[broad_zh]['id'], label_zh=leaf_zh)
            if leaf_zh == '衣物':
                selected.update(label='clothing', definition='a garment worn on the body', definition_zh='穿在身体上的衣物，不按款式细分')
            elif zh == '量杯' and leaf_zh == '杯子' and not existing:
                selected.update(label='cup', definition='a cup', definition_zh='杯子')
            if selected.get('is_fallback'):
                selected['id'] = 'manual.pending.' + broads[broad_zh]['id']
            choices[key] = selected
        node['_new_leaf'] = choices[key]
    for row in rows:
        old = nodes.get(placements.get(row['instance_id'])) or nodes.get(row['category_path'][-1]['id'])
        if old is None or '_new_leaf' not in old:
            raise ValueError('物体未能映射到具体类型：' + row['instance_id'])
        leaf = deepcopy(old['_new_leaf'])
        row['category_path'] = [fixed[ROOT_ID], fixed[leaf['parent_id']], leaf]
        row['category_node_id'] = row['category_synset'] = leaf['id']
        row['attributes']['category'] = leaf['label']
        row.setdefault('attributes_zh', {})['category'] = leaf['label_zh']
        row['wordnet_selection_version'] = 'manual-chinese-coarse-v11'
        row.pop('category_review', None)
    return rows


def main():
    w = review.WORK_DIR
    path = w / 'attributes.jsonl'
    paths = review.tracked_paths(path, w, True)
    snapshot = w / 'category_simplification_history' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    (snapshot / 'before').mkdir(parents=True)
    before = {k: review.fingerprint(p) for k, p in paths.items()}
    review.write_json(snapshot / 'manifest.json', {'before': before, 'paths': {k: str(v) for k,v in paths.items()}})
    for role, p in paths.items():
        if p.is_dir(): shutil.copytree(p, snapshot / 'before' / role)
        elif p.is_file(): shutil.copy2(p, snapshot / 'before' / role)
    raw = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    original = review.selected_rows(raw)
    rows = transform(original, json.loads(paths['tree'].read_text()))
    assert [r['instance_id'] for r in rows] == [r['instance_id'] for r in original]
    assert all(all(a['attributes'].get(k) == b['attributes'].get(k) for k in ('color','size','material','shape','texture')) for a,b in zip(original,rows))
    if any(review.fingerprint(p) != before[k] for k,p in paths.items()):
        raise RuntimeError('处理期间原数据被修改，未覆盖')
    lookup = {r['instance_id']:r for r in rows}
    try:
        tmp = path.with_suffix('.simplify.tmp')
        tmp.write_text(''.join(json.dumps(lookup.get(r.get('instance_id'),r), ensure_ascii=False)+'\n' for r in raw))
        tmp.replace(path)
        review.write_json(paths['dynamic'], {'version': TAXONOMY_VERSION, 'nodes': list({r['category_path'][-1]['id']:r['category_path'][-1] for r in rows}.values())})
        if paths['overrides'].is_file():
            overrides = json.loads(paths['overrides'].read_text())
            for i, v in overrides.items():
                if i in lookup:
                    for attrs in (v.get('attributes',v), v.get('attributes_zh',{})):
                        if isinstance(attrs,dict):attrs.pop('category',None)
            review.write_json(paths['overrides'],overrides)
    except BaseException:
        review.restore_snapshot(snapshot, paths)
        raise
    review.progress(5, f'类别归属已调整：{len(rows)}个物体，开始粗粒度类内去重')
    result = review.run(path)
    review.write_json(snapshot / 'result.json', result)


if __name__ == '__main__':
    main()
