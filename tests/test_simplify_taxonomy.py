from copy import deepcopy
from manual_taxonomy import _base_nodes, ROOT_ID
from simplify_current_taxonomy import transform
from whole_tree_category_dedup import tree_from_rows


def test_approved_moves_and_clothing_merge_preserve_instances_and_attributes():
    nodes = _base_nodes()
    by_zh = {n['label_zh']:n for n in nodes}
    old_measure = {'id':'old.measure', 'label_zh':'测量器具', 'parent_id':ROOT_ID}
    old_light = {'id':'old.light', 'label_zh':'灯具', 'parent_id':ROOT_ID}
    nodes += [old_measure,old_light]
    rows, clusters = [], []
    for i,(name,parent) in enumerate([
        ('量杯',old_measure),('电子秤',old_measure),('卷尺',old_measure),
        ('直尺',old_measure),('移液管',old_measure),('灯',old_light),
        ('锅',by_zh['工具']),('蒸笼',by_zh['工具']),('簸箕',by_zh['工具']),
        ('衬衫',by_zh['服装']),('夹克',by_zh['服装']),('毛衣',by_zh['服装']),
    ]):
        leaf={'id':str(i),'label':str(i),'label_zh':name,'parent_id':parent['id'],'definition':'type','definition_zh':'类型'}
        nodes.append(leaf)
        rows.append({'instance_id':str(i),'attributes':{'color':'red','material':'plastic','size':'small','shape':'compact','texture':'smooth'},'category_path':[by_zh['固有物体'],parent,leaf]})
        clusters.append({'node_id':str(i),'member_ids':[str(i)]})
    before=deepcopy(rows)
    out=transform(rows,{'nodes':nodes,'clusters':clusters})
    assert rows==before
    assert [r['instance_id'] for r in out]==[r['instance_id'] for r in before]
    assert [r['category_path'][-2]['label_zh'] for r in out]==['容器','机电设备','工具','文具','工具','机电设备','容器','容器','容器','服装','服装','服装']
    assert out[0]['category_path'][-1]['label_zh']=='杯子'
    assert len({r['category_path'][-1]['id'] for r in out[-3:]})==1
    assert all(r['category_path'][-1]['label_zh']=='衣物' for r in out[-3:])
    assert all(all(a['attributes'][k]==b['attributes'][k] for k in a['attributes']) for a,b in zip(before,out))
    tree_from_rows(out)
