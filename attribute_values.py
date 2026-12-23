"""Exact controlled attribute decoding, with explicit unknown/error provenance."""
from copy import deepcopy
import json

ATTRIBUTE_KEYS=('color','size','material','shape','texture')
# Parsing-only compatibility: these all belong to the existing polymer option.
# Keep aliases outside the ontology file so model-input caches are not invalidated.
ATTRIBUTE_ALIASES={
    'material.polymer':('plastic','rubber','silicone','material.plastic','material.rubber'),
    'texture.granular':('texture.rough','texture.bumpy','rough','bumpy','rough granular','raised bumps','粗糙颗粒','颗粒凸起'),
    'texture.undulating':('texture.ridged','texture.wrinkled','ridged','wrinkled','ridged or grooved','沟槽或凸棱','褶皱'),
    'texture.fibrous':('fibrous or fabric-like','纤维或布面'),
    'texture.perforated':('texture.porous','porous','mesh or perforated','porous or spongy','网格或孔洞','海绵多孔'),
}


def assert_no_parse_errors(rows):
    bad=[r.get('instance_id') for r in rows if 'error' not in r and
         (r.get('attribute_parse_complete') is False or r.get('attribute_parse_errors'))]
    if bad:raise ValueError(f'{len(bad)}个物体存在属性解析失败，不能标为完成或生成自动合并结果；请先修复属性')


def _key(value):
    return ' '.join(value.strip().casefold().split()) if isinstance(value,str) else None


def resolve_attribute(root,value,as_path=False):
    candidates=[]
    def visit(node,path):
        path=path+[node]
        if node is not root:
            tokens=[node['id'],node['id'].removeprefix(root['id']+'.'),node.get('label',''),node.get('label_zh',''),*node.get('aliases',[]),*ATTRIBUTE_ALIASES.get(node['id'],())]
            candidates.append((node,path,{_key(v) for v in tokens if _key(v)}))
        for child in node.get('children',[]):visit(child,path)
    visit(root,[])
    fallback=next(path for n,path,_ in candidates if n['id']==root['id']+'.unknown')
    result={'received':deepcopy(value),'status':'parse_error','accepted_id':None,'path':deepcopy(fallback)}
    if as_path:
        if not isinstance(value,list) or not value:
            return {**result,'error':'缺少属性选择'}
        tokens=list(value)
        if _key(tokens[0])==_key(root['id']):tokens=tokens[1:]
        current=root;path=[root]
        for token in tokens:
            matches=[(n,p) for n,p,keys in candidates if _key(token) in keys and len(p)>1 and p[-2]['id']==current['id']]
            if len(matches)!=1:return {**result,'error':'属性路径包含未知或歧义值'}
            current,path=matches[0]
        if len(path)==1:return {**result,'error':'仅返回属性根节点，没有有效选择'}
        node=current
    else:
        matches=[(n,p) for n,p,keys in candidates if _key(value) is not None and _key(value) in keys]
        if len(matches)!=1:return {**result,'error':'属性值缺失、未知或存在歧义'}
        node,path=matches[0]
    status='model_unknown' if node['id']==root['id']+'.unknown' else ('valid_id' if value==node['id'] else 'normalized')
    return {**result,'status':status,'accepted_id':node['id'],'path':deepcopy(path)}


def parse_attributes(answer,roots):
    results={}
    for key,root in roots.items():
        source=None;value=None;is_path=False
        for field in ('attribute_ids','attributes'):
            values=answer.get(field)
            if isinstance(values,dict) and key in values:
                value=values[key];source=field;break
        if source is None and key in answer:value=answer[key];source='flat'
        if source is None:
            values=answer.get('attribute_paths',{})
            value=values.get(key) if isinstance(values,dict) else None
            source='attribute_paths';is_path=True
        results[key]={**resolve_attribute(root,value,is_path),'source':source}
    return results


def saved_attribute_answer(row):
    """Read only the saved attribute response, never identity/classification text."""
    def decode(value):
        if isinstance(value,dict):return value
        if isinstance(value,str):
            from vlm_backend import extract_json_object
            try:return extract_json_object(value)
            except (ValueError,TypeError):return None
        return None
    def find(value):
        answer=decode(value)
        if answer is None:return None
        # Combined stage3 traces store the actual attribute reply here.
        inner=decode(answer.get('attributes'))
        if inner and (isinstance(inner.get('attribute_ids'),dict) or any(k in inner for k in ATTRIBUTE_KEYS)):
            return inner
        if isinstance(answer.get('attribute_ids'),dict) or isinstance(answer.get('attribute_paths'),dict) or any(k in answer for k in ATTRIBUTE_KEYS):
            return answer
        if isinstance(answer.get('attributes'),dict) and any(k in answer['attributes'] for k in ATTRIBUTE_KEYS):return answer
        return None
    answer=find(row.get('raw_output'))
    if answer is not None:return answer,'raw_output.attributes'
    for step in reversed(row.get('attribute_steps',[])):
        answer=find(step.get('raw_output'))
        if answer is not None:return answer,'attribute_steps.raw_output'
        values=step.get('decision_ids')
        if isinstance(values,dict) and values:return {'attribute_ids':values},'attribute_steps.decision_ids'
        paths=step.get('decision_paths')
        if isinstance(paths,dict) and paths:return {'attribute_paths':paths},'attribute_steps.decision_paths'
    return {},'missing'
