"""Read-only taxonomy with a complete-tree GLM choice per object."""
import json
from copy import deepcopy
from pathlib import Path

ROOT_ID = 'manual.root'
TAXONOMY_PATH = Path(__file__).resolve().parent/'ontology/fixed_object_taxonomy.json'
CLASSIFICATION_VERSION = 'fixed-object-tree-full-v3'
MASK_TARGET_INSTRUCTION = ('第一张图中掩码保留的物体是唯一标注目标。'
    '第二张图提供该目标所在的完整背景。名称和描述必须针对掩码中的目标，'
    '不能将附近物体、目标所在容器或承载物当作目标。')


class FixedTaxonomy:
    def __init__(self, path=TAXONOMY_PATH):
        data=json.loads(path.read_text())
        self.nodes={n['id']:deepcopy(n) for n in data['nodes']}
        if len(self.nodes)!=len(data['nodes']) or ROOT_ID not in self.nodes:
            raise ValueError('固定树ID重复或缺少根')
        siblings=set()
        for i,n in self.nodes.items():
            key=(n['parent_id'],n['label_zh'])
            if key in siblings:raise ValueError('固定树存在同层重名')
            siblings.add(key)
            self.path_to(i)
        if self.nodes[ROOT_ID]['parent_id'] is not None:
            raise ValueError('固定树根节点不合法')

    def all_nodes(self):return deepcopy(list(self.nodes.values()))
    def node(self,i):return deepcopy(self.nodes[i])
    def children(self,i):
        return sorted((deepcopy(n) for n in self.nodes.values() if n['parent_id']==i),key=lambda n:n['priority'])
    def path_to(self,i):
        path=[];seen=set()
        while i is not None:
            if i in seen or i not in self.nodes:raise ValueError('固定树有循环或未知节点')
            seen.add(i);n=self.nodes[i];path.append(deepcopy(n));i=n['parent_id']
        if path[-1]['id']!=ROOT_ID:raise ValueError('固定树节点未连接根')
        return path[::-1]
    def add_dynamic(self,*a,**kw):raise ValueError('固定树不允许新增节点')


def classify_path(images,name_zh,description_zh,generate,taxonomy):
    nodes=taxonomy.all_nodes()
    aliases={n['id']:i for i,n in enumerate(nodes)}
    tree=[[aliases[n['id']],aliases[n['parent_id']] if n['parent_id'] is not None else None,n['label_zh']] for n in nodes]
    scopes={str(aliases[n['id']]):n.get('definition_zh','') for n in nodes
            if n.get('definition_zh') and not n['definition_zh'].startswith('收录'+n['label_zh']+'及其可识别细分类型')}
    prompt=f"""{MASK_TARGET_INSTRUCTION}
分类同样只针对该掩码目标；目标本身为容器时仍按容器分类。
根据两张图、中文名称和描述，直接在下面的整棵固定分类树中选择最终归属。
选择证据充分支持的最深节点，不需要逐层返回。名称仅作参考，以图像中的目标本身为准。
可以选择任何已有节点，包括根和中间节点；无法区分多个子类时选有把握的上位节点，完全无法判断时选根。
严格遵守收录/排除边界。具体名称可以归入上位概念，不要求字面相同。
不允许新增、改名、合并节点，不允许NEW，不返回树外编号或自行拼接路径。
完整树：{json.dumps(tree,ensure_ascii=False,separators=(',',':'))}
每行依次为[节点编号,父节点编号,中文名称]，null表示没有父节点；全部编号仅在本次请求中用于选择。
分类边界：{json.dumps(scopes,ensure_ascii=False,separators=(',',':'))}
目标：{json.dumps({'名称':name_zh,'描述':description_zh},ensure_ascii=False)}
只返回JSON：{{"node_number":整数节点编号}}。"""
    for attempt in range(3):
        try:
            answer,raw=generate(images,prompt)
        except (ValueError,TypeError) as exc:
            if attempt==2:raise ValueError('GLM多次未返回合法分类JSON') from exc
            prompt+='\n上次响应不是合法JSON对象。请严格只返回{"node_number":整数编号}。'
            continue
        number=answer.get('node_number')
        if type(number) is int and 0<=number<len(nodes):
            node_id=nodes[number]['id']
            return taxonomy.path_to(node_id),[{'method':'fixed_tree_full_choice','node_id':node_id,
                    'node_number':number,'raw_output':raw}],attempt+1,None
        if attempt==2:raise ValueError('GLM多次返回非法固定树编号')
        prompt+='\n上次编号无效。只能返回完整树中已有的整数node_number，不返回NEW、名称或路径。'
