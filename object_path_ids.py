"""Persistent category codes and per-category cluster numbers."""

import hashlib
import re


REGISTRY_NAME = 'object_path_registry.json'
FIXED_NODE_CODES = {
    'manual.fixed.46a310c7b949cc41': 'phone',
    'manual.fixed.c195e2d4ca1ac9f1': 'computer',
    'open.manual.88cd2e440eeb4508': 'container-lid',
    'open.manual.4477bb83a32e4301': 'furniture-drawer',
}

CATEGORY_CODES = {
    '电话': 'phone',
    '计算机': 'computer',
    '花': 'flower',
    '叶': 'leaf',
    '肉食': 'meat',
    '蛋': 'egg',
    '乳制品': 'dairy-products',
    '衣服': 'clothing',
    '壶': 'kettle',
    '量筒': 'graduated-cylinder',
    '毯子': 'blanket',
    '字符': 'character',
    '书写板': 'writing-board',
    '板擦': 'board-eraser',
    '秤': 'weighing-scale',
    '夹具': 'clamp',
    '削皮器': 'peeler',
    '扫帚': 'broom',
    '浴球': 'bath-sponge',
    '吸管': 'drinking-straw',
    '炉': 'stove',
    '风机': 'blower',
    '洗涤设备': 'washing-equipment',
    '电机': 'electric-motor',
    '机械臂': 'robotic-arm',
    '电源': 'power-supply',
    '传感器': 'sensor',
    '盖子': 'lid',
    '门板': 'door-panel',
    '管件': 'pipe-fitting',
    '杆件': 'rod',
    '湿巾': 'wet-wipes',
    '颜料': 'pigment',
    '墨': 'ink',
    '试剂': 'reagent',
    '笔筒': 'pen-holder',
    '衣架': 'clothes-hanger',
    '桌布': 'tablecloth',
    '包裹': 'parcel',
    '抽屉': 'drawer',
    '搅拌棒': 'stirring-stick',
    '沙漏': 'hourglass',
    '化妆品': 'cosmetics',
    '洗漱用品': 'toiletries',
    '柠檬': 'lemon',
    '地毯': 'rug',
    '被子': 'quilt',
    '试管架': 'test-tube-rack',
    '剪刀': 'scissors',
    '切割件': 'cutting-component',
    '眼镜盒': 'eyeglass-case',
    '汉堡包': 'hamburger',
    '棱形': 'rhombus',
    '长方形': 'rectangle',
    '货架柜': 'shelving-cabinet',
    '印章': 'stamp',
    '把手': 'handle',
    '汤': 'soup',
    '茶': 'tea',
    '簸箕': 'dustpan',
    '垃圾桶': 'trash-bin',
    '驱蚊器': 'mosquito-repeller',
    '墙': 'wall',
    '液体': 'liquid',
}


def preferred_node_code(node):
    label = str(node.get('label_zh') or node.get('label', '')).strip()
    return FIXED_NODE_CODES.get(node['id']) or CATEGORY_CODES.get(label)


def needs_code_upgrade(layout, registry):
    codes = registry.get('node_codes', {})
    return any(
        codes.get(node['id'], '').startswith('node-') and preferred_node_code(node)
        for node in layout.get('nodes', [])
    )


def instance_path_id(cluster_path, instance_id):
    return f'{cluster_path}@{instance_id}' if cluster_path else None


def node_paths(layout, registry):
    """Resolve category paths using their parent links and assigned codes."""
    nodes = {node['id']: node for node in layout.get('nodes', [])}
    codes = registry.get('node_codes', {})
    paths = {}

    def resolve(node_id, ancestors):
        if node_id in paths:
            return paths[node_id]
        if node_id not in codes:
            return None
        if node_id in ancestors:
            raise ValueError(f'分类树包含环：{node_id}')
        if node_id == registry.get('root_id'):
            path = 'root'
        else:
            parent_id = nodes[node_id].get('parent_id')
            parent = resolve(parent_id, ancestors | {node_id}) if parent_id in nodes else 'root'
            if parent is None:
                return None
            path = f'{parent}/{codes[node_id]}'
        paths[node_id] = path
        return path

    for node_id in nodes:
        resolve(node_id, set())
    return paths


def assign_paths(layout, registry):
    """Allocate paths for populated clusters and keep every issued path reserved."""
    nodes = sorted(layout.get('nodes', []), key=lambda node: (not preferred_node_code(node), node['id']))
    codes = registry.setdefault('node_codes', {})
    old_prefixes = node_paths(layout, registry)
    used_codes = set(codes.values()) | {'root'}
    if 'root_id' not in registry:
        roots = [node['id'] for node in nodes if not node.get('parent_id')]
        if roots:
            registry['root_id'] = 'manual.root' if 'manual.root' in roots else roots[0]

    for node in nodes:
        node_id = node['id']
        preferred = preferred_node_code(node)
        if node_id in codes and not (preferred and codes[node_id].startswith('node-')):
            continue
        label = str(node.get('label', '')).lower()
        base = preferred or re.sub(r'[^a-z0-9]+', '-', label).strip('-')
        if not base or not base[0].isalpha():
            base = 'node-' + hashlib.sha256(node_id.encode()).hexdigest()[:8]
        if base == 'containers':
            base = 'container'
        code = base
        suffix = 2
        while code in used_codes:
            code = f'{base}-{suffix}'
            suffix += 1
        codes[node_id] = code
        used_codes.add(code)

    prefixes = node_paths(layout, registry)
    assignments = registry.setdefault('clusters', {})
    next_number = registry.setdefault('next_number', {})
    # A first-time English prefix inherits the existing cluster numbers and
    # the old allocation high-water mark, including numbers no longer in use.
    renamed_prefixes = {
        old: prefixes[node_id] for node_id, old in old_prefixes.items()
        if old in next_number and node_id in prefixes and prefixes[node_id] != old
        and prefixes[node_id] not in next_number
    }
    for old, new in renamed_prefixes.items():
        next_number[new] = next_number[old]
    for issued in assignments.values():
        for old in issued.keys() & renamed_prefixes.keys():
            issued[renamed_prefixes[old]] = issued[old]
    for cluster in sorted(layout.get('clusters', []), key=lambda cluster: cluster['id']):
        prefix = prefixes.get(cluster['node_id'])
        if not prefix or not cluster.get('member_ids'):
            continue
        issued = assignments.setdefault(cluster['id'], {})
        if prefix not in issued:
            number = next_number.get(prefix, 0)
            issued[prefix] = number
            next_number[prefix] = number + 1
    return path_view(layout, registry)['clusters']


def path_view(layout, registry):
    """Join the current tree with published numbers without allocating new ones."""
    prefixes = node_paths(layout, registry)
    assignments = registry.get('clusters', {})
    clusters = {}
    for cluster in layout.get('clusters', []):
        prefix = prefixes.get(cluster['node_id'])
        issued = assignments.get(cluster['id'], {})
        if cluster.get('member_ids') and prefix in issued:
            clusters[cluster['id']] = {
                'path_id': f'{prefix}/{issued[prefix]}',
                'path_aliases': sorted(f'{old}/{number}' for old, number in issued.items() if old != prefix),
            }
    return {'nodes': prefixes, 'clusters': clusters}
