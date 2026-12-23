#!/usr/bin/env python3
"""Build a shallow, open-ended review taxonomy without changing clusters.

The WordNet layout remains useful as evidence, but is not used as the visible
tree.  Existing cluster IDs and memberships are copied verbatim; only each
cluster's ``node_id`` is replaced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from noun_translations import prompt_zh


ROOT_ID = "object.n.01"  # retained for the existing "move to root" UI
PLACEHOLDERS = {
    "", "object", "manual_box", "manual_merge", "unknown", "unnamed",
    "trash", "thing", "item", "物体", "未命名物体", "待核对物体",
}

# Stable human-designed skeleton.  New object names are leaves below these
# nodes, so the taxonomy can grow without changing this skeleton.
SKELETON = {
    "餐饮容器与用具": ["杯瓶类", "碗盘类", "收纳容器", "餐具", "厨房用具"],
    "食品与食材": ["水果蔬菜", "主食熟食", "饮料调味品", "其他食品"],
    "清洁与个护": ["清洁工具", "清洁用品", "洗护用品"],
    "工具与设备": ["手工工具", "实验医疗器具", "机械设备", "其他工具"],
    "电子产品与电器": ["电脑与配件", "通信设备", "家用电器", "电子零部件"],
    "家居与家具": ["家具", "家居布艺", "卫浴与固定设施", "其他家居用品"],
    "衣物与穿戴": ["衣物", "鞋袜", "穿戴配件"],
    "玩具运动与装饰": ["玩具", "运动用品", "装饰品与模型"],
    "植物动物与自然物": ["植物", "动物", "自然物"],
    "零件材料与包装": ["零部件", "原材料", "包装与覆盖物"],
    "交通工具": ["交通工具"],
    "人体相关": ["人体与身体部位"],
    "书籍文档与平面物": ["书籍与文件", "图片与标牌", "纸张与文具"],
    "待分类物体": ["名称待核对", "其他待分类物体"],
}

# Ordered, conservative rules.  Terms only decide the broad shelf; the object
# name remains a separate leaf and therefore never forces two clusters to merge.
RULES = [
    ("电子产品与电器", "电脑与配件", "computer laptop keyboard mouse monitor calculator 电脑 键盘 鼠标 显示器 计算器"),
    ("电子产品与电器", "通信设备", "phone telephone mobile tablet 手机 电话 平板"),
    ("电子产品与电器", "家用电器", "appliance fan kettle refrigerator microwave cooker vacuum 电器 风扇 水壶 冰箱 微波炉 电饭煲 吸尘器"),
    ("电子产品与电器", "电子零部件", "electronic battery cable charger circuit sensor motor 电池 电线 充电器 电路 传感器 马达"),
    ("食品与食材", "水果蔬菜", "fruit vegetable apple banana orange tomato potato lemon 水果 蔬菜 苹果 香蕉 橙 西红柿 土豆 柠檬"),
    ("食品与食材", "饮料调味品", "drink beverage milk juice water sauce seasoning 饮料 牛奶 果汁 酱 调味"),
    ("食品与食材", "主食熟食", "bread cake rice noodle baozi egg meat food 面包 蛋糕 米饭 面条 包子 鸡蛋 肉类"),
    ("清洁与个护", "清洁工具", "brush broom mop cleaner sponge towel rag 刷 扫把 拖把 清洁器 海绵 毛巾 抹布"),
    ("清洁与个护", "清洁用品", "detergent soap cleaner garbage trash tissue 洗涤剂 肥皂 清洁剂 垃圾 纸巾"),
    ("清洁与个护", "洗护用品", "toiletry shampoo toothbrush toothpaste comb 洗护 洗发 牙刷 牙膏 梳"),
    ("衣物与穿戴", "鞋袜", "shoe footwear slipper sock boot 鞋 拖鞋 袜 靴"),
    ("衣物与穿戴", "穿戴配件", "hat cap glove belt bag backpack glasses 帽子 手套 腰带 背包 眼镜"),
    ("衣物与穿戴", "衣物", "clothes clothing shirt coat pants dress garment 衣服 衣物 衬衫 外套 裤 裙"),
    ("玩具运动与装饰", "玩具", "toy block doll plaything lego 玩具 积木 娃娃"),
    ("玩具运动与装饰", "运动用品", "ball racket sport dumbbell 球 球拍 运动 哑铃"),
    ("玩具运动与装饰", "装饰品与模型", "decoration ornament model flower vase 装饰 摆件 模型 花瓶"),
    ("餐饮容器与用具", "杯瓶类", "cup mug glass bottle flask tumbler beaker 杯 瓶 烧杯"),
    ("餐饮容器与用具", "碗盘类", "bowl plate dish saucer tray 碗 盘 碟 托盘"),
    ("餐饮容器与用具", "餐具", "spoon fork chopstick knife cutlery 勺 叉 筷 餐刀 餐具"),
    ("餐饮容器与用具", "厨房用具", "pan pot spatula kitchen cookware 锅 铲 厨房 炊具"),
    ("餐饮容器与用具", "收纳容器", "container box basket bin drawer jar can bucket 容器 盒 箱 篮 收纳 抽屉 罐 桶"),
    ("工具与设备", "实验医疗器具", "test tube syringe laboratory medical tube 试管 注射器 实验 医疗"),
    ("工具与设备", "手工工具", "tool hammer screwdriver plier scissors marker eraser pen 工具 锤 螺丝刀 钳 剪刀 记号笔 橡皮 笔"),
    ("工具与设备", "机械设备", "machine equipment robot mechanical 机器 设备 机器人 机械"),
    ("家居与家具", "家具", "table chair cabinet shelf rack bed sofa desk 家具 桌 椅 柜 架 床 沙发"),
    ("家居与家具", "家居布艺", "cloth fabric tablecloth curtain carpet blanket 布 织物 桌布 窗帘 地毯 毯"),
    ("家居与家具", "卫浴与固定设施", "door window faucet sink toilet wall 门 窗 水龙头 水槽 马桶 墙"),
    ("植物动物与自然物", "植物", "plant leaf branch flower tree 植物 叶 枝 花 树"),
    ("植物动物与自然物", "动物", "animal cat dog bird fish 动物 猫 狗 鸟 鱼"),
    ("植物动物与自然物", "自然物", "stone rock shell ice natural 石 岩 贝壳 冰 自然"),
    ("交通工具", "交通工具", "vehicle car bicycle trolley cart 交通 车辆 汽车 自行车 推车"),
    ("人体相关", "人体与身体部位", "human person hand arm body 人 人体 手 胳膊 身体"),
    ("零件材料与包装", "包装与覆盖物", "package packaging wrapper lid cover cardboard plastic bag 包装 包装盒 包装袋 盖 覆盖"),
    ("零件材料与包装", "零部件", "part component screw bolt handle hinge buckle blade 零件 部件 螺丝 螺栓 把手 铰链 搭扣 刀片"),
    ("零件材料与包装", "原材料", "material plastic metal wood paper cardboard rubber foam 材料 塑料 金属 木 纸 纸板 橡胶 泡沫"),
]

ALIASES = {
    "coffee cup": "cup", "drinking cup": "cup", "glass cup": "cup",
    "mug": "cup", "cups": "cup", "水杯": "杯子", "马克杯": "杯子",
    "water bottle": "bottle", "drinking bottle": "bottle", "bottles": "bottle",
    "bowls": "bowl", "plates": "plate", "boxes": "box",
    "杯子": "cup", "瓶子": "bottle", "碗": "bowl", "盘子": "plate",
    "盒子": "box", "篮子": "basket", "托盘": "tray",
}

CANONICAL_ZH = {
    "cup": "杯子", "bottle": "瓶子", "bowl": "碗", "plate": "盘子",
    "box": "盒子", "basket": "篮子", "tray": "托盘", "lid": "盖子",
    "towel": "毛巾", "sponge": "海绵", "apple": "苹果",
    "banana": "香蕉", "cake": "蛋糕", "bread": "面包",
    "block": "积木块", "toy": "玩具", "rack": "架子",
}

CANONICAL_SHELVES = {
    "cup": ("餐饮容器与用具", "杯瓶类"),
    "bottle": ("餐饮容器与用具", "杯瓶类"),
    "bowl": ("餐饮容器与用具", "碗盘类"),
    "plate": ("餐饮容器与用具", "碗盘类"),
    "tray": ("餐饮容器与用具", "碗盘类"),
    "box": ("餐饮容器与用具", "收纳容器"),
    "basket": ("餐饮容器与用具", "收纳容器"),
    "bag": ("餐饮容器与用具", "收纳容器"),
    "plastic bag": ("餐饮容器与用具", "收纳容器"),
    "tablecloth": ("家居与家具", "家居布艺"),
    "cloth": ("家居与家具", "家居布艺"),
    "fabric": ("家居与家具", "家居布艺"),
    "router": ("电子产品与电器", "通信设备"),
    "usb flash drive": ("电子产品与电器", "电脑与配件"),
    "hard drive": ("电子产品与电器", "电脑与配件"),
    "faucet": ("家居与家具", "卫浴与固定设施"),
    "poster": ("书籍文档与平面物", "图片与标牌"),
    "photo": ("书籍文档与平面物", "图片与标牌"),
    "photograph": ("书籍文档与平面物", "图片与标牌"),
    "picture": ("书籍文档与平面物", "图片与标牌"),
    "sign": ("书籍文档与平面物", "图片与标牌"),
    "label": ("书籍文档与平面物", "图片与标牌"),
    "book": ("书籍文档与平面物", "书籍与文件"),
    "notebook": ("书籍文档与平面物", "书籍与文件"),
    "document": ("书籍文档与平面物", "书籍与文件"),
    "card": ("书籍文档与平面物", "书籍与文件"),
    "paper": ("书籍文档与平面物", "纸张与文具"),
    "material": ("零件材料与包装", "原材料"),
    "ice cream": ("食品与食材", "其他食品"),
    "cheese": ("食品与食材", "其他食品"),
    "shrimp": ("食品与食材", "其他食品"),
    "dumpling": ("食品与食材", "主食熟食"),
    "coffee": ("食品与食材", "饮料调味品"),
}

# A small, explicit set of useful reviewer-facing hypernyms.  Unlike WordNet,
# these are introduced only where the parent/child relation is unambiguous.
NAME_CONCEPTS = {
    "fruit": ("水果", "食品与食材", "水果蔬菜"),
    "vegetable": ("蔬菜", "食品与食材", "水果蔬菜"),
}

NAME_PARENTS = {
    "apple": "fruit", "banana": "fruit", "orange": "fruit",
    "lemon": "fruit", "mango": "fruit", "pear": "fruit",
    "peach": "fruit", "pineapple": "fruit", "pomegranate": "fruit",
    "grape": "fruit",
    "strawberry": "fruit", "cherry": "fruit", "lime": "fruit",
    "avocado": "fruit",
    "tomato": "vegetable", "potato": "vegetable", "onion": "vegetable",
    "pumpkin": "vegetable", "pepper": "vegetable", "bell pepper": "vegetable",
}


def _latest_attributes(path: Path) -> dict[str, dict]:
    latest = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                latest[item["instance_id"]] = item
    return latest


def _clean(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).lower()


def object_name(item: dict) -> tuple[str, str]:
    """Return (stable canonical key, Chinese display label)."""
    category = _clean(item.get("attributes", {}).get("category"))
    hint = _clean(item.get("object_name_hint"))
    display = str(item.get("display_name_zh") or "").strip()
    candidates = [category, hint]
    candidates.extend(
        _clean(match.get("prompt")) for match in item.get("matched_prompts", [])
        if isinstance(match, dict)
    )
    usable = next((value for value in candidates if value not in PLACEHOLDERS), "")
    if not usable:
        if display and _clean(display) not in PLACEHOLDERS:
            return f"zh:{display}", display
        return "__pending__", "待核对物体"
    canonical = ALIASES.get(usable, usable)
    # GLM's Chinese name is usually more specific and is therefore preferred
    # as the reviewer-facing label without changing the canonical English key.
    translated = prompt_zh(canonical)
    label = CANONICAL_ZH.get(canonical)
    if not label and translated != "待核对物体":
        label = translated
    if not label:
        label = display if display and _clean(display) not in PLACEHOLDERS else canonical
    return canonical, label


def shelf(item: dict, canonical: str, label: str) -> tuple[str, str]:
    # WordNet paths are deliberately excluded: a wrong sense can turn a poster
    # into a person (bill_poster.n.01) or a physical object into an abstraction.
    evidence = " ".join([canonical, label]).lower()
    if canonical == "__pending__":
        return "待分类物体", "名称待核对"
    if canonical in CANONICAL_SHELVES:
        return CANONICAL_SHELVES[canonical]
    for broad, subgroup, words in RULES:
        if any(_term_matches(evidence, word) for word in words.split()):
            return broad, subgroup
    return "待分类物体", "其他待分类物体"


def _term_matches(evidence: str, term: str) -> bool:
    """Match English tokens exactly and reject ambiguous one-Han-character rules."""
    if not term:
        return False
    if re.fullmatch(r"[a-z0-9_-]+", term):
        return re.search(rf"(?<![a-z0-9_-]){re.escape(term)}(?![a-z0-9_-])", evidence) is not None
    if any("\u4e00" <= char <= "\u9fff" for char in term):
        return len(term) >= 2 and term in evidence
    return term in evidence


def _node_id(prefix: str, label: str) -> str:
    digest = hashlib.sha1(label.encode("utf-8")).hexdigest()[:12]
    return f"open.{prefix}.{digest}"


def build_open_layout(layout: dict, attributes: dict[str, dict]) -> dict:
    nodes = [{
        "id": ROOT_ID, "label": "tangible visible entity",
        "label_zh": "全部有形可见物体", "definition": "open taxonomy root",
        "definition_zh": "所有能够直接看见并作为独立目标标注的物体", "parent_id": None,
    }]
    node_ids: dict[tuple[str, ...], str] = {}
    for broad, subgroups in SKELETON.items():
        broad_id = _node_id("group", broad)
        node_ids[(broad,)] = broad_id
        nodes.append({"id": broad_id, "label": broad, "label_zh": broad,
                      "definition": "open taxonomy group", "definition_zh": f"{broad}类物体", "parent_id": ROOT_ID})
        for subgroup in subgroups:
            subgroup_id = _node_id("subgroup", broad + "/" + subgroup)
            node_ids[(broad, subgroup)] = subgroup_id
            nodes.append({"id": subgroup_id, "label": subgroup, "label_zh": subgroup,
                          "definition": "open taxonomy subgroup", "definition_zh": f"{subgroup}类物体", "parent_id": broad_id})

    concept_nodes = {}
    for canonical, (label, broad, subgroup) in NAME_CONCEPTS.items():
        concept_id = _node_id("concept", canonical)
        concept_nodes[canonical] = concept_id
        nodes.append({
            "id": concept_id, "label": canonical, "label_zh": label,
            "definition": "open taxonomy parent concept",
            "definition_zh": f"{label}及其具体种类",
            "parent_id": node_ids[(broad, subgroup)],
        })

    clusters = []
    # One visible Chinese name corresponds to one leaf throughout the tree.
    # This removes the duplicate-looking WordNet senses that motivated the
    # open taxonomy, while clusters under that leaf remain independent.
    leaves: dict[str, str] = {}
    for original in layout.get("clusters", []):
        members = [attributes[mid] for mid in original.get("member_ids", []) if mid in attributes]
        choices = [object_name(item) for item in members]
        canonical = Counter(key for key, _ in choices).most_common(1)[0][0] if choices else "__pending__"
        labels = [label for key, label in choices if key == canonical]
        label = Counter(labels).most_common(1)[0][0] if labels else "待核对物体"
        representatives = [item for item, choice in zip(members, choices) if choice[0] == canonical]
        broad, subgroup = shelf(representatives[0] if representatives else {}, canonical, label)
        if canonical in concept_nodes:
            copied = dict(original)
            copied["node_id"] = concept_nodes[canonical]
            clusters.append(copied)
            continue
        leaf_key = _clean(label)
        if leaf_key not in leaves:
            leaf_id = _node_id("name", leaf_key)
            leaves[leaf_key] = leaf_id
            parent_id = concept_nodes.get(
                NAME_PARENTS.get(canonical, ""), node_ids[(broad, subgroup)]
            )
            nodes.append({
                "id": leaf_id, "label": canonical, "label_zh": label,
                "definition": "canonical object name",
                "definition_zh": "按物体名称建立的开放分类节点",
                "parent_id": parent_id,
            })
        copied = dict(original)
        copied["node_id"] = leaves[leaf_key]
        clusters.append(copied)

    result = dict(layout)
    result.update({
        "version": 3,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "taxonomy": "open-name-v1",
        "nodes": nodes,
        "clusters": clusters,
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--attributes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    old = json.loads(args.layout.read_text(encoding="utf-8"))
    new = build_open_layout(old, _latest_attributes(args.attributes))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "clusters": len(new["clusters"]), "nodes": len(new["nodes"]),
        "members": sum(len(c["member_ids"]) for c in new["clusters"]),
        "output": str(args.output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
