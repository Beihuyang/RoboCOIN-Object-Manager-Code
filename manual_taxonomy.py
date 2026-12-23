#!/usr/bin/env python3
"""Persistent three-level intrinsic-object taxonomy used by GLM.

The only valid shape is root -> fixed intrinsic class -> concrete object type.
The fixed classes describe what an object is, never where or why it is used.
GLM may add concrete object types, but it can never add another broad class or
a deeper intermediate category.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path



BASE_DIR = Path(__file__).resolve().parent
WORK_DIR = BASE_DIR / "objects" / "new_library_work"
DYNAMIC_PATH = WORK_DIR / "manual_taxonomy_dynamic.json"
ROOT_ID = "manual.root"
TAXONOMY_VERSION = 12

# Object naming is an independent image-grounded request, with no peer names.
BASIC_NOUN_POLICY = """Use a common singular English noun naming the object's basic identity.
Exclude modifiers of appearance, material, size, state, purpose, function,
location, user, brand and configuration. Choose the everyday base type rather
than a specialized variant or an abstract superclass. Retain a compound noun
only when needed to distinguish a different kind of entity. Use one clear
meaning, without alternatives, explanations or dictionary sense numbers.
Identify the evidenced target; do not infer an unseen whole from a visible part.
If identity is uncertain, use unidentified object and state the uncertainty
in the description."""

# First-level nodes are broad intrinsic physical kinds. They intentionally do
# not encode rooms, scenes, tasks, users or purposes. Specific basic object
# names are created as their direct children.
CATEGORY_SCOPE_TABLE = """People|人物|真实的人|身体局部、人物图像、人形玩具
Body parts|身体部位|人和动物的身体部分|完整个体、食品、仿制品
Animals|动物|真实的完整动物|动物身体部分、食品、动物玩具
Plants|植物|植物及植物部位|真菌、食品、仿真植物
Fungi|真菌|真菌及其组成部分|已确定为食品的对象、仿制品
Food|食品|食物、食材和饮料|容器、包装、药品、不可食残留
Substances|原材料|尚未制成具体用品的材料|纸、纸板、食品、药品和可识别的成品
Containers|容器|盛放、收纳、承接或包装物品的器物，包含量杯、簸箕、锅、蒸笼|家具、卫浴洁具、单独的盖子
Apparel|服装|穿戴在身体上的衣着|鞋、首饰、眼镜、非穿着织物
Footwear|鞋类|鞋及鞋类专用内衬|袜子、通用扣件和连接件
Jewelry|首饰|佩戴在身上的装饰品|服装、眼镜、电子设备
Eyewear|眼镜|戴在眼前或眼上的视觉镜片制品|生物眼睛、相机、显示设备
Household textiles|家用织物|非穿着的生活纺织成品|服装、包袋、玩具、纸巾、垫子、原料布
Mats|垫子|铺在物体下面或内部的成品垫|床上织物、鞋类内衬、机械垫圈
Tissues|纸巾与纸板|纸巾、空白纸张及纸板|已印制图文用品、完整包装容器
Documents|图文用品|以文字、图像或标识为主要内容的实体用品|空白文具、显示设备、仅印有文字的其他物品
Stationery|文具|书写、绘画和整理文书的用品，包含直尺|容器、已印制的图文用品
Tools|工具|直接用于操作、加工、清理或身体护理的器具，包含卷尺、移液管、牙刷和注射器|文具、容器、武器、机电设备
Devices|机电设备|机器、电子设备及其功能部件，包含电子秤、独立光源及照明器具|工具、文具、容器、交通工具、纯结构配件
Hardware|结构配件|连接、固定、支撑、封闭或传力的部件|电气功能部件、完整器具、已单列的专用配件
Building components|建筑构件|建筑本体中的成形材料和构件|普通原料、家具、洁具、通用配件
Furniture|家具|完整的家具|家用织物、洁具、建筑构件、拆下的结构配件
Sanitary fixtures|卫浴洁具|固定的卫生洁具和专用出水部件|普通容器、清洁工具、通用管材
Toys|玩具|玩具、游戏件和玩具模型|真实物体、球类用品、真实乐器
Ball sports equipment|球类用品|球及直接配套的球类器具|其他玩具、穿戴用品、仅呈球形的物体
Musical instruments|乐器|乐器和专用演奏配件|玩具仿制品、音频设备
Vehicles|交通工具|真实的完整交通载具|玩具模型、拆下的部件
Medicines|药品|已确定为药物的成品|食品、清洁剂、敷料、包装
Cleaning agents|清洁剂|配制好的清洁用物质|清洁工具、擦拭材料、药品、包装
Weapons|武器|武器及其专用配件|通用工具、通用配件、玩具仿制品
Tobacco products|烟草制品|制成的烟草消费品|烟草原料、包装、点火工具
"""

SKELETON = [
    {"label": en, "label_zh": zh, "definition": en,
     "definition_zh": f"收：{include}。不收：{exclude}。"}
    for en, zh, include, exclude in
    (line.split("|") for line in CATEGORY_SCOPE_TABLE.splitlines())
]


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", ".", value.lower()).strip(".")
    return cleaned[:48] or "node"


def _base_nodes() -> list[dict]:
    nodes = [{
        "id": ROOT_ID,
        "label": "Tangible visible entities",
        "label_zh": "固有物体",
        "definition": "all visible physical targets managed by the object library",
        "definition_zh": "物体库管理的全部有形且可见实体",
        "parent_id": None,
        "origin": "human_designed",
    }]
    for priority, broad in enumerate(SKELETON, start=1):
        label = broad["label"]
        broad_id = f"manual.intrinsic.{_slug(label)}"
        nodes.append({
            "id": broad_id,
            "label": label,
            "label_zh": broad["label_zh"],
            "definition": broad["definition"],
            "definition_zh": broad["definition_zh"],
            "parent_id": ROOT_ID, "origin": "human_designed",
            "priority": priority,
        })
    return nodes


class ManualTaxonomy:
    def __init__(self, dynamic_path: Path = DYNAMIC_PATH):
        self.dynamic_path = dynamic_path
        self.lock = threading.RLock()
        self.nodes = {node["id"]: node for node in _base_nodes()}
        if dynamic_path.is_file():
            try:
                raw = json.loads(dynamic_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                raw = {}
            # Previously rule-normalized leaves must not influence a new
            # prompt-only run. Historical files remain untouched until saved.
            pending = (
                list(raw.get("nodes", []))
                if isinstance(raw, dict) and raw.get("version") == TAXONOMY_VERSION
                else []
            )
            broad_ids = {node["id"] for node in self.nodes.values()
                         if node.get("parent_id") == ROOT_ID}
            for node in pending:
                if (
                    isinstance(node, dict)
                    and node.get("id")
                    and node.get("parent_id") in broad_ids
                    and node.get("label")
                    and node.get("definition")
                ):
                    # Old deeper nodes are intentionally ignored.  This keeps
                    # the active taxonomy at exactly three levels without
                    # deleting historical annotation files.
                    loaded = dict(node)
                    # Explicit reviewed IDs must survive even when unresolved
                    # homonyms remain. A label is not a replacement for an ID.
                    if str(loaded["id"]) not in self.nodes:
                        self.nodes[str(node["id"])] = loaded

    @staticmethod
    def _equivalence_key(label: str) -> str:
        """Formatting equality only; GLM performs all semantic normalization."""
        return " ".join(str(label).strip().casefold().split())

    def all_nodes(self) -> list[dict]:
        with self.lock:
            return [dict(node) for node in self.nodes.values()]

    def path_to(self, node_id: str) -> list[dict]:
        with self.lock:
            path = []
            current = self.nodes[node_id]
            while current:
                path.append(dict(current))
                parent_id = current.get("parent_id")
                current = self.nodes.get(parent_id) if parent_id else None
            return list(reversed(path))

    def find_equivalent(self, label: str, parent_id: str | None = None) -> dict | None:
        key = self._equivalence_key(label)
        if not key:
            return None
        with self.lock:
            candidates = [
                node for node in self.nodes.values()
                if node.get("origin") == "glm_created"
                if parent_id is None or node.get("parent_id") == parent_id
                if self._equivalence_key(str(node.get("label", ""))) == key
            ]
            if len(candidates) != 1:
                return None
            return dict(sorted(candidates, key=lambda node: node["id"])[0])

    def node(self, node_id: str) -> dict:
        with self.lock:
            return dict(self.nodes[node_id])

    def children(self, parent_id: str) -> list[dict]:
        with self.lock:
            return sorted(
                (dict(node) for node in self.nodes.values() if node.get("parent_id") == parent_id),
                key=lambda node: (
                    int(node.get("priority", 10_000)),
                    node["label"].lower(),
                    node["id"],
                ),
            )

    def add_dynamic(self, parent_id: str, label: str, definition: str,
                    label_zh: str = "", definition_zh: str = "") -> dict:
        label = " ".join(str(label).strip().split())
        if label_zh.strip() == '待核对' or label.casefold() in ('unresolved', 'unresolved type'):
            raise ValueError('不再建立待核对节点，请直接保留在父节点')
        if not label:
            raise ValueError("GLM object name must not be empty")
        definition = " ".join(definition.strip().split())
        normalized = label.lower()
        with self.lock:
            parent = self.nodes.get(parent_id)
            if not parent or parent.get("parent_id") != ROOT_ID:
                raise ValueError(
                    "Concrete object types may only be added directly under a fixed intrinsic class"
                )
            # Concrete object types are globally unique. Reuse an equivalent
            # leaf and its existing parent even if a later GLM call chooses a
            # different broad class.
            equivalent = None
            if equivalent is not None:
                return equivalent
            for child in self.children(parent_id):
                if child["label"].strip().lower() == normalized:
                    return child
            digest = hashlib.sha1(f"{parent_id}|{normalized}".encode()).hexdigest()[:16]
            node = {
                "id": f"manual.dynamic.{digest}",
                "label": label,
                "definition": definition,
                "parent_id": parent_id,
                "origin": "glm_created",
            }
            if label_zh.strip():
                node["label_zh"] = label_zh.strip()
            if definition_zh.strip():
                node["definition_zh"] = definition_zh.strip()
            self.nodes[node["id"]] = node
            self._save()
            return dict(node)

    def _save(self) -> None:
        self.dynamic_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": TAXONOMY_VERSION,
            "nodes": sorted(
                (node for node in self.nodes.values() if node.get("origin") == "glm_created"),
                key=lambda node: node["id"],
            ),
        }
        temporary = self.dynamic_path.with_suffix(self.dynamic_path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.dynamic_path)
