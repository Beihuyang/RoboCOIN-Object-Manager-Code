# RoboCOIN Object Manager

把 RoboCOIN 机器人视频里的物体整理成可搜索、可追溯的物体库。项目使用 SAM3 生成掩码、SAM3.1 跟踪审核后的物体，再用 GLM 标注名称、类别和属性。标注员可以在浏览器里修正掩码、分类和分组。

物体库记录每个物体组的编号、类别、属性，以及组内各实例的来源数据集和视频路径。物体库页面支持 JSON 导出。

## 安装和启动

以 Ubuntu 22.04、Python 3.10 和支持 CUDA 的 NVIDIA 显卡为例。运行 GLM 标注需要可访问 GLM API 的网络和自己的 API 密钥。

1. 克隆仓库并安装系统依赖。

   ```bash
   git clone https://github.com/Beihuyang/RoboCOIN-Object-Manager-Code.git
   cd RoboCOIN-Object-Manager-Code
   sudo apt update
   sudo apt install -y python3.10 python3.10-venv ffmpeg
   ```

2. 准备模型和数据。将 RoboCOIN 视频和标注放在 `RoboCOIN_datasets/<数据集名称>/`。迁移已有审核成果时，从原环境复制 `objects/`。模型权重按以下路径放置，RealESRGAN 权重也可由安装脚本下载。

   ```text
   sam3_weights/
   ├── sam3.pt
   └── sam3.1_multiplex.pt
   models/
   ├── clip/ViT-L-14.pt
   └── realesrgan/RealESRGAN_x2plus.pth
   ```

3. 配置 GLM API，安装并启动。复制配置后，先在本地 `collector.env` 中填写自己的 `VLM_API_KEY`，再执行安装与启动。

   ```bash
   cp collector.env.example collector.env
   ```

   ```bash
   ./setup.sh
   ./start_collector.sh
   ```

   启动后访问 [本地审核页面](http://127.0.0.1:8888/review)。检查已安装环境可运行 `./setup.sh --check`。跨电脑部署见 [部署指南](docs/DEPLOYMENT_GUIDE.md)。

## 日常流程

| 步骤 | 页面 | 怎么操作 |
|---|---|---|
| 1. 审核并跟踪 | [掩码审核](http://127.0.0.1:8888/review) | 核对 SAM3 掩码，补充关键帧，必要时用框或正负点细化。确认后运行跟踪。 |
| 2. 生成并调整分类 | [人工调整树](http://127.0.0.1:8888/dedup) | 用「一键运行全流程」补标、分类并建库。随后人工调整节点、物体簇及属性。 |
| 3. 核对并导出 | [物体库](http://127.0.0.1:8888/new-library) | 查看代表图、编号和来源实例。需要结构化数据时，点击「导出物体库 JSON」。 |

自动分类使用人工定义的固定树。GLM 根据掩码目标及画面上下文选择已有类别。自动建库时，同一类别节点下颜色、尺寸、材质、形状和纹理完全一致的实例会归为一簇。操作细节见 [人工调整树图解](docs/collector_tree_guide/人工调整树操作说明_图解版.docx)和[数采员手册](docs/DATA_COLLECTOR_GUIDE.md)。

## 在哪里找代码和结果

| 路径 | 用途 |
|---|---|
| `start_collector.sh`、`viewer.py`、`templates/` | 启动与审核页面 |
| `stage1_track_select.py`、`stage3_attribute.py` | 掩码检测与跟踪、GLM 标注 |
| `run_vlm_library_pipeline.py`、`classify_fixed_tree.py` | 分类和建库流程 |
| `ontology/` | 固定分类树及属性选项 |
| `objects/tracks/` | 本机的掩码、跟踪结果和代表图 |
| `objects/new_library_work/`、`objects/new_library/` | 本机的人工调整树和最终物体库 |

导出的 JSON 每个条目对应一个物体组。`id` 是物体库编号，`path_id` 是可在界面搜索的路径编号，例如 `root/container/cup/0`。`source_instances` 列出组内各实例的来源，其中 `session_key` 记录数据集、视角和视频片段。

开发和维护时可查阅 [GLM 提示词说明](docs/GLM_PROMPTS.md)与 `tests/` 中的测试。
