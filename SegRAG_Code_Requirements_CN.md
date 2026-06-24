# Seg-RAG 代码需求文档

## 1. 项目概述

Seg-RAG 是一个基于图像分割增强的多模态语义素材库与问答系统。系统面向课程/PPT 图片素材管理、视觉内容理解、素材复用和证据增强问答场景，将图片从整图文件拆解为可检索、可解释、可复用的区域级语义单元。

系统核心流程为：

1. 用户上传图片或图片文件夹。
2. 系统对图片进行预处理并生成缩略图、元数据。
3. 使用 SAM/SAM2 生成候选区域 mask，必要时使用 Grounding DINO 或文本提示分割补充目标区域。
4. 对整图和区域 crop 分别生成 caption、tag、类别、视觉属性和用途描述。
5. 构建整图级、区域级、文本级多模态向量索引。
6. 用户输入自然语言查询后，系统返回相关图片、具体区域、mask 高亮和推荐理由。
7. RAG 问答模块基于检索到的图片区域、caption 和元数据生成带证据的回答。

## 2. 建设目标

### 2.1 MVP 目标

MVP 版本需要稳定完成以下能力：

1. 支持上传 20-100 张图片并建立小规模素材库。
2. 使用 SAM/SAM2 自动生成候选区域，保存 mask、bbox、crop、面积比例等信息。
3. 使用视觉语言模型或可替代 caption 模型为整图和区域生成描述与标签。
4. 使用 FAISS 或 Chroma 构建 caption embedding 和区域 embedding 索引。
5. 支持自然语言检索，返回 Top-K 图片和区域，并在前端高亮 mask。
6. 支持简单 RAG 问答，根据检索结果生成解释型回答。
7. 支持基础评测：整图检索 vs 区域检索、直接 VLM 回答 vs RAG 回答。

### 2.2 增强目标

增强版本可进一步实现：

1. 文本提示分割与自动分割混合。
2. 区域关系抽取，例如“屏幕旁边的机器人”“左上角的蓝色图标”。
3. 多路检索融合：整图 embedding、区域 crop embedding、caption embedding、tag、metadata、rerank。
4. 人工修正 mask 与反馈闭环。
5. COCO、YOLO-seg、mask PNG、crop 素材导出。
6. 垂直领域扩展，例如植物病害、中药识别、工业缺陷、遥感图像。

## 3. 非目标

MVP 阶段不强制实现以下内容：

1. 训练大型基础模型。
2. 大规模多用户权限系统。
3. 实时视频理解。
4. 复杂标注团队协作流程。
5. 必须使用 8 张 A100 进行全量训练。

## 4. 系统架构

```mermaid
flowchart LR
  A["图片上传"] --> B["预处理与元数据记录"]
  B --> C["整图语义理解"]
  B --> D["SAM/SAM2 自动分割"]
  D --> E["mask 过滤与 crop 生成"]
  E --> F["区域语义理解"]
  C --> G["多模态索引"]
  F --> G
  G --> H["自然语言检索"]
  H --> I["结果融合与 rerank"]
  I --> J["区域高亮与素材推荐"]
  I --> K["RAG 问答"]
  J --> L["前端展示"]
  K --> L
  L --> M["反馈与评测日志"]
```

### 4.1 后端架构

建议使用 Python + FastAPI 作为服务端主体：

1. `ingestion`：负责图片上传、文件存储、缩略图生成、元数据入库。
2. `segmentation`：负责 SAM/SAM2 自动分割、文本提示分割、mask 后处理。
3. `captioning`：负责整图和区域 caption/tag 生成。
4. `embedding`：负责文本、图片、区域 crop embedding 生成。
5. `indexing`：负责向量库写入、删除、更新和重建。
6. `retrieval`：负责自然语言检索、metadata filter、结果融合和 rerank。
7. `rag`：负责基于检索证据生成问答结果。
8. `evaluation`：负责离线评测、对比实验和用户反馈统计。
9. `api`：对外提供 REST API。

### 4.2 前端架构

MVP 可使用 Gradio 或 Streamlit 快速实现展示；若需要更像产品，可使用 React + Vite。

前端至少包含：

1. 图片入库页：上传图片、展示入库状态、查看处理进度。
2. 图片详情页：展示原图、mask 叠加层、区域列表、caption、tag、bbox。
3. 语义检索页：输入查询，返回图片和区域结果。
4. 问答页：输入问题，展示回答、引用区域、mask 高亮和来源说明。
5. 评测页：展示不同检索策略的 Top-K 命中率、人工相关性评分、失败案例。

## 5. 功能需求

### 5.1 图片入库

需求：

1. 支持单张图片上传。
2. 支持批量上传文件夹或压缩包。
3. 支持图片格式：JPG、JPEG、PNG、WEBP。
4. 记录文件名、路径、上传时间、来源、用户标签、图片宽高、文件大小。
5. 自动生成缩略图。
6. 对重复图片进行 hash 去重。

验收标准：

1. 上传成功后，数据库存在 Image 记录。
2. 原图和缩略图均可访问。
3. 上传失败时返回明确错误信息。

### 5.2 图像预处理

需求：

1. 统一读取 EXIF 方向并修正图片方向。
2. 对超大图片进行推理尺寸缩放，同时保留原图坐标映射。
3. 生成用于前端展示的缩略图。
4. 保存图片尺寸、颜色模式、hash。

验收标准：

1. 前端展示方向正确。
2. mask、bbox 能映射回原图坐标。

### 5.3 图像分割

需求：

1. 使用 SAM/SAM2 自动生成候选 mask。
2. 记录每个区域的 mask_path、bbox、area_ratio、置信度、稳定性评分。
3. 根据面积比例、重叠度、置信度过滤无效区域。
4. 为每个有效区域生成 crop，并支持 crop padding，以保留上下文。
5. 可选支持 Grounding DINO 文本提示定位，例如“robot”“screen”“blue icon”。
6. 对过小、过大、重叠严重的 mask 进行后处理。

验收标准：

1. 每张图片能生成若干区域记录。
2. mask 可以叠加回原图。
3. crop 与 bbox、mask 对应一致。
4. 失败图片不会中断批处理流程。

### 5.4 语义理解

需求：

1. 为整图生成 global_caption。
2. 为区域生成 region_caption。
3. 为区域生成 category、tags、visual_attributes、usage_description。
4. 区域 caption 生成时需要同时提供 crop 和上下文信息，减少小区域误判。
5. 对区域描述保存模型名称、prompt 版本、生成时间，方便复现。

推荐模型：

1. 快速方案：CLIP/SigLIP + BLIP 或轻量 caption 模型。
2. 高质量方案：Qwen2.5-VL、InternVL、LLaVA 系列。
3. 云端方案：调用可用的多模态大模型 API。

验收标准：

1. 每张图片存在整图 caption。
2. 每个有效区域存在 region caption 和 tags。
3. caption 结果可在前端查看。

### 5.5 多模态索引

需求：

1. 建立 image-level 索引：整图 embedding、整图 caption embedding、metadata。
2. 建立 region-level 索引：region crop embedding、region caption embedding、tags、metadata。
3. 支持向量库重建。
4. 支持 metadata filter，例如来源、标签、图片类型、区域面积、颜色、位置。
5. 支持多路召回后融合排序。

推荐实现：

1. MVP：SQLite + FAISS。
2. 快速产品原型：Chroma。
3. 大规模部署：Milvus 或 Qdrant。

验收标准：

1. 新图片入库后可以被检索到。
2. 删除图片后，对应 image 和 region 索引同步删除。
3. 向量库重建结果与数据库记录一致。

### 5.6 语义检索

需求：

1. 用户输入自然语言查询。
2. 系统同时执行整图召回、区域 caption 召回、区域 crop embedding 召回、标签召回。
3. 支持融合排序，输出最终 Top-K。
4. 返回结果必须包含 image_id、region_id、score、caption、tags、bbox、mask_path、crop_path、推荐理由。
5. 前端高亮对应区域。

建议排序流程：

1. Query 改写：提取对象、属性、位置、风格、用途。
2. 多路召回：整图、区域、caption、tag、metadata。
3. 召回融合：使用 RRF 或加权融合。
4. Rerank：使用跨模态 reranker、LLM rerank 或规则 rerank。
5. 证据输出：只把高置信结果交给 RAG。

验收标准：

1. 查询“蓝色科技风背景”能返回相关图片或背景区域。
2. 查询“包含机器人、屏幕、代码元素的素材”能返回对应区域或图片。
3. 查询结果能显示 mask 高亮和推荐理由。

### 5.7 RAG 问答

需求：

1. 用户输入关于素材库的问题。
2. 系统检索相关图片区域作为证据。
3. LLM/VLM 根据证据生成回答。
4. 回答必须附带引用区域、图片来源和理由。
5. 当证据不足时，系统需要明确说明“不确定”或“素材库中未找到充分证据”。

Prompt 要求：

1. 只能基于检索到的图片、区域 caption、tags、metadata 作答。
2. 不得把低置信推测写成事实。
3. 回答中说明推荐依据，例如对象、颜色、位置、用途、风格。
4. 返回引用列表，便于前端定位 mask。

验收标准：

1. 问答结果可以定位到具体图片或区域。
2. 回答能解释为什么推荐该区域。
3. 无相关素材时不编造结果。

### 5.8 可视化与导出

需求：

1. 支持原图与 mask overlay 展示。
2. 支持点击区域查看详情。
3. 支持导出 crop、mask PNG。
4. 可选支持 COCO 和 YOLO-seg 格式导出。
5. 支持导出检索结果清单。

验收标准：

1. mask 颜色清晰，边界可辨认。
2. 导出的 crop 和 mask 与数据库记录一致。
3. 导出文件可被常见标注工具读取。

## 6. 数据设计

### 6.1 Image 表

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| image_id | string | 图片唯一 ID |
| file_name | string | 原始文件名 |
| image_path | string | 原图路径 |
| thumbnail_path | string | 缩略图路径 |
| width | int | 原图宽度 |
| height | int | 原图高度 |
| file_hash | string | 去重 hash |
| source | string | 图片来源 |
| user_tags | json | 用户标签 |
| global_caption | text | 整图描述 |
| model_version | string | 描述生成模型版本 |
| created_at | datetime | 入库时间 |
| status | string | pending/processing/done/failed |

### 6.2 Region 表

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| region_id | string | 区域唯一 ID |
| image_id | string | 所属图片 ID |
| mask_path | string | mask 文件路径 |
| crop_path | string | 区域 crop 路径 |
| bbox | json | x, y, w, h |
| area_ratio | float | 区域面积占比 |
| confidence | float | 分割置信度或稳定性评分 |
| category | string | 区域类别 |
| caption | text | 区域描述 |
| tags | json | 区域标签 |
| visual_attributes | json | 颜色、风格、位置、纹理等 |
| position | string | left/top/center 等位置描述 |
| model_version | string | caption 模型版本 |
| created_at | datetime | 创建时间 |

### 6.3 Vector Index 元数据

| 字段 | 说明 |
| --- | --- |
| vector_id | 向量 ID |
| object_type | image/region/caption/tag |
| object_id | image_id 或 region_id |
| embedding_model | embedding 模型 |
| embedding_type | image/text/crop/caption |
| metadata | image_id、region_id、bbox、tags、source、area_ratio 等 |

### 6.4 Query Log 表

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| query_id | string | 查询 ID |
| query_text | text | 用户查询 |
| query_type | string | search/qa/recommendation |
| retrieved_items | json | 召回结果 |
| final_answer | text | RAG 答案 |
| strategy | string | 检索策略 |
| latency_ms | int | 耗时 |
| feedback | json | 用户反馈 |
| created_at | datetime | 时间 |

## 7. API 需求

### 7.1 图片入库

`POST /api/images`

请求：

```json
{
  "files": ["image files"],
  "source": "course_material",
  "user_tags": ["AI", "PPT"]
}
```

响应：

```json
{
  "task_id": "task_001",
  "image_ids": ["img_001"],
  "status": "queued"
}
```

### 7.2 查询处理状态

`GET /api/tasks/{task_id}`

响应：

```json
{
  "task_id": "task_001",
  "status": "processing",
  "progress": 0.6,
  "message": "captioning regions"
}
```

### 7.3 图片详情

`GET /api/images/{image_id}`

响应需包含图片元数据、整图 caption、区域列表、mask/crop 访问地址。

### 7.4 语义检索

`POST /api/search`

请求：

```json
{
  "query": "找适合做多模态课程封面的蓝色科技风图片",
  "top_k": 10,
  "filters": {
    "source": "course_material"
  },
  "strategy": "hybrid_region"
}
```

响应：

```json
{
  "query": "找适合做多模态课程封面的蓝色科技风图片",
  "results": [
    {
      "image_id": "img_001",
      "region_id": "reg_003",
      "score": 0.87,
      "caption": "蓝色科技风背景区域，包含发光线条和抽象网络结构",
      "bbox": [10, 20, 520, 300],
      "mask_url": "/assets/masks/reg_003.png",
      "crop_url": "/assets/crops/reg_003.png",
      "reason": "颜色、风格和用途与查询匹配"
    }
  ]
}
```

### 7.5 RAG 问答

`POST /api/qa`

请求：

```json
{
  "question": "这张图里哪些区域适合用作图标素材？",
  "image_id": "img_001",
  "top_k": 5
}
```

响应：

```json
{
  "answer": "适合用作图标素材的区域包括右上角的机器人图标和中部的代码窗口图形。",
  "citations": [
    {
      "image_id": "img_001",
      "region_id": "reg_002",
      "bbox": [400, 50, 120, 120],
      "reason": "边界清晰、主体独立、适合裁剪复用"
    }
  ]
}
```

## 8. 检索策略设计

### 8.1 推荐采用混合检索

系统不应只依赖单一“先分割再检索”，而应采用多粒度混合检索：

1. 整图检索：保证全局场景、风格、主题召回。
2. 区域检索：保证对象、局部属性、可复用素材召回。
3. 区域 caption 检索：提升复杂自然语言查询的语义匹配。
4. 区域 crop embedding 检索：提升视觉相似素材检索。
5. 标签与 metadata 检索：提升颜色、位置、来源、面积等结构化筛选。
6. Rerank：减少分割错误、caption 错误和 embedding 误召回。

最终结果应返回图片和区域两级对象，并保留全图作为兜底证据。

### 8.2 分割错误的影响与缓解

分割确实可能产生误分、漏分，并影响后续 caption 和检索。因此系统需要从设计上降低错误传播：

1. 保留整图索引，不让系统完全依赖 mask。
2. 对每张图片建立多粒度索引：整图、候选区域、文本提示区域、上下文 crop。
3. 对 mask 使用面积比例、稳定性、重叠度、边界质量进行过滤。
4. 区域 crop 生成时加入 padding，避免模型只看到残缺对象。
5. 使用文本提示分割补充分割漏掉的目标。
6. 检索时融合整图结果和区域结果，而不是只返回区域结果。
7. 对低置信区域降低排序权重。
8. 支持人工修正或删除明显错误的 mask。
9. 在 RAG 回答中暴露证据区域，便于用户发现错误。

## 9. 针对三个核心问题的技术回答与设计

### 问题 1：端到端模型可以直接把图作为输入并给出分析结果，先分割再分析是不是更落后？

结论：不是更落后，而是目标不同。端到端 VLM 适合直接问答和全局理解；Seg-RAG 适合素材库检索、区域定位、证据展示、局部复用和可评测管理。分割不是替代 VLM，而是为 VLM 和 RAG 提供更细粒度的证据单元。

端到端 VLM 的优势：

1. 流程短，适合单张图片即时问答。
2. 不依赖分割质量。
3. 对整体场景、风格、关系理解较自然。

端到端 VLM 的不足：

1. 对大规模素材库检索不经济，每次都让模型看所有图片成本高。
2. 回答通常缺少可复用的结构化区域证据。
3. 对“小目标、局部属性、可裁剪素材”的定位能力不稳定。
4. 不方便导出 mask、crop、COCO/YOLO-seg 标注。
5. 对复杂查询的结果难以解释和复核。

Seg-RAG 的定位：

1. 先离线分割和理解，在线检索时速度更快。
2. 将图片转成 image-region-caption-tag-mask 的结构化素材库。
3. 检索结果能定位到区域，并能高亮展示证据。
4. 支持素材复用和标注导出，这是纯端到端问答无法直接满足的。

设计要求：

1. 系统必须保留“整图 VLM/整图 embedding”作为对照和兜底。
2. 系统必须实现“全图回答”和“分割增强回答”两种策略，支持实验对比。
3. 当分割置信度低或区域召回不足时，自动回退到整图理解。
4. RAG 回答中需要展示证据区域，避免把分割错误隐藏起来。

### 问题 2：有没有和直接做 image-text embedding 检索的方法做过对比，尤其是复杂查询、细粒度查询？

报告中已经提出“整图检索 vs 区域检索”的评估方向，但尚未给出实际实验结果。代码需求中应把该对比作为必须实现的评测任务，不能只做主观展示。

必须对比的 baseline：

1. Baseline A：整图 image-text embedding 检索，例如 CLIP/SigLIP 全图向量。
2. Baseline B：整图 caption embedding 检索。
3. Baseline C：检测框 crop embedding 检索，例如 YOLO/Grounding DINO bbox。
4. Method D：Seg-RAG 区域 mask + region caption embedding 检索。
5. Method E：混合检索，整图 + 区域 + caption + metadata + rerank。

查询集需要分层设计：

1. 简单对象查询：例如“机器人”“屏幕”“植物叶片”。
2. 属性查询：例如“蓝色背景”“红色按钮”“有斑点的叶片”。
3. 位置查询：例如“左上角的图标”“屏幕旁边的人物”。
4. 用途查询：例如“适合做 PPT 封面的图片”“适合作为图标素材的区域”。
5. 组合查询：例如“包含机器人、屏幕和代码元素的科技风素材”。
6. 细粒度查询：例如“小尺寸独立图标”“叶片边缘有斑点的区域”。

评测指标：

1. Recall@K。
2. Precision@K。
3. MRR。
4. nDCG@K。
5. 人工相关性评分。
6. 证据可定位率，即返回结果是否能定位到正确区域。
7. 复杂查询成功率。
8. 查询耗时和生成成本。

预期假设：

1. 简单全局查询上，整图 embedding 可能已经足够。
2. 小目标、局部属性、可复用区域、复杂组合查询上，区域级索引应更有优势。
3. 最终系统应以混合检索作为默认策略，而不是只使用区域检索。

### 问题 3：为什么一定要先分割再检索？直接用全图 embedding 或检测框检索有什么不足？

结论：不应理解为“一定只能先分割再检索”。合理方案是“全图召回 + 区域级精排 + 证据高亮”的混合架构。分割的价值在于提供更细粒度、更可解释、更可复用的检索单元。

全图 embedding 的不足：

1. 多对象图片会被压缩成单个向量，小目标语义容易被背景或主体对象淹没。
2. 用户查询局部元素时，整图向量只能返回整张图，无法说明具体哪个区域匹配。
3. 对“颜色 + 对象 + 位置 + 用途”的组合查询表达不足。
4. 不支持直接导出可复用 crop、mask 或标注。
5. RAG 回答缺少明确可视证据，解释性较弱。

检测框检索的不足：

1. bbox 是矩形，会包含大量背景，影响 crop embedding 和 caption。
2. 传统检测器通常依赖固定类别，不适合开放词汇素材库。
3. 对不规则对象、背景区域、纹理、风格素材支持较弱。
4. 检测框无法提供精细 mask，不适合抠图、标注导出和区域复用。
5. 复杂场景下 bbox 可能覆盖多个对象，导致语义混杂。

分割检索的优势：

1. mask 更贴合真实对象或区域边界。
2. 可以把整图拆成多个可检索单元，提高细粒度查询能力。
3. 可以返回高亮证据，增强可解释性。
4. 可以导出 mask/crop，用于 PPT 素材、标注和数据集构建。
5. 可以与 VLM caption 结合，把视觉区域转成可检索文本。

工程上推荐：

1. 默认采用混合检索，而不是单一路径。
2. 初召回阶段允许全图 embedding 参与。
3. 精排阶段重点使用区域 caption、区域 crop、mask 质量和 metadata。
4. 对于明确的全局查询，例如“校园生活照片”“蓝色科技风封面”，提高整图权重。
5. 对于明确的局部查询，例如“右下角图标”“叶片斑点”，提高区域权重。

## 10. 实验设计

### 10.1 数据集

MVP 阶段：

1. 20-100 张课程/PPT/设计素材图片。
2. 每张图片生成 5-30 个候选区域。
3. 人工构建 50-100 条查询。
4. 对每条查询标注相关图片和相关区域。

增强阶段：

1. 500-5000 张图片。
2. 增加植物、中药、工业缺陷等垂直场景。
3. 构建复杂查询和细粒度查询标注集。

### 10.2 对比实验

| 实验 | 对比方法 | 指标 |
| --- | --- | --- |
| 整图检索 vs 区域检索 | image-level embedding vs region-level embedding | Recall@K、nDCG@K、人工相关性 |
| image-text embedding vs Seg-RAG | CLIP/SigLIP 全图检索 vs 区域 caption + crop 检索 | 复杂查询成功率、证据可定位率 |
| bbox vs mask | 检测框 crop vs 分割 mask crop | 细粒度相关性、可复用性评分 |
| 直接 VLM vs RAG | 单图/多图直接回答 vs 检索增强回答 | 准确率、证据相关性、幻觉率 |
| caption 策略 | 标签、短 caption、详细 caption | 检索相关性、用户评分 |

### 10.3 人工评分标准

每个检索结果可按 0-3 分打分：

| 分数 | 含义 |
| --- | --- |
| 0 | 完全无关 |
| 1 | 弱相关，只匹配部分主题 |
| 2 | 相关，但区域或理由不够准确 |
| 3 | 高度相关，区域定位正确且理由充分 |

## 11. 环境部署

### 11.1 推荐环境

MVP 推荐：

1. OS：Ubuntu 22.04 或 Windows 11 + WSL2。
2. Python：3.10 或 3.11。
3. CUDA：12.1 或 12.4。
4. PyTorch：与 CUDA 匹配的稳定版本。
5. GPU：1 张 16GB-24GB 显存 GPU；若使用较大 VLM，推荐 1 张 A100 40GB/80GB。
6. RAM：32GB 起步。
7. Disk：50GB 起步，建议 SSD。

高分版本推荐：

1. GPU：1-2 张 A100。
2. RAM：64GB-128GB。
3. Disk：200GB-1TB SSD。
4. 支持离线批量 caption 和向量重建。

增强版本推荐：

1. GPU：2-4 张 A100。
2. 用于 LoRA 微调、多模型对比、大规模评测和垂直领域适配。

上限资源：

1. 最多 8 张 A100。
2. 仅在大规模数据构建、多模型并行实验、视频素材扩展或训练更大模型时需要。

### 11.2 Python 依赖

核心依赖建议：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install fastapi uvicorn gradio streamlit
pip install numpy pandas pillow opencv-python pydantic python-multipart
pip install torch torchvision torchaudio
pip install transformers accelerate sentence-transformers
pip install faiss-cpu chromadb
pip install open-clip-torch timm
pip install sqlalchemy alembic
pip install pytest ruff
```

GPU 版本 FAISS 可按实际 CUDA 环境安装：

```bash
pip install faiss-gpu
```

SAM/SAM2 和 Grounding DINO 建议按官方仓库说明安装，并固定 commit 或 release 版本，避免复现实验时版本漂移。

### 11.3 目录结构

建议代码结构：

```text
segrag/
  app/
    api/
      routes_images.py
      routes_search.py
      routes_qa.py
    core/
      config.py
      logging.py
      task_queue.py
    ingestion/
      image_loader.py
      preprocessing.py
    segmentation/
      sam_segmenter.py
      grounding_segmenter.py
      mask_postprocess.py
    captioning/
      vlm_captioner.py
      prompt_templates.py
    embedding/
      image_embedder.py
      text_embedder.py
    indexing/
      vector_store.py
      sqlite_store.py
      rebuild_index.py
    retrieval/
      hybrid_retriever.py
      reranker.py
    rag/
      qa_chain.py
      answer_prompt.py
    evaluation/
      build_queries.py
      metrics.py
      run_benchmark.py
    frontend/
      gradio_app.py
  data/
    images/
    thumbnails/
    masks/
    crops/
    indexes/
    db/
  configs/
    default.yaml
  tests/
  scripts/
    ingest_folder.py
    rebuild_index.py
    run_eval.py
  README.md
```

### 11.4 配置项

建议使用 `configs/default.yaml` 或环境变量管理：

```yaml
storage:
  data_dir: data
  image_dir: data/images
  mask_dir: data/masks
  crop_dir: data/crops
  index_dir: data/indexes

database:
  url: sqlite:///data/db/segrag.sqlite3

models:
  segmenter: sam2
  vlm: qwen2_5_vl
  text_embedding: bge-m3
  image_embedding: siglip

retrieval:
  top_k_image: 20
  top_k_region: 50
  final_top_k: 10
  image_weight: 0.25
  region_caption_weight: 0.35
  region_crop_weight: 0.25
  metadata_weight: 0.15

segmentation:
  min_area_ratio: 0.002
  max_area_ratio: 0.75
  nms_iou_threshold: 0.8
  crop_padding_ratio: 0.08
```

### 11.5 启动方式

开发环境：

```bash
uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload
python app/frontend/gradio_app.py
```

批量入库：

```bash
python scripts/ingest_folder.py --input ./sample_images --source course_material
```

重建索引：

```bash
python scripts/rebuild_index.py
```

运行评测：

```bash
python scripts/run_eval.py --query-file data/eval/queries.jsonl --strategy hybrid_region
```

## 12. 资源估算

### 12.1 计算资源

| 版本 | GPU | RAM | 适合内容 |
| --- | --- | --- | --- |
| 保底版 | 1 张 16GB-24GB GPU 或 1 张 A100 | 32GB | SAM/SAM2 推理、少量图片、基础检索 |
| 高分版 | 1-2 张 A100 | 64GB-128GB | 批量 caption、多模态向量库、RAG 问答 |
| 增强版 | 2-4 张 A100 | 128GB+ | LoRA 微调、多模型对比、批量评测 |
| 上限资源 | 最多 8 张 A100 | 256GB+ | 大规模实验、并行模型评测、视频扩展 |

### 12.2 存储资源

估算方式：

1. 原图：按每张 1-5MB 估算。
2. 缩略图：按每张 100-300KB 估算。
3. mask：按每区域 50-300KB 估算。
4. crop：按每区域 100KB-1MB 估算。
5. 向量索引：与图片数、区域数和 embedding 维度相关。

MVP 100 张图片、每张 20 个区域：

1. 原图：约 100-500MB。
2. crop 和 mask：约 1-5GB。
3. 向量索引和数据库：小于 1GB。
4. 总计建议预留 10-20GB。

1000-5000 张图片：

1. 建议预留 100GB-500GB SSD。
2. 若保存多版本 caption、多个 embedding 模型和评测输出，需要更高存储。

### 12.3 时间资源

MVP 开发排期建议：

| 阶段 | 时间 | 交付物 |
| --- | --- | --- |
| 第 1 周 | 架构与入库 | 图片上传、数据库、目录结构 |
| 第 2 周 | 分割与展示 | mask、bbox、crop、前端 overlay |
| 第 3 周 | caption 与索引 | 整图/区域描述、embedding、向量库 |
| 第 4 周 | 检索与问答 | 混合检索、RAG 回答、证据展示 |
| 第 5 周 | 评测与优化 | 对比实验、失败案例、报告图表 |

## 13. 质量要求

### 13.1 性能

MVP 指标：

1. 单张图片入库处理时间可接受在 10-60 秒，取决于模型大小和区域数量。
2. 已建索引后的检索响应时间应小于 2 秒。
3. RAG 问答响应时间应小于 10 秒。
4. 批量处理允许异步任务，不阻塞前端。

### 13.2 稳定性

1. 单张图片处理失败不能中断整个批处理任务。
2. 模型加载失败需要给出明确错误信息。
3. 向量库和 SQLite 记录需要能一致重建。
4. 任务状态必须可查询。

### 13.3 可复现性

1. 记录模型版本、prompt 版本和配置。
2. 评测数据和策略参数需要保存。
3. 每次检索记录 strategy 和 top_k。
4. 支持固定随机种子。

## 14. 测试需求

### 14.1 单元测试

1. 图片 hash 与去重。
2. bbox 与 mask 坐标转换。
3. crop padding 边界处理。
4. 向量库写入与删除。
5. 检索融合排序。
6. API 请求参数校验。

### 14.2 集成测试

1. 上传图片到完成分割、caption、索引的完整流程。
2. 检索结果能正确返回 image_id 和 region_id。
3. RAG 回答能引用检索证据。
4. 删除图片后相关区域和向量同步删除。

### 14.3 评测测试

1. 固定 query 集合下输出 Recall@K、nDCG@K、MRR。
2. 对比不同 strategy 的结果。
3. 保存失败案例供报告分析。

## 15. 风险与应对

| 风险 | 表现 | 应对 |
| --- | --- | --- |
| 分割错误 | mask 误分、漏分、过碎 | 整图兜底、文本提示分割、mask 过滤、人工修正 |
| caption 错误 | 小区域识别错误 | crop padding、整图上下文、人工抽样、低置信降权 |
| 检索不准 | 返回结果不符合查询 | 多路召回、metadata filter、rerank、查询改写 |
| 项目范围过大 | 同时做素材库、标注、微调 | 先完成 MVP，再扩展 |
| 显存压力 | VLM 推理慢或 OOM | 使用 7B 级模型、离线批处理、量化推理 |
| 评测不足 | 只能展示，无法证明提升 | 强制加入 baseline 对比和人工评分 |

## 16. 交付物

1. 可运行的 Seg-RAG 原型系统。
2. 图片入库、自动分割、区域语义生成、向量索引、自然语言检索和 RAG 问答功能。
3. 结构化素材数据：原图、缩略图、mask、crop、caption、tag、embedding、metadata。
4. 前端演示页面：入库、详情、检索、问答、评测。
5. 对比实验结果：整图检索、image-text embedding、bbox 检索、区域检索、混合检索。
6. 课程报告与演示材料所需截图和指标表。

