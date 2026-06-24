# Seg-RAG Vibe Coding Spec

## 0. 使用方式

这份 spec 用于后续直接进入 vibe coding。它不是论文式说明，而是给编码助手或开发者执行的实现说明书。

开发时优先遵守以下顺序：

1. 先跑通 MVP 闭环：上传图片 -> 生成区域 -> 生成描述 -> 建索引 -> 检索 -> 高亮证据 -> 简单问答。
2. 所有模型能力都通过 adapter 封装，先允许 mock/local fallback，后续再替换成 SAM/SAM2、Qwen2.5-VL、SigLIP、FAISS/Chroma 等真实实现。
3. 默认实现混合检索，不做“只分割检索”的单一路径。
4. 必须保留全图索引和全图检索 baseline，用于回答“为什么不是直接 image-text embedding 检索”。
5. 每个阶段都要有可运行 demo，不要等所有模块写完才集成。

## 1. 一句话目标

构建一个可运行的 Seg-RAG 多模态语义素材库系统，将图片拆解为可检索、可定位、可解释、可复用的区域级素材，并支持自然语言检索和基于证据区域的问答。

## 2. MVP 范围

MVP 只做以下能力：

1. 本地单机运行。
2. 支持上传或导入 20-100 张图片。
3. 自动生成图片元数据、缩略图、区域候选、区域 crop。
4. 为整图和区域生成 caption/tag。
5. 建立整图级和区域级索引。
6. 支持自然语言搜索，返回图片和区域结果。
7. 支持 mask 或 bbox overlay 高亮。
8. 支持简单 RAG 问答，回答中附带引用区域。
9. 支持基础评测：全图检索 vs 区域检索 vs 混合检索。

MVP 不做：

1. 用户登录和权限。
2. 多租户。
3. 大模型训练。
4. 视频。
5. 复杂人工标注协作。
6. 分布式任务调度。

## 3. 推荐技术栈

后端：

1. Python 3.10 或 3.11。
2. FastAPI。
3. SQLite + SQLAlchemy。
4. FAISS 或 Chroma，MVP 推荐先用 Chroma 或 FAISS CPU。
5. Pillow、OpenCV、NumPy。
6. Pydantic。

前端：

1. MVP 推荐 Gradio，开发快、适合课程展示。
2. 如果需要产品化界面，再迁移 React + Vite。

模型：

1. 分割：真实实现目标为 SAM/SAM2；MVP 先允许 simple grid / contour / mock segmenter。
2. Caption：真实实现目标为 Qwen2.5-VL、InternVL、LLaVA 或 API；MVP 先允许 mock captioner 或轻量 caption 模型。
3. 文本 embedding：sentence-transformers、BGE、E5 或 API。
4. 图像 embedding：CLIP/SigLIP/open-clip。
5. RAG 生成：本地 LLM、API 或 mock answerer。

## 4. 总体架构

```text
Image Upload
  -> Preprocess
  -> Global Caption
  -> Segmentation
  -> Region Crop
  -> Region Caption
  -> Embedding
  -> Vector Index
  -> Hybrid Retrieval
  -> Evidence Highlight
  -> RAG Answer
```

关键原则：

1. Image 和 Region 是核心领域对象。
2. 全图和区域都要生成 caption 和 embedding。
3. 检索默认混合：全图召回 + 区域召回 + caption 召回 + metadata + rerank。
4. RAG 只能基于检索证据回答，证据不足时明确说明不足。

## 5. 目标目录结构

```text
segrag/
  app/
    main.py
    api/
      images.py
      search.py
      qa.py
      tasks.py
    core/
      config.py
      paths.py
      logging.py
      ids.py
    db/
      database.py
      models.py
      schemas.py
      repositories.py
    ingestion/
      preprocess.py
      pipeline.py
    segmentation/
      base.py
      mock_segmenter.py
      sam_segmenter.py
      postprocess.py
    captioning/
      base.py
      mock_captioner.py
      vlm_captioner.py
      prompts.py
    embedding/
      base.py
      text_embedder.py
      image_embedder.py
      mock_embedder.py
    indexing/
      vector_store.py
      chroma_store.py
      faiss_store.py
    retrieval/
      query_parser.py
      hybrid_retriever.py
      scoring.py
      reranker.py
    rag/
      answerer.py
      prompts.py
    evaluation/
      datasets.py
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
    eval/
  configs/
    default.yaml
  scripts/
    ingest_folder.py
    rebuild_index.py
    run_eval.py
  tests/
  README.md
```

## 6. 数据模型

### 6.1 Image

必须字段：

```text
image_id: str
file_name: str
image_path: str
thumbnail_path: str
width: int
height: int
file_hash: str
source: str | null
user_tags: list[str]
global_caption: str | null
status: pending | processing | done | failed
error_message: str | null
created_at: datetime
updated_at: datetime
```

### 6.2 Region

必须字段：

```text
region_id: str
image_id: str
mask_path: str | null
crop_path: str
bbox: list[int]      # [x, y, w, h]
area_ratio: float
confidence: float | null
category: str | null
caption: str | null
tags: list[str]
position: str | null
model_version: str | null
created_at: datetime
```

### 6.3 QueryLog

必须字段：

```text
query_id: str
query_text: str
query_type: search | qa
strategy: str
retrieved_items: json
answer: str | null
latency_ms: int
feedback: json | null
created_at: datetime
```

## 7. 存储规范

所有产物放入 `data/`：

```text
data/images/{image_id}.{ext}
data/thumbnails/{image_id}.jpg
data/masks/{region_id}.png
data/crops/{region_id}.jpg
data/indexes/
data/db/segrag.sqlite3
```

要求：

1. 数据库只存路径，不存大二进制。
2. 删除 image 时，要删除关联 region 和向量索引；文件删除可以放到后续增强。
3. 所有路径由 `core/paths.py` 统一生成，避免散落硬编码。

## 8. Adapter 接口规范

所有模型能力必须通过接口调用，禁止业务代码直接依赖具体模型。

### 8.1 Segmenter

```python
class Segmenter:
    def segment(self, image_path: str) -> list[SegmentResult]:
        ...
```

`SegmentResult`：

```text
bbox: list[int]
mask: np.ndarray | None
confidence: float | None
area_ratio: float
```

MVP fallback：

1. `MockSegmenter`：返回 3-6 个规则区域，保证流程可跑通。
2. `ContourSegmenter`：用 OpenCV 简单轮廓生成区域，可选。
3. `SAMSegmenter`：后续接真实 SAM/SAM2。

### 8.2 Captioner

```python
class Captioner:
    def caption_image(self, image_path: str) -> CaptionResult:
        ...

    def caption_region(self, image_path: str, crop_path: str, bbox: list[int]) -> CaptionResult:
        ...
```

`CaptionResult`：

```text
caption: str
tags: list[str]
category: str | None
attributes: dict
model_version: str
```

MVP fallback：

1. `MockCaptioner`：根据文件名、区域位置、颜色统计生成简单 caption。
2. 后续替换 `VLMCategorizer` 或 API。

### 8.3 Embedder

```python
class TextEmbedder:
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        ...

class ImageEmbedder:
    def embed_images(self, image_paths: list[str]) -> np.ndarray:
        ...
```

MVP fallback：

1. 文本 embedding 可用 sentence-transformers。
2. 如果模型不可用，使用 deterministic hash embedding，保证测试稳定。

### 8.4 VectorStore

```python
class VectorStore:
    def upsert(self, collection: str, ids: list[str], vectors, metadatas: list[dict], documents: list[str]) -> None:
        ...

    def query(self, collection: str, vector, top_k: int, filters: dict | None = None) -> list[VectorHit]:
        ...

    def delete(self, collection: str, ids: list[str]) -> None:
        ...
```

集合命名：

```text
image_text
image_visual
region_text
region_visual
```

### 8.5 Answerer

```python
class Answerer:
    def answer(self, question: str, evidence: list[EvidenceItem]) -> AnswerResult:
        ...
```

要求：

1. 只基于 evidence 回答。
2. 证据不足时返回“不确定”。
3. 输出 citations，包含 image_id、region_id、bbox、reason。

## 9. 入库 Pipeline

函数入口：

```python
process_image(image_path: str, source: str | None, user_tags: list[str]) -> ImageRecord
```

处理步骤：

1. 计算 hash，检查重复。
2. 复制原图到 `data/images/`。
3. 读取宽高，生成缩略图。
4. 创建 Image 记录，状态设为 `processing`。
5. 生成整图 caption。
6. 调用 Segmenter 获取候选区域。
7. 对区域进行过滤和后处理。
8. 为每个区域生成 mask 文件和 crop 文件。
9. 为每个区域生成 caption/tag。
10. 生成整图和区域 embedding。
11. 写入向量索引。
12. Image 状态设为 `done`。
13. 任一步失败时记录错误，Image 状态设为 `failed`，不中断其他图片。

区域过滤规则：

```text
min_area_ratio: 0.002
max_area_ratio: 0.75
nms_iou_threshold: 0.8
max_regions_per_image: 30
crop_padding_ratio: 0.08
```

## 10. 检索 Pipeline

函数入口：

```python
search(query: str, top_k: int, filters: dict | None, strategy: str) -> list[SearchResult]
```

默认策略：`hybrid_region`

步骤：

1. 对 query 生成文本 embedding。
2. 召回 image_text Top-N。
3. 召回 region_text Top-N。
4. 如果有图像 embedding 支持，召回 image_visual 和 region_visual。
5. 读取数据库补齐 caption、tags、bbox、mask_path、crop_path。
6. 使用 RRF 或加权融合排序。
7. 对低质量区域降权。
8. 对 query 中出现的位置、颜色、用途关键词做 metadata 加分。
9. 输出 Top-K。

建议初始权重：

```text
image_text: 0.25
image_visual: 0.10
region_text: 0.40
region_visual: 0.15
metadata: 0.10
```

查询类型权重调整：

1. 全局风格查询，如“科技风封面”“校园生活照片”：提高 image_text/image_visual。
2. 局部对象查询，如“右上角图标”“叶片斑点”：提高 region_text/region_visual。
3. 可复用素材查询，如“适合抠出来做图标”：提高 region_text，并根据 area_ratio、bbox 清晰度加权。

## 11. RAG Pipeline

函数入口：

```python
answer_question(question: str, image_id: str | None, top_k: int) -> AnswerResult
```

步骤：

1. 如果指定 image_id，只在该图片内检索区域。
2. 如果不指定 image_id，在全库检索。
3. 获取 Top-K evidence。
4. 将 evidence 格式化为上下文。
5. 调用 Answerer 生成答案。
6. 返回 answer + citations。

Evidence 格式：

```text
image_id
region_id
caption
tags
bbox
score
source
crop_path
mask_path
```

回答约束：

1. 不允许脱离 evidence 编造。
2. 必须说明推荐或判断依据。
3. 必须返回 citations。
4. 证据不足时明确说明不足。

## 12. API Spec

### 12.1 上传图片

`POST /api/images`

请求：multipart form

字段：

```text
files: image[]
source: str | optional
user_tags: str | optional, comma-separated
```

响应：

```json
{
  "image_ids": ["img_xxx"],
  "status": "accepted"
}
```

MVP 可以同步处理；如果处理耗时较长，再升级为异步 task。

### 12.2 获取图片列表

`GET /api/images`

响应：

```json
{
  "items": [
    {
      "image_id": "img_xxx",
      "file_name": "demo.jpg",
      "thumbnail_url": "/assets/thumbnails/img_xxx.jpg",
      "global_caption": "...",
      "status": "done",
      "region_count": 12
    }
  ]
}
```

### 12.3 获取图片详情

`GET /api/images/{image_id}`

响应：

```json
{
  "image_id": "img_xxx",
  "image_url": "/assets/images/img_xxx.jpg",
  "thumbnail_url": "/assets/thumbnails/img_xxx.jpg",
  "global_caption": "...",
  "regions": [
    {
      "region_id": "reg_xxx",
      "bbox": [10, 20, 100, 80],
      "mask_url": "/assets/masks/reg_xxx.png",
      "crop_url": "/assets/crops/reg_xxx.jpg",
      "caption": "...",
      "tags": ["robot", "screen"],
      "score": null
    }
  ]
}
```

### 12.4 搜索

`POST /api/search`

请求：

```json
{
  "query": "找适合做PPT封面的蓝色科技风素材",
  "top_k": 10,
  "strategy": "hybrid_region",
  "filters": {}
}
```

响应：

```json
{
  "query": "找适合做PPT封面的蓝色科技风素材",
  "strategy": "hybrid_region",
  "results": [
    {
      "image_id": "img_xxx",
      "region_id": "reg_xxx",
      "score": 0.82,
      "image_url": "/assets/images/img_xxx.jpg",
      "crop_url": "/assets/crops/reg_xxx.jpg",
      "mask_url": "/assets/masks/reg_xxx.png",
      "bbox": [10, 20, 100, 80],
      "caption": "...",
      "tags": ["blue", "technology"],
      "reason": "颜色、风格和用途与查询匹配"
    }
  ]
}
```

### 12.5 问答

`POST /api/qa`

请求：

```json
{
  "question": "这张图里哪些区域适合用作图标素材？",
  "image_id": "img_xxx",
  "top_k": 5
}
```

响应：

```json
{
  "answer": "适合用作图标素材的区域包括...",
  "citations": [
    {
      "image_id": "img_xxx",
      "region_id": "reg_xxx",
      "bbox": [10, 20, 100, 80],
      "reason": "主体清晰，背景干扰少，适合裁剪复用"
    }
  ]
}
```

## 13. 前端 Spec

MVP 使用 Gradio，包含 4 个 tab。

### 13.1 Upload Tab

控件：

1. 文件上传。
2. source 输入框。
3. user_tags 输入框。
4. 开始入库按钮。
5. 处理日志。

验收：

1. 上传后能看到图片进入列表。
2. 失败时显示错误原因。

### 13.2 Gallery Tab

控件：

1. 图片列表。
2. 图片详情。
3. 区域列表。
4. 原图 + bbox/mask overlay。
5. 区域 caption/tag 展示。

验收：

1. 点击图片能查看区域。
2. 点击区域能高亮对应 bbox 或 mask。

### 13.3 Search Tab

控件：

1. query 输入框。
2. strategy 选择：`image_only`、`region_only`、`hybrid_region`。
3. top_k 输入。
4. 搜索结果网格。
5. 结果解释和区域高亮。

验收：

1. 能搜索到整图结果。
2. 能搜索到区域结果。
3. 不同策略可切换，用于对比演示。

### 13.4 QA Tab

控件：

1. question 输入框。
2. 可选 image_id 选择。
3. answer 输出。
4. citations 列表。
5. 引用区域高亮。

验收：

1. 回答必须带 citations。
2. citations 可定位到图片和区域。

## 14. 对比实验 Spec

必须实现以下 strategy，哪怕初期效果简单：

```text
image_only
region_only
hybrid_region
bbox_or_mock_region
```

评测输入文件：

`data/eval/queries.jsonl`

每行格式：

```json
{
  "query": "找蓝色科技风背景",
  "query_type": "style",
  "relevant_image_ids": ["img_001"],
  "relevant_region_ids": ["reg_003"]
}
```

输出指标：

1. Recall@1、Recall@5、Recall@10。
2. MRR。
3. nDCG@10。
4. region localization rate。
5. 平均延迟。

评测输出：

```text
data/eval/results_{timestamp}.json
data/eval/report_{timestamp}.md
```

报告必须包含：

1. 各 strategy 指标表。
2. 复杂查询表现。
3. 细粒度查询表现。
4. 失败案例列表。
5. 对三个质疑问题的实验回应。

## 15. 三个关键技术质疑的落地设计

### 15.1 端到端 VLM 是否更先进

代码中必须支持 `direct_vlm` 或 `image_only` baseline。

实现要求：

1. 不允许只实现 Seg-RAG 后宣称更好。
2. 必须保留全图 caption、全图 embedding、全图检索。
3. 当区域检索置信度低时，可以回退全图结果。

### 15.2 是否对比 image-text embedding

代码中必须支持全图 image-text embedding 检索。

实现要求：

1. `image_only` strategy 只使用全图 embedding 或全图 caption embedding。
2. `region_only` strategy 只使用区域 caption/crop embedding。
3. `hybrid_region` strategy 使用融合排序。
4. 评测脚本必须能输出三者对比。

### 15.3 为什么不用全图 embedding 或检测框

代码中必须支持 bbox/mock region 对比。

实现要求：

1. 如果真实检测器暂未接入，可以用 mock bbox 或 SAM bbox 近似。
2. 对比 bbox crop 和 mask/crop 区域结果。
3. 在结果中展示区域高亮，体现证据可定位性。

## 16. 配置文件

`configs/default.yaml`

```yaml
storage:
  data_dir: data

database:
  url: sqlite:///data/db/segrag.sqlite3

models:
  segmenter: mock
  captioner: mock
  text_embedder: sentence_transformers
  image_embedder: mock
  answerer: mock

retrieval:
  default_strategy: hybrid_region
  top_k_image: 20
  top_k_region: 50
  final_top_k: 10
  weights:
    image_text: 0.25
    image_visual: 0.10
    region_text: 0.40
    region_visual: 0.15
    metadata: 0.10

segmentation:
  min_area_ratio: 0.002
  max_area_ratio: 0.75
  nms_iou_threshold: 0.8
  max_regions_per_image: 30
  crop_padding_ratio: 0.08
```

## 17. 开发阶段

### Phase 0：项目脚手架

任务：

1. 创建目录结构。
2. 创建配置加载。
3. 创建 SQLite 连接。
4. 创建 FastAPI app。
5. 创建 Gradio 空页面。

验收：

1. 后端能启动。
2. 前端能启动。
3. `/health` 返回 OK。

### Phase 1：数据层

任务：

1. 实现 Image、Region、QueryLog 表。
2. 实现 repository。
3. 实现路径管理。
4. 实现图片 hash。

验收：

1. 单元测试能创建和读取 Image。
2. 单元测试能创建和读取 Region。

### Phase 2：入库和预处理

任务：

1. 上传图片。
2. 保存原图。
3. 生成缩略图。
4. 保存 Image 记录。

验收：

1. 上传一张图片后，`data/images` 和 `data/thumbnails` 有文件。
2. 数据库有 Image 记录。
3. Gallery 能显示图片。

### Phase 3：区域生成

任务：

1. 实现 Segmenter 接口。
2. 实现 MockSegmenter。
3. 实现 crop 生成。
4. 实现 mask 保存，可选。
5. 保存 Region 记录。

验收：

1. 每张图片至少生成 3 个区域。
2. Gallery 能显示区域列表。
3. 点击区域能高亮 bbox。

### Phase 4：caption 和 embedding

任务：

1. 实现 Captioner 接口。
2. 实现 MockCaptioner。
3. 实现 TextEmbedder。
4. 实现 VectorStore。
5. 入库时写入 image_text 和 region_text。

验收：

1. 图片有 global_caption。
2. 区域有 caption 和 tags。
3. 向量索引可查询。

### Phase 5：搜索

任务：

1. 实现 `image_only`。
2. 实现 `region_only`。
3. 实现 `hybrid_region`。
4. 实现 Search API。
5. 实现 Search Tab。

验收：

1. 输入 query 能返回结果。
2. 返回结果包含 image_id、region_id、score、caption、bbox。
3. 前端能展示 crop 和高亮区域。
4. strategy 可以切换。

### Phase 6：RAG 问答

任务：

1. 实现 Answerer 接口。
2. 实现 MockAnswerer。
3. 实现 QA API。
4. 实现 QA Tab。

验收：

1. 输入问题能返回 answer。
2. answer 包含 citations。
3. citations 能定位到区域。

### Phase 7：评测

任务：

1. 实现 queries.jsonl 读取。
2. 实现 Recall@K、MRR、nDCG。
3. 对 image_only、region_only、hybrid_region 跑评测。
4. 输出 markdown report。

验收：

1. 运行 `python scripts/run_eval.py` 生成结果。
2. 报告包含策略对比表。
3. 报告能回答复杂查询和细粒度查询是否提升。

### Phase 8：真实模型接入

任务：

1. 接入 SAM/SAM2。
2. 接入真实 VLM captioner。
3. 接入 CLIP/SigLIP image embedding。
4. 优化检索权重。

验收：

1. 不改业务代码，只改 adapter/config 即可切换模型。
2. mock 模式仍然可用，方便测试。

## 18. 测试要求

必须测试：

1. 图片路径生成。
2. hash 去重。
3. bbox 裁剪不越界。
4. Region 创建。
5. VectorStore upsert/query。
6. `image_only` 搜索。
7. `region_only` 搜索。
8. `hybrid_region` 搜索。
9. QA citations 不为空。
10. 评测指标计算。

测试命令：

```bash
pytest
```

代码质量命令：

```bash
ruff check .
```

## 19. Definition of Done

MVP 完成标准：

1. 能在本地启动后端和 Gradio 前端。
2. 能上传图片。
3. 能生成区域、crop、caption。
4. 能建立索引。
5. 能进行自然语言检索。
6. 能展示区域高亮。
7. 能进行简单问答并返回 citations。
8. 能切换 `image_only`、`region_only`、`hybrid_region`。
9. 能运行评测脚本并输出对比报告。
10. README 中写明安装、启动、导入图片、检索和评测步骤。

## 20. 给编码助手的执行提示

后续 vibe coding 时，可以直接使用下面这段作为总提示：

```text
请根据 SegRAG_Vibe_Coding_Spec_CN.md 实现 Seg-RAG MVP。

优先级：
1. 先实现可运行闭环，不要一开始接重模型。
2. 所有模型能力必须通过 adapter 封装。
3. 先使用 mock segmenter、mock captioner、可用的轻量 text embedder 跑通流程。
4. 必须实现 image_only、region_only、hybrid_region 三种检索策略。
5. 必须实现 Gradio 前端，包含 Upload、Gallery、Search、QA 四个 tab。
6. 必须实现评测脚本，能对比全图检索、区域检索、混合检索。
7. 不要实现登录、多租户、训练、视频等非 MVP 功能。
8. 每完成一个 phase，都运行测试并确认应用可启动。

交付：
1. 可运行代码。
2. README 启动说明。
3. 示例数据导入脚本。
4. 评测脚本和结果报告模板。
```

