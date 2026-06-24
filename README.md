# Seg-RAG

基于图像分割增强的多模态语义素材库与问答系统。

> 详细方案见 `SegRAG_Project_Report.pdf`、`SegRAG_Code_Requirements_CN.md`、`SegRAG_Vibe_Coding_Spec_CN.md`。

## 快速开始

### 1. 环境准备

```bash
uv python install 3.11
uv venv --python 3.11 .venv
uv pip install -e ".[dev]"
```

GPU 环境（真实模型）：

```bash
uv pip install -r requirements-gpu.txt
```

### 2. 配置

```bash
cp .env.example .env
# 默认 SEGRAG_CONFIG=configs/default.yaml（全 mock 模式，无需 GPU）
```

### 3. 启动后端 + 前端

```bash
# 后端 (FastAPI)
uv run uvicorn segrag.main:app --reload --host 0.0.0.0 --port 8000

# 前端 (Gradio，新开终端)
uv run python -m segrag.frontend.gradio_app
```

访问地址：
- API 文档：http://localhost:8000/docs
- Gradio 前端：http://localhost:7860
- 健康检查：http://localhost:8000/health

### 4. 导入图片

```bash
# 单张或整个文件夹
python scripts/ingest_folder.py --input ./sample_images --source course_material --tags "AI,PPT"
```

### 5. 运行评测

```bash
# 对比 image_only / region_only / hybrid_region 三策略
python scripts/run_eval.py --query-file data/eval/queries.jsonl --top-k 10
# 结果输出至 data/eval/report_{timestamp}.md
```

### 6. 开发命令

```bash
uv run pytest          # 单元 + 集成测试
uv run ruff check .    # Lint
uv run ruff format .   # 格式化
```

---

## 当前进度

- [x] **Phase 0**: 脚手架（FastAPI / SQLAlchemy / Gradio 空壳 / `/health`）
- [x] **Phase 1**: 数据层（Image / Region / QueryLog 表 + Repository）
- [x] **Phase 2**: 入库管线（上传 / hash 去重 / 缩略图 / `POST /api/images`）
- [x] **Phase 3**: 区域生成（MockSegmenter / postprocess / mask + crop 保存）
- [x] **Phase 4**: Caption + Embedding + 向量索引（MockCaptioner / sentence-transformers / Chroma）
- [x] **Phase 5**: 混合检索（`image_only` / `region_only` / `hybrid_region` + RRF 融合）
- [x] **Phase 6**: RAG 问答（MockAnswerer / citations / `POST /api/qa`）
- [x] **Phase 7**: 评测脚本（Recall@K / MRR / nDCG / region localization rate）
- [x] **Phase 8**: 真实模型 adapter（SAM2 / Qwen2.5-VL / SigLIP / BGE-M3）+ strict 模式 + 部署脚本

---

## 远端 GPU 部署（一键部署）

```bash
# 在远端 GPU 机器上：
git clone <repo> && cd ai
bash scripts/deploy_gpu.sh                  # 一键完成 venv + 装依赖 + 下载模型 + dry-run + smoke test

# 默认走 hf-mirror.com，国外服务器可设：
HF_ENDPOINT=https://huggingface.co bash scripts/deploy_gpu.sh

# 启动服务（strict 模式确保不会静默回退到 mock）
SEGRAG_CONFIG=configs/gpu.yaml SEGRAG_STRICT_MODELS=1 \
  uv run uvicorn segrag.main:app --host 0.0.0.0 --port 8000
```

### 部署前在本机做的预检

```bash
# 1. 验证所有真实 adapter 模块能 import（不需要 GPU）
uv run python scripts/dry_run_check.py --config configs/gpu.yaml
# 预期：21 passed（4 个权重 missing 是正常的，下载脚本会处理）

# 2. 验证下载清单
uv run python scripts/download_models.py --dry-run
# 预期：列出 4 个模型 ~20GB

# 3. 跑全量测试
uv run pytest -q
# 预期：44 passed
```

### 部署关键设计

1. **Strict 模式**: 远端必须设 `SEGRAG_STRICT_MODELS=1`。模型加载失败立即抛 `ConfigError`，不会静默回退到 mock（防止"以为在跑真实模型实际跑 mock"）
2. **模型单例**: factories.py 用 `_cached(key, builder)` 缓存所有 adapter，Qwen-7B 只加载一次
3. **Qwen 复用**: `QwenAnswerer` 默认复用 `QwenVLCaptioner._model`，节省 ~10GB 显存
4. **Linux 兼容**: `segrag/__init__.py` 顶部自动 swap pysqlite3 解决 Chroma sqlite 版本问题



## 目录结构

```
segrag/
  api/            routes: images / search / qa / tasks
  core/           config / paths / ids / logging / exceptions
  db/             SQLAlchemy models + repositories + schemas
  ingestion/      preprocess.py + pipeline.py (process_image 编排)
  segmentation/   base / mock_segmenter / postprocess
  captioning/     base / mock_captioner
  embedding/      base / mock_embedder / text_embedder (sentence-transformers)
  indexing/       base / chroma_store (4 collections)
  retrieval/      query_parser / hybrid_retriever / scoring (RRF)
  rag/            base / mock_answerer
  evaluation/     datasets / metrics / run_benchmark
  frontend/       gradio_app.py (Upload / Gallery / Search / QA / Eval 5 tabs)
  factories.py    adapter 工厂（mock↔真实模型一键切换）
configs/
  default.yaml    全 mock 模式（本地无 GPU 可用）
  gpu.yaml        云端真实模型配置模板
scripts/
  ingest_folder.py   批量入库
  run_eval.py        评测脚本
data/               运行时数据（gitignore）
  images / thumbnails / masks / crops / indexes / db / eval/
tests/              39 个单元 + 集成测试
```

---

## 架构原则

1. **Adapter 模式**：所有模型能力接口化，`configs/default.yaml` 全 mock，`configs/gpu.yaml` 切真实模型，业务代码零改动
2. **混合检索**：`image_only` / `region_only` / `hybrid_region` 三策略并存，用于评测对比
3. **证据驱动 RAG**：回答必须附带 citations（image_id / region_id / bbox / reason），证据不足时明确说明

---

## API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| GET  | /health | 健康检查 |
| POST | /api/images | 上传图片（同步入库） |
| GET  | /api/images | 图片列表 |
| GET  | /api/images/{id} | 图片详情 + 区域列表 |
| DELETE | /api/images/{id} | 删除图片 + 区域 + 向量 |
| POST | /api/search | 语义检索（三策略） |
| POST | /api/qa | RAG 问答 |
