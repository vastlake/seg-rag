# Seg-RAG 云端模型部署方案(Model Deployment)

> 本文档定义 Phase 8 真实模型在云端 GPU 的部署方式、显存估算、加载代码、故障排查。

## 1. 设计目标

1. **平台无关**:不绑定 AutoDL/Colab/自有服务器,只依赖通用 Linux + CUDA + Python
2. **零业务代码改动**:Phase 0-7 跑通的代码,Phase 8 只改 `configs/gpu.yaml` 和 `models/` 目录即可切换
3. **显存友好**:单卡 24GB 能跑全部模型(7B VLM + SAM2 + SigLIP)
4. **加载顺序**:重模型(VLM)和分割模型尽量错峰加载,减少峰值显存
5. **HF 镜像**:支持国内访问,默认走 `hf-mirror.com`

## 2. 硬件要求

### 2.1 推荐配置

| 资源 | 推荐 | 最低 |
| --- | --- | --- |
| GPU | RTX 4090 / A5000 / A100 (24GB) | 16GB(需更激进量化) |
| RAM | 32GB | 16GB |
| Disk | 100GB SSD | 50GB |
| CUDA | 12.1 | 11.8 |
| Python | 3.11 | 3.10 |

### 2.2 显存预算

| 模型 | 精度 | 显存 | 备注 |
| --- | --- | --- | --- |
| Qwen2.5-VL-7B-Instruct | 4-bit (bnb) | ~10 GB | 含 KV cache |
| SAM2-Large | FP16 | ~6 GB | image_encoder 占大头 |
| SigLIP-Base-Patch16-384 | FP16 | ~2 GB | |
| BGE-M3 | FP16 | ~2 GB | |
| **峰值** | - | **~20 GB** | 顺序加载可降至 ~14 GB |

### 2.3 CPU/IO 要求

- CPU 6 核以上(数据预处理 + 多 worker 入库)
- 入库 100 张图建议 NVMe SSD,HDD 会拖慢 mask/crop 写盘

## 3. 平台兼容方案

### 3.1 通用安装步骤

```bash
# 1. 检测环境
nvidia-smi                     # 确认 GPU + CUDA
python --version               # 确认 3.10+
nvcc --version                 # 确认 CUDA toolkit

# 2. 创建虚拟环境
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# 3. 装 PyTorch(按 CUDA 版本选)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 4. 装基础依赖(本地 mock 也用)
pip install -r requirements.txt

# 5. 装 GPU 专属依赖
pip install -r requirements-gpu.txt
```

### 3.2 平台特定提示

| 平台 | 关键差异 | 建议 |
| --- | --- | --- |
| **AutoDL** | 已预装 CUDA + PyTorch,需选对镜像 | 选 PyTorch 2.3 + CUDA 12.1 镜像;HF_ENDPOINT 自动可用 |
| **Colab Pro** | 每次重置环境,临时盘 | 用 `!bash setup_gpu_env.sh` 快速重装,模型存 Google Drive |
| **自有服务器** | 需手动装 CUDA toolkit + nvidia-driver | 推荐用 Docker `nvidia/cuda:12.1-devel-ubuntu22.04` 基础镜像 |

### 3.3 `requirements-gpu.txt` 主要内容

```text
# 基础(已在 requirements.txt)外的 GPU 专属依赖
transformers>=4.45.0
accelerate>=0.34.0
bitsandbytes>=0.43.0          # 4-bit 量化
sentencepiece
einops

# 分割模型
git+https://github.com/facebookresearch/segment-anything-2.git

# 可选:文本提示分割
groundingdino-py>=0.4.0

# Embedding 模型
open-clip-torch>=2.24.0       # SigLIP 也走 open_clip 加载
FlagEmbedding>=1.2.0          # bge-m3

# 性能优化(可选)
flash-attn>=2.5.0; platform_system == "Linux"  # 速度+显存优化
```

## 4. 模型权重下载

### 4.1 HuggingFace 镜像

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=$PWD/models      # 模型存到项目目录
```

### 4.2 模型清单与下载

| 模型 | HF Repo | 大小 | 命令 |
| --- | --- | --- | --- |
| Qwen2.5-VL-7B-Instruct | `Qwen/Qwen2.5-VL-7B-Instruct` | ~16GB | `huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct` |
| SAM2-Large | `facebook/sam2-hiera-large` | ~900MB | `huggingface-cli download facebook/sam2-hiera-large` |
| SigLIP-Base | `google/siglip-base-patch16-384` | ~400MB | `huggingface-cli download google/siglip-base-patch16-384` |
| BGE-M3 | `BAAI/bge-m3` | ~2.3GB | `huggingface-cli download BAAI/bge-m3` |
| Grounding DINO(可选) | `IDEA-Research/grounding-dino-base` | ~700MB | 同上 |

### 4.3 一键下载脚本

`scripts/download_models.py`:

```python
"""
下载所有真实模型到 models/ 目录

用法:
    HF_ENDPOINT=https://hf-mirror.com python scripts/download_models.py
"""
from huggingface_hub import snapshot_download
import os

MODELS = [
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "facebook/sam2-hiera-large",
    "google/siglip-base-patch16-384",
    "BAAI/bge-m3",
]

for repo in MODELS:
    print(f"Downloading {repo}...")
    snapshot_download(
        repo_id=repo,
        local_dir=os.path.join("models", repo.replace("/", "__")),
        local_dir_use_symlinks=False,
    )
```

## 5. 模型加载实现要点

### 5.1 SAM2(`segrag/segmentation/sam_segmenter.py`)

```python
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.build_sam import build_sam2

class SAMSegmenter:
    def __init__(self, checkpoint: str, model_cfg: str, device: str = "cuda"):
        self.model = build_sam2(model_cfg, checkpoint, device=device)
        self.generator = SAM2AutomaticMaskGenerator(
            self.model,
            points_per_side=32,
            pred_iou_thresh=0.85,
            stability_score_thresh=0.92,
            min_mask_region_area=200,
        )

    def segment(self, image_path: str) -> list[SegmentResult]:
        import cv2
        image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        masks = self.generator.generate(image)
        results = []
        for m in masks:
            x, y, mw, mh = m["bbox"]
            results.append(SegmentResult(
                bbox=(int(x), int(y), int(mw), int(mh)),
                mask=m["segmentation"],
                confidence=float(m["predicted_iou"]),
                area_ratio=float(m["area"]) / (h * w),
            ))
        return results
```

### 5.2 Qwen2.5-VL Captioner(`segrag/captioning/qwen_vl_captioner.py`)

```python
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from PIL import Image
import torch

class QwenVLCaptioner:
    _shared_model = None  # Answerer 复用同一个实例

    def __init__(self, model_path: str, device: str = "cuda"):
        if QwenVLCaptioner._shared_model is None:
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
            QwenVLCaptioner._shared_model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_path,
                quantization_config=bnb,
                device_map=device,
            )
            QwenVLCaptioner._processor = AutoProcessor.from_pretrained(model_path)
        self.model = QwenVLCaptioner._shared_model
        self.processor = QwenVLCaptioner._processor

    def caption_image(self, image_path: str) -> CaptionResult:
        prompt = "请用一段话描述这张图的主题、风格、主要对象,并列出关键标签。"
        return self._caption(image_path, prompt, scope="global")

    def caption_region(self, image_path: str, crop_path: str, bbox) -> CaptionResult:
        prompt = (
            "你正在为一个素材库标注区域。"
            "请描述这个区域包含什么对象、颜色和风格,并说明它适合做什么用途。"
        )
        return self._caption(crop_path, prompt, scope="region", original=image_path)

    def _caption(self, image_path: str, prompt: str, scope: str, original: str | None = None):
        image = Image.open(image_path).convert("RGB")
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=200, do_sample=False)
        answer = self.processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        return CaptionResult(
            caption=answer.strip(),
            tags=self._extract_tags(answer),
            category=None,
            attributes={},
            model_version="qwen2.5-vl-7b-4bit",
        )
```

### 5.3 SigLIP Image Embedder(`segrag/embedding/image_embedder.py`)

```python
from transformers import AutoProcessor, AutoModel
import torch

class SigLIPEmbedder:
    def __init__(self, model_path: str, device: str = "cuda"):
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=torch.float16).to(device)
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.device = device
        self.model.eval()

    def embed_images(self, image_paths: list[str]) -> np.ndarray:
        from PIL import Image
        images = [Image.open(p).convert("RGB") for p in image_paths]
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            feats = self.model.get_image_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().float().numpy()
```

### 5.4 BGE-M3 Text Embedder

```python
from FlagEmbedding import BGEM3FlagModel

class BGETextEmbedder:
    def __init__(self, model_path: str, device: str = "cuda"):
        self.model = BGEM3FlagModel(model_path, use_fp16=True, device=device)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        out = self.model.encode(texts, return_dense=True, return_sparse=False)
        return out["dense_vecs"]
```

### 5.5 Qwen Answerer(复用 Captioner 模型)

```python
class QwenAnswerer:
    def __init__(self, captioner: QwenVLCaptioner):
        self.model = captioner.model
        self.processor = captioner.processor

    def answer(self, question: str, evidence: list[EvidenceItem]) -> AnswerResult:
        evidence_text = "\n".join(
            f"[{i+1}] image={e.image_id} region={e.region_id} caption={e.caption} tags={e.tags}"
            for i, e in enumerate(evidence)
        )
        prompt = f"""你是素材库问答助手。只能基于下方证据作答,不得编造。
证据不足时明确说明"未找到充分证据"。

证据:
{evidence_text}

问题:{question}

请用 1-3 句话回答,然后用 [编号] 标注引用了哪些证据。"""
        # ... 复用 captioner 的 generate 流程
```

## 6. configs/gpu.yaml(切换至真实模型)

```yaml
storage:
  data_dir: data

database:
  url: sqlite:///data/db/segrag.sqlite3

models:
  segmenter: sam2
  segmenter_config:
    checkpoint: models/facebook__sam2-hiera-large/sam2_hiera_large.pt
    model_cfg: configs/sam2/sam2_hiera_l.yaml
    device: cuda

  captioner: qwen_vl
  captioner_config:
    model_path: models/Qwen__Qwen2.5-VL-7B-Instruct
    device: cuda
    quantization: nf4

  text_embedder: bge_m3
  text_embedder_config:
    model_path: models/BAAI__bge-m3
    device: cuda

  image_embedder: siglip
  image_embedder_config:
    model_path: models/google__siglip-base-patch16-384
    device: cuda

  answerer: qwen_vl    # 复用 captioner 实例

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

## 7. 启动顺序与显存优化

### 7.1 推荐启动顺序(单卡 24GB)

```
1. 启动 FastAPI(无模型,~200MB)
2. 懒加载 SigLIP + BGE-M3(~4GB,常驻)
3. 入库阶段:加载 SAM2 → 跑完所有图分割 → 卸载 SAM2
4. 加载 Qwen2.5-VL → 跑 caption + RAG → 常驻
```

实现:每个 adapter 通过 lazy property 加载,提供 `unload()` 方法。

### 7.2 OOM 时的降级方案

| 场景 | 方案 |
| --- | --- |
| 24GB OOM | 切 Qwen2.5-VL 到 INT4-AWQ,或换 Qwen2.5-VL-3B |
| 16GB 卡 | 必须 INT4 + 不用 Flash Attn,batch_size=1 |
| 12GB 卡 | 用 Qwen2-VL-2B 或 Florence-2 替代 |

### 7.3 性能调优

- 加 `attn_implementation="flash_attention_2"`(需装 flash-attn)
- 入库时 batch caption(批量 4 张),提升 ~2x 速度
- 用 `torch.compile()` 包装 SigLIP forward
- Chroma 持久化路径用 SSD

## 8. 故障排查

### 8.1 常见错误

| 错误 | 原因 | 解决 |
| --- | --- | --- |
| `CUDA out of memory` | 多模型同时加载 | 顺序加载 + 用 `del model; torch.cuda.empty_cache()` |
| `bitsandbytes not compiled with CUDA` | bnb 版本与 CUDA 不匹配 | 装对应 cu121/cu118 的 wheel |
| `flash-attn install failed` | 缺 ninja / cuda-toolkit | 跳过 flash-attn 也能跑,只是慢一点 |
| `huggingface 下载 401` | 部分模型需登录 | `huggingface-cli login` 后重试 |
| `SAM2 build_sam2 找不到配置文件` | 缺 sam2 仓库的 configs/ | clone segment-anything-2 后把 configs 复制进项目 |
| Chroma 在 Linux 报 sqlite 错 | Chroma 自带 sqlite 版本旧 | `pip install pysqlite3-binary` 并在代码顶部替换 |

### 8.2 显存监控

```bash
# 持续监控
watch -n 1 nvidia-smi

# Python 内打印
import torch
print(f"alloc: {torch.cuda.memory_allocated()/1e9:.2f}GB")
print(f"reserve: {torch.cuda.memory_reserved()/1e9:.2f}GB")
```

### 8.3 跑通验证清单

完成 Phase 8 后逐项确认:

- [ ] `python scripts/download_models.py` 成功下载 4 个模型
- [ ] `SEGRAG_CONFIG=configs/gpu.yaml uvicorn segrag.main:app` 启动无错
- [ ] 上传 1 张图,DB 中 Region.caption 不再是 mock 模板而是 Qwen 生成
- [ ] Search 返回结果的 score 分布合理(不全是 0.99 或全是 0.01)
- [ ] QA 返回的 answer 包含合理引用,不编造
- [ ] `python scripts/run_eval.py` 输出三 strategy 对比表,hybrid_region > image_only

## 9. 安全与合规

- 所有模型权重均为开源(Apache 2.0 / MIT / Qwen License)
- 不向云端 API 发送任何数据(全本地推理)
- 模型输出不带个人信息,可放心保存
- 入库的图片均为公开数据集,无版权风险

## 10. 时间预算(Phase 8)

| 任务 | 工时 |
| --- | --- |
| 云端环境搭建(CUDA + venv + 装依赖) | 1-2 小时 |
| 下载所有模型权重 | 1-3 小时(网络) |
| 实现 4 个真实 adapter | 4-6 小时 |
| 调试 + OOM 处理 | 2-4 小时 |
| 全量入库 70 张图 + 跑评测 | 1-2 小时 |
| **合计** | **~10-15 小时(2-3 天)** |
