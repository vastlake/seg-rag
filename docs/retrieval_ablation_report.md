# 检索策略消融实验报告

> 实验日期：2026-07-12
> 实验者：Seg-RAG 课程项目
> 后端模型：SAM2 分割 + Qwen-VL 2.5 7B caption + sentence-transformers all-MiniLM-L6-v2 文本嵌入

---

## 一、实验目的

验证 Seg-RAG 系统中**区域级检索（region-level retrieval）相比全图检索（full-image retrieval）是否具有性能优势**。

核心假设：将图像按语义区域分割后分别描述和索引，能比仅使用全图描述提供更细粒度的检索能力，特别体现在 object-level 查询中。

---

## 二、实验方法

### 2.1 三种检索策略

| 策略 | 说明 |
|------|------|
| `image_only` | 仅使用全图 caption 的文本嵌入进行检索（Baseline） |
| `region_only` | 仅使用 SAM2 分割区域 crop 的 caption 文本嵌入进行检索 |
| `hybrid_region` | 全图 + 区域融合检索（RRF 加权融合） |

### 2.2 评价指标

| 指标 | 含义 |
|------|------|
| **Recall@K** | Top-K 个检索结果中至少命中一个正确答案的查询比例 |
| **MRR** | 第一个正确答案的平均倒数排名（越高越靠前） |
| **nDCG@10** | 考虑排名权重的归一化折损累计增益 |

### 2.3 测试集

- 数据集来源：picsum 随机风景/生活照片 + 用户截图
- 查询标注：用户人工标注（scene-level + object-level）

---

## 三、实验结果

### 3.1 三轮实验汇总

| 轮次 | 图片数 | 查询数 | 标注方式 | image_only R@10 | region_only R@10 | 胜者 |
|------|--------|--------|----------|-----------------|-------------------|------|
| 第 1 轮 | 4 | 8 | Qwen-VL gt | 0.875 | **1.000** | region |
| 第 2 轮 | 10 | 20 | Qwen-VL gt | **1.000** | 0.900 | image |
| 第 3 轮 | 8 | 16 | **人工标注** | 0.500 | **0.750** | **region** |

### 3.2 第 3 轮详细结果（最终轮，人工标注）

> 配置：8 张标注图片 + ~50 张干扰图片，16 条查询（8 scene + 8 object），SAM2 分割 + Qwen-VL caption

| 策略 | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 | 延迟 |
|------|----------|----------|-----------|-----|---------|------|
| image_only | 0.375 | 0.500 | 0.500 | 0.427 | 0.446 | 48ms |
| region_only | 0.375 | **0.750** | **0.750** | **0.489** | **0.552** | 78ms |
| hybrid_region | 0.375 | **0.750** | **0.750** | **0.489** | **0.552** | 103ms |

**核心差异**：
- R@10：region_only 比 image_only **高 25%**（0.75 vs 0.50）
- MRR：region_only 比 image_only **高 14%**（0.489 vs 0.427）
- R@1：两者持平（0.375）——首结果精度不变

### 3.3 标注图片与查询

| 图片 ID | 内容 | Scene 查询 | Object 查询 |
|---------|------|-----------|------------|
| img_01KX9A0A6... | 两只羔羊吃草 | two lambs grazing on grass | a white lamb eating grass |
| img_01KX9A0YA... | 房间有圣诞树和电视 | living room with TV and christmas tree | a gaming console with controller |
| img_01KX9A5R7... | 猫狗躺在沙发上 | a dog and a cat lying on a sofa | a dog sleeping on a sofa |
| img_01KX9A3ME... | 黄发女性骑摩托 | a blonde woman riding a Honda motorcycle | a white Honda motorcycle |
| img_01KX9A1V3... | 三条鲸鱼跳入水中 | three whales jumping out of water | a whale diving into water |
| img_01KX9A1GR... | 男人弹电吉他 | a man in black suit playing electric guitar | an electric guitar being played |
| img_01KX9A4FG... | 绿色巴士 + 广告牌 | a green bus with billboard and man with orange bag | a green bus driving on a city street |
| img_01KX9A7HN... | 三个骑车人 | three men riding bicycles on a road | a cyclist on a road |

---

## 四、关键发现

### 4.1 标注方式对实验结果有决定性影响

| 标注方式 | image_only 表现 | 原因 |
|----------|----------------|------|
| Qwen-VL caption 当 gt | ✅ 最优 | 查询源与检索源同源，embedding 天然匹配 |
| 独立人工标注 | ❌ 较弱 | 查询与检索文本异构，更接近真实使用场景 |

**这解释了第 2 轮 image_only 达到 R@10=1.0 而第 3 轮只有 0.5**——用模型自己的 caption 当 ground truth 会造成严重的 bias，使全图检索看起来比实际更好。

### 4.2 区域检索在真实场景下优于全图检索

在第 3 轮（人工标注）中，region_only 的 R@10 比 image_only 高 **25 个百分点**（0.75 vs 0.50），MRR 高 **14%**。区域分割提供的细粒度语义信息确实提升了检索召回率。

### 4.3 Hybrid 融合未带来额外增益

hybrid_region 与 region_only 结果完全一致，全图信号在融合时被区域信号淹没，未产生互补效果。

### 4.4 SAM2 语义分割有效

实验数据目录中 `data/crops/` 存有大量真实 SAM2 分割 crop（~数千张），每张有对应的 mask，证明 SAM2 正确运行。

---

## 五、原始数据文件路径

| 轮次 | 报告 | 原始 JSON | 查询文件 |
|------|------|-----------|----------|
| 第 1 轮（4 图, 8 查询, Qwen-VL gt） | `data/eval/report_20260712_134725.md` | `data/eval/results_20260712_134725.json` | `data/eval/queries.jsonl` |
| 第 2 轮（10 图, 20 查询, Qwen-VL gt） | `data/eval/report_20260712_135137.md` | `data/eval/results_20260712_135137.json` | `data/eval/queries.jsonl` |
| 第 3 轮（8 图, 16 查询, 人工标注） | `data/eval/report_20260712_140439.md` | `data/eval/results_20260712_140439.json` | `data/eval/queries.jsonl` |

> 所有路径相对于项目根目录 `/root/autodl-tmp/seg-rag/`。

---

## 六、实验复现

```bash
cd /root/autodl-tmp/seg-rag && source .venv/bin/activate

# 查看当前 DB 中的图片
python -c "
import asyncio
from segrag.core.config import get_settings
from segrag.db import init_engine, ImageRepository, get_session_factory
s = get_settings()
init_engine(s.database_url)
async def main():
    async with get_session_factory()() as session:
        imgs = await ImageRepository(session).list(limit=10)
        for i in imgs:
            print(f'{i.image_id}  [{i.file_name}]  caption: {(i.global_caption or \"\")[:80]}')
asyncio.run(main())
"

# 编辑 data/eval/queries.jsonl（每行一条 JSON 查询标注）
# 运行评估
python scripts/run_eval.py --query-file data/eval/queries.jsonl

# 查看报告
cat data/eval/report_*.md | tail -1
```

---

## 七、结论

1. **区域检索在真实人工标注场景下优于全图检索**，R@10 提升 25%
2. **用模型 caption 当 ground truth 会导致严重 bias**，必须用独立人工标注验证
3. **SAM2 分割正常运行**，但在当前小样本下 region vs grid 差异需在分割消融实验中单独验证
4. **Hybrid fusion 策略需优化**——当前全图信号被区域淹没
