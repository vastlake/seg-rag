# Tests

全部跑在 Mock 模式下（`configs/default.yaml`），零 GPU 依赖，确定性断言。

```bash
uv run pytest -q
```

## 测试文件

| 文件 | 测试数 | 对应 Phase | 测什么 |
|---|---|---|---|
| `test_phase0_smoke.py` | 5 | Phase 0 | ID 格式、路径布局、配置加载、`/health` 端点 |
| `test_repositories.py` | 10 | Phase 1 | Image/Region/QueryLog CRUD、去重、级联删除 |
| `test_pipeline.py` | 3 | Phase 2 | 完整入库管线（Mock 模式）、hash 去重、坏文件拒绝 |
| `test_segmentation.py` | 9 | Phase 3 | IoU 计算、面积过滤、NMS、max30 上限、crop/mask 保存 |
| `test_captioning.py` | 6 | Phase 4 | MockCaptioner 输出格式、确定性、损坏路径不崩 |
| `test_embedding.py` | 9 | Phase 4 | MockTextEmbedder/ImageEmbedder 维度、归一化、确定性 |
| `test_vector_store.py` | 3 | Phase 4 | Chroma upsert/query/delete、空集合 |
| `test_hybrid_retriever.py` | 6 | Phase 5 | 检索全链路、三种策略、top_k 截断、确定性 |
| `test_metrics.py` | 9 | Phase 7 | RRF、Recall@K、MRR、nDCG 计算 |
| `test_factories.py` | 5 | Phase 8 | 工厂缓存、strict 模式、非 strict fallback |
| `test_api_endpoints.py` | 12 | — | `/api/images`、`/api/search`、`/api/qa`、DELETE 级联 |
| `test_rag_answerer.py` | 7 | — | MockAnswerer 问答格式、citations、证据不足文案 |

## 共 84 个测试，~16s

## 测试按层次分类

```
HTTP 合约层    test_api_endpoints.py           (12 tests)
    ↓              ↓
业务逻辑层    test_hybrid_retriever.py          (6 tests)
    ↓              ↓
适配器层    test_captioning.py / embedding.py  (15 tests)
    ↓              ↓
数据层      test_repositories.py / pipeline.py (13 tests)
    ↓              ↓
算法层      test_segmentation.py / metrics.py  (18 tests)
    ↓              ↓
基础层      test_phase0_smoke.py / factories /  (13 tests)
              vector_store.py / answerer.py
```

## 为什么 Mock 模式下测不了的东西不需要担心

- **SAM2 分割质量**：需要 GPU，靠 A800 手动验证
- **Qwen 看图理解**：需要 GPU，Mock answerer 测答复合约就够了
- **SigLIP/BGE-M3 语义质量**：需要 GPU，Mock embedder 测维度/归一化/确定性就够了

Mock 适配器的设计目的就是把"算法正确性"和"模型推理质量"解耦——前者本地秒测，后者远端验一次就够。

## 写新测试的约定

1. 用 Mock 适配器，不引入真实模型
2. 用 `tmp_path` 做隔离，不污染本地数据
3. 确定性断言优先（`==`、`np.array_equal`），少用模糊匹配
4. 需要 DB/Chroma 的测试参考 `test_pipeline.py` 的 `pipeline_env` fixture 模式
