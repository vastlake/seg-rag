import numpy as np

from segrag.embedding.mock_embedder import MockTextEmbedder
from segrag.retrieval.hybrid_retriever import HybridRetriever


class TrackingStore:
    def __init__(self):
        self.collections = []

    def query(self, collection, vector, top_k, filters=None):
        self.collections.append(collection)
        return []


class ImageOnlyEmbedder:
    def embed_images(self, paths):
        return np.zeros((len(paths), 4), dtype=np.float32)


async def test_text_search_does_not_query_visual_collections():
    store = TrackingStore()
    retriever = HybridRetriever(
        store,
        MockTextEmbedder(),
        ImageOnlyEmbedder(),
        None,
        lexical_store=None,
        enable_visual_text_query=False,
    )
    assert await retriever.search("blue button") == []
    assert store.collections == ["image_text", "region_text"]
