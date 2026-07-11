"""Smoke probe: dump DB contents + run a search through factories+chroma."""
import asyncio
from segrag.core.config import get_settings
from segrag.db import init_engine, session_scope
from segrag.db.repositories import ImageRepository, RegionRepository


async def main():
    s = get_settings()
    init_engine(s.database_url)
    async with session_scope() as ses:
        ir = ImageRepository(ses)
        rr = RegionRepository(ses)
        images = await ir.list(limit=10)
        print(f"images: {len(images)}")
        for im in images:
            regs = await rr.list_for_image(im.id)
            cap = (im.caption or "")[:50] if hasattr(im, "caption") else ""
            print(f"  - id={im.id[:10]}  source={im.source}  tags={im.tags}  "
                  f"W={im.width} H={im.height}  regions={len(regs)}  caption={cap!r}")
            for r in regs[:5]:
                rcap = (r.caption or "")[:60]
                print(f"      region {r.id[:10]}  bbox={r.bbox}  caption={rcap!r}")

    # also try a search
    print("\n--- search through HybridRetriever ---")
    from segrag.retrieval.hybrid_retriever import HybridRetriever
    from segrag import factories
    from segrag.db import get_session_factory
    text_emb = factories.build_text_embedder(s)
    img_emb = factories.build_image_embedder(s)
    store = factories.build_vector_store(s)
    print(f"text_emb={type(text_emb).__name__}  image_emb={type(img_emb).__name__}  store={type(store).__name__}")

    retr = HybridRetriever(
        vector_store=store,
        text_embedder=text_emb,
        image_embedder=img_emb,
        db_session_factory=get_session_factory(),
    )
    res = await retr.search(query="yellow rectangle", top_k=5, strategy="hybrid_region")
    print(f"results: {len(res)}")
    for r in res[:5]:
        # Print whichever fields exist
        d = r.__dict__ if hasattr(r, "__dict__") else {}
        print(f"  - {d}")


if __name__ == "__main__":
    asyncio.run(main())
