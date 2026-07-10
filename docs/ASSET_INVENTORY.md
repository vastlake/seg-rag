# Server Asset Inventory

**Scan:** 2026-07-11, remote server, read-only scan excluding model weights,
virtual environments, Git objects, Python caches and package internals.

## Seg-RAG-Owned Assets

| Location | Contents |
| --- | --- |
| `/root/autodl-tmp/seg-rag/data/db/segrag.sqlite3` | 1 image row, 8 region rows |
| `/root/autodl-tmp/seg-rag/data/images` | 1 original image |
| `/root/autodl-tmp/seg-rag/data/thumbnails` | 1 thumbnail |
| `/root/autodl-tmp/seg-rag/data/crops` | 8 region crops |
| `/root/autodl-tmp/seg-rag/data/masks` | 8 region masks |
| `/root/autodl-tmp/seg-rag/data/indexes/chroma/chroma.sqlite3` | production Chroma metadata |
| `/root/autodl-tmp/seg-rag/data/indexes/semantic_fts.sqlite3` | 1 image-text + 8 region-text rows |

The production original is:

```text
data/images/img_01KX646PTBA8JE523E9M7WEHE3.png
file_name: ???? 2026-07-10 214030.png
```

## Non-Production Project Data

- `/root/autodl-tmp/seg-rag/data-semantic-preview`: preview database; 0 images and 0 regions.
- `/root/autodl-tmp/seg-rag-dev/data-semantic-e2e`: test database; 0 images and 0 regions.
- `/root/autodl-tmp/seg-rag-dev/data`: test/temporary Chroma area; not the production asset library.

## Other Server Images

A broader `/root` scan found many PNG/GIF files under VS Code Server,
npm, Miniconda, Tk, Jupyter and other tool directories. Those are runtime
assets, icons or documentation images, not Seg-RAG assets. No additional
project-owned image collection or image-bearing SQLite database was found
outside the Seg-RAG production data directory.

## Definition of Complete Inventory

?All historical??? in the current system means all rows in the production
`images` table plus their `regions` and files under `data/images`. Files
sitting elsewhere on the server are not automatically part of the asset
library and must be intentionally ingested before they can be indexed.
