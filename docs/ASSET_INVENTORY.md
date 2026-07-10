# Server Asset Inventory

**Latest scan:** 2026-07-11, remote server. Model weights, virtual
environments, Git objects and package caches were excluded from the
project-asset classification.

## Production Seg-RAG Store

| Location | Current contents |
| --- | --- |
| `/root/autodl-tmp/seg-rag/data/db/segrag.sqlite3` | 1 image row, 8 region rows |
| `/root/autodl-tmp/seg-rag/data/images` | 1 original image |
| `/root/autodl-tmp/seg-rag/data/thumbnails` | 1 thumbnail |
| `/root/autodl-tmp/seg-rag/data/crops` | 8 region crops |
| `/root/autodl-tmp/seg-rag/data/masks` | 8 region masks |
| `/root/autodl-tmp/seg-rag/data/indexes/chroma/chroma.sqlite3` | Chroma metadata |
| `/root/autodl-tmp/seg-rag/data/indexes/semantic_fts.sqlite3` | 1 image-text + 8 region-text rows |

Current production original:

```text
data/images/img_01KX646PTBA8JE523E9M7WEHE3.png
file_name: ???? 2026-07-10 214030.png
```

## Historical Gradio Cache

`/tmp/gradio` is a real historical upload source, not a system icon
directory. The scan found:

- 267 image files across 264 cache directories.
- 263 unique SHA-256 contents; 4 files are duplicate-content pairs.
- Approximately 41MB of image data, from 2026-06-22 through 2026-07-10.
- Named examples include `????.jpg`, `???.jpg`,
  `???,???.png`, `??,??.png`, `????-Spring.jpg` and many
  hashed `image.webp` uploads.
- One cache file is already present in the production database: the
  current Tom and Jerry demo image. The remaining 262 unique contents are
  historical import candidates.

These files were previously left in Gradio's temporary upload cache and
were not represented in `images`. They must be imported intentionally;
merely scanning `data/images` cannot find them.

## Other Server Images and Databases

A global `/root` scan found many PNG/GIF files under VS Code Server, npm,
Miniconda, Tk, Jupyter and other tool directories. They are runtime icons,
examples or documentation assets and are not import candidates. No other
image-bearing project database was found.

The other project SQLite files are empty test/preview databases:

- `/root/autodl-tmp/seg-rag/data-semantic-preview/db/segrag.sqlite3`: 0 images.
- `/root/autodl-tmp/seg-rag-dev/data-semantic-e2e/db/segrag.sqlite3`: 0 images.

## Import Definition

The historical import scope is `/tmp/gradio` image files, deduplicated by
file hash against the production database. System/tool images remain
outside the???. Imported files are copied into `data/images` by the
normal ingestion pipeline; the Gradio cache is not moved or deleted.
