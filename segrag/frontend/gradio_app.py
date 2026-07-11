"""Gradio frontend with 5 tabs: Upload / Gallery / Search / QA / Eval.

The frontend is a thin client over the FastAPI backend (``api_client.py``).
Make sure the backend is running at ``$SEGRAG_API_BASE`` (default
``http://localhost:8000``) before launching this app.

Run:
    python -m segrag.frontend.gradio_app
"""

from __future__ import annotations

import io
import os
from typing import Any

import gradio as gr
import httpx
from PIL import Image, ImageDraw, ImageFont

from segrag.core.config import get_settings
from segrag.core.logging import get_logger, setup_logging
from segrag.frontend import api_client

PHASE_NOT_READY = "🛠️ This tab is not yet wired up. It will be implemented in a later phase."


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _err(e: Exception) -> str:
    if isinstance(e, httpx.HTTPStatusError):
        try:
            detail = e.response.json().get("detail", e.response.text)
        except Exception:
            detail = e.response.text
        return f"HTTP {e.response.status_code}: {detail}"
    return f"{type(e).__name__}: {e}"


def _fetch_image(url: str | None) -> Image.Image | None:
    if not url:
        return None
    try:
        with httpx.Client(timeout=30.0) as c:
            r = c.get(url)
            r.raise_for_status()
            return Image.open(io.BytesIO(r.content)).convert("RGB")
    except Exception:
        return None


def _draw_overlay(
    base: Image.Image,
    regions: list[dict[str, Any]],
    *,
    highlight_id: str | None = None,
) -> Image.Image:
    """Draw bbox + region IDs over the original image."""
    img = base.copy()
    draw = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for r in regions:
        bbox = r.get("bbox") or []
        if len(bbox) != 4:
            continue
        x, y, w, h = bbox
        is_hi = highlight_id is not None and r.get("region_id") == highlight_id
        outline = (255, 64, 64, 255) if is_hi else (64, 192, 255, 200)
        fill = (255, 64, 64, 60) if is_hi else (64, 192, 255, 25)
        draw.rectangle([x, y, x + w, y + h], outline=outline, width=4 if is_hi else 2, fill=fill)
        label = r.get("region_id", "")[:12]
        if font is not None:
            draw.text((x + 4, y + 4), label, fill=(255, 255, 255, 230), font=font)
    return img


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
def _upload_tab() -> None:
    gr.Markdown("## 📤 Upload")
    gr.Markdown(
        "Drag & drop images here. Each file is hashed, deduped, and ingested "
        "synchronously through the pipeline (segmenter → captioner → embedder → vector store)."
    )
    files = gr.File(
        label="Images",
        file_count="multiple",
        type="filepath",
    )
    with gr.Row():
        source = gr.Textbox(label="Source", placeholder="course_material", scale=2)
        tags = gr.Textbox(label="User tags (comma-separated)", placeholder="AI, PPT", scale=3)
    submit = gr.Button("Start ingestion", variant="primary")
    output = gr.JSON(label="Ingestion result")

    def _run(file_paths, src, t):
        if not file_paths:
            return {"error": "no files selected"}
        try:
            return api_client.upload_files(file_paths, source=src or None, user_tags=t or None)
        except Exception as e:
            return {"error": _err(e)}

    submit.click(_run, inputs=[files, source, tags], outputs=output)


def _gallery_tab() -> None:
    gr.Markdown("## 🖼️ Gallery")
    gr.Markdown("Click *Refresh* to reload, then pick an image to inspect its regions.")

    refresh = gr.Button("Refresh")
    state = gr.State({"items": []})

    with gr.Row():
        gallery = gr.Gallery(
            label="Images",
            columns=4,
            height=380,
            allow_preview=False,
            show_label=False,
        )
    image_dropdown = gr.Dropdown(label="Select image", choices=[], interactive=True)
    with gr.Row():
        with gr.Column(scale=10):
            pass
        with gr.Column(scale=1, min_width=80):
            delete_btn = gr.Button("Delete", variant="stop", size="sm")

    with gr.Row():
        with gr.Column(scale=3):
            overlay = gr.Image(label="Original + region overlay", type="pil", height=460)
        with gr.Column(scale=2):
            caption_md = gr.Markdown("_No image selected._")
            region_table = gr.Dataframe(
                headers=["region_id", "bbox", "area_ratio", "caption", "tags"],
                label="Regions",
                interactive=False,
                wrap=True,
            )

    region_dropdown = gr.Dropdown(label="Highlight region", choices=[], interactive=True)
    region_crop = gr.Image(label="Region crop", type="pil", height=240)

    def _refresh():
        try:
            data = api_client.list_images(limit=200)
        except Exception as e:
            return [], gr.update(choices=[], value=None), {"items": []}, f"Error: {_err(e)}"
        items = data.get("items", [])
        gallery_rows = [
            (api_client.assets_url(i["thumbnail_url"]), f"{i['file_name']}\n[{i['status']}]")
            for i in items
            if i.get("thumbnail_url")
        ]
        choices = [(f"{i['file_name']} ({i['image_id']})", i["image_id"]) for i in items]
        msg = f"Loaded {len(items)} images."
        return gallery_rows, gr.update(choices=choices, value=(choices[0][1] if choices else None)), {"items": items}, msg

    msg = gr.Markdown()
    refresh.click(_refresh, outputs=[gallery, image_dropdown, state, msg])

    def _delete_image(image_id):
        if not image_id:
            return None, "_No image selected._", [], gr.update(choices=[], value=None), None, "No image selected to delete."
        try:
            result = api_client.delete_image(image_id)
            count = result.get("region_count", 0)
            info = f"Deleted image {image_id} + {count} regions."
        except Exception as e:
            info = f"Delete failed: {_err(e)}"
        # Refresh gallery after delete
        gal, dd, st, _ = _refresh()
        return gal, dd, st, None, "_Deleted._", [], gr.update(choices=[], value=None), None, info

    delete_btn.click(
        _delete_image,
        inputs=[image_dropdown],
        outputs=[gallery, image_dropdown, state, overlay, caption_md, region_table, region_dropdown, region_crop, msg],
    )

    def _select_image(image_id, st):
        if not image_id:
            return None, "_No image selected._", [], gr.update(choices=[], value=None), None
        try:
            detail = api_client.get_image(image_id)
        except Exception as e:
            return None, f"Error: {_err(e)}", [], gr.update(choices=[], value=None), None

        regions = detail.get("regions", [])
        original = _fetch_image(api_client.assets_url(detail.get("image_url")))
        if original is None:
            overlay_img = None
        else:
            overlay_img = _draw_overlay(original, regions)

        caption = detail.get("global_caption") or "_(no caption)_"
        meta = (
            f"**{detail.get('file_name')}**  ·  {detail.get('width')}x{detail.get('height')}  ·  "
            f"status: `{detail.get('status')}`  ·  regions: {len(regions)}\n\n"
            f"**Caption**: {caption}"
        )
        rows = [
            [
                r.get("region_id"),
                str(r.get("bbox")),
                round(float(r.get("area_ratio") or 0.0), 4),
                r.get("caption") or "",
                ", ".join(r.get("tags") or []),
            ]
            for r in regions
        ]
        choices = [(f"{r['region_id']} ({r.get('caption') or ''})"[:80], r["region_id"]) for r in regions]
        return overlay_img, meta, rows, gr.update(choices=choices, value=None), None

    image_dropdown.change(
        _select_image,
        inputs=[image_dropdown, state],
        outputs=[overlay, caption_md, region_table, region_dropdown, region_crop],
    )

    def _highlight(region_id, image_id):
        if not image_id:
            return None, None
        try:
            detail = api_client.get_image(image_id)
        except Exception:
            return None, None
        regions = detail.get("regions", [])
        original = _fetch_image(api_client.assets_url(detail.get("image_url")))
        overlay_img = _draw_overlay(original, regions, highlight_id=region_id) if original else None
        crop_img = None
        if region_id:
            for r in regions:
                if r.get("region_id") == region_id:
                    crop_img = _fetch_image(api_client.assets_url(r.get("crop_url")))
                    break
        return overlay_img, crop_img

    region_dropdown.change(
        _highlight,
        inputs=[region_dropdown, image_dropdown],
        outputs=[overlay, region_crop],
    )


def _search_tab() -> None:
    gr.Markdown("## 🔍 Search")
    gr.Markdown(
        "Run hybrid (image + region + caption) retrieval. Switch *strategy* to compare "
        "against the `image_only` and `region_only` baselines."
    )
    with gr.Row():
        query = gr.Textbox(label="Query", placeholder="蓝色科技风背景", scale=4)
        strategy = gr.Radio(
            choices=["image_only", "region_only", "hybrid_region"],
            value="hybrid_region",
            label="Strategy",
            scale=2,
        )
    with gr.Row():
        top_k = gr.Slider(1, 30, value=10, step=1, label="top_k")
        submit = gr.Button("Search", variant="primary")
    out_md = gr.Markdown()
    out_gallery = gr.Gallery(label="Results", columns=4, height=420, allow_preview=True)
    out_table = gr.Dataframe(
        headers=["rank", "image_id", "region_id", "score", "caption", "reason"],
        label="Detail",
        interactive=False,
        wrap=True,
    )

    def _run(q, strat, k):
        if not q:
            return "_Empty query._", [], []
        try:
            data = api_client.search(q, top_k=int(k), strategy=strat)
        except Exception as e:
            return f"Error: {_err(e)}", [], []
        results = data.get("results", [])
        gallery_items = []
        rows = []
        for i, r in enumerate(results, start=1):
            url = r.get("crop_url") or r.get("image_url") or r.get("thumbnail_url")
            label = f"{i}. {r.get('caption') or r.get('image_id')} (score={r.get('score'):.3f})"
            gallery_items.append((api_client.assets_url(url), label))
            rows.append(
                [
                    i,
                    r.get("image_id"),
                    r.get("region_id"),
                    round(float(r.get("score") or 0.0), 4),
                    r.get("caption") or "",
                    r.get("reason") or "",
                ]
            )
        msg = f"**{len(results)} results** for `{q}` · strategy=`{strat}` · top_k={int(k)}"
        return msg, gallery_items, rows

    submit.click(_run, inputs=[query, strategy, top_k], outputs=[out_md, out_gallery, out_table])



def _image_search_tab() -> None:
    gr.Markdown("## xxx xxx")
    gr.Markdown("xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx")
    with gr.Row():
        reference = gr.File(label="Reference image", type="filepath", file_count="single", scale=4)
        mode = gr.Radio(
            choices=["image", "region", "hybrid"],
            value="hybrid",
            label="Search mode",
            scale=2,
        )
    top_k = gr.Slider(1, 30, value=10, step=1, label="top_k")
    submit = gr.Button("Find similar assets", variant="primary")
    out_md = gr.Markdown()
    out_gallery = gr.Gallery(label="Visual matches", columns=4, height=420, allow_preview=True)
    out_table = gr.Dataframe(
        headers=["rank", "match_type", "image_id", "region_id", "score", "caption", "reason"],
        label="Match details",
        interactive=False,
        wrap=True,
    )

    def _run(file_path, selected_mode, k):
        if not file_path:
            return "_Select a reference image first._", [], []
        try:
            data = api_client.search_by_image(file_path, top_k=int(k), mode=selected_mode)
        except Exception as exc:
            return f"Error: {_err(exc)}", [], []
        results = data.get("results", [])
        gallery_items = []
        rows = []
        for rank, result in enumerate(results, start=1):
            url = result.get("crop_url") or result.get("image_url") or result.get("thumbnail_url")
            label = (
                f"{rank}. {result.get('match_type', 'visual')} x "
                f"{result.get('caption') or result.get('image_id')} "
                f"(score={float(result.get('score') or 0):.3f})"
            )
            if url:
                gallery_items.append((api_client.assets_url(url), label))
            rows.append([
                rank,
                result.get("match_type", ""),
                result.get("image_id"),
                result.get("region_id"),
                round(float(result.get("score") or 0.0), 4),
                result.get("caption") or "",
                result.get("reason") or "",
            ])
        message = f"**{len(results)} visual matches** x mode=`{selected_mode}` x top_k={int(k)}"
        return message, gallery_items, rows

    submit.click(_run, inputs=[reference, mode, top_k], outputs=[out_md, out_gallery, out_table])


def _qa_tab() -> None:
    gr.Markdown("## 💬 QA")
    gr.Markdown("Ask a question about the asset library. Answers must cite region evidence.")
    with gr.Row():
        question = gr.Textbox(label="Question", placeholder="这张图里哪些区域适合用作图标素材x", scale=4)
        image_id = gr.Textbox(label="Restrict to image_id (optional)", scale=2)
    top_k = gr.Slider(1, 15, value=5, step=1, label="top_k evidence")
    submit = gr.Button("Ask", variant="primary")
    answer_md = gr.Markdown()
    citations_table = gr.Dataframe(
        headers=["image_id", "region_id", "bbox", "caption", "reason"],
        label="Citations",
        interactive=False,
        wrap=True,
    )
    citation_gallery = gr.Gallery(label="Cited regions", columns=4, height=240)

    def _run(q, img_id, k):
        if not q:
            return "_Empty question._", [], []
        try:
            data = api_client.qa(q, image_id=img_id or None, top_k=int(k))
        except Exception as e:
            return f"Error: {_err(e)}", [], []
        answer = data.get("answer") or "_(no answer)_"
        citations = data.get("citations", [])
        rows = [
            [
                c.get("image_id"),
                c.get("region_id"),
                str(c.get("bbox")),
                c.get("caption") or "",
                c.get("reason") or "",
            ]
            for c in citations
        ]
        gallery = [
            (api_client.assets_url(c.get("crop_url") or c.get("image_url")), c.get("region_id") or "")
            for c in citations
            if c.get("crop_url") or c.get("image_url")
        ]
        return f"**Answer**: {answer}", rows, gallery

    submit.click(_run, inputs=[question, image_id, top_k], outputs=[answer_md, citations_table, citation_gallery])


def _eval_tab() -> None:
    gr.Markdown("## 📊 Eval")
    gr.Markdown(
        "Run benchmark from the CLI:\n\n"
        "```bash\n"
        "python scripts/run_eval.py --query-file data/eval/queries.jsonl\n"
        "```\n\n"
        "Reports land in `data/eval/report_{timestamp}.md` and compare "
        "`image_only`, `region_only`, and `hybrid_region` strategies."
    )


def build_ui() -> gr.Blocks:
    settings = get_settings()
    with gr.Blocks(title="Seg-RAG", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            f"# Seg-RAG · 多模态语义素材库\n"
            f"**Config**: `{settings.config_path}` · "
            f"**Models**: segmenter=`{settings.models.segmenter}`, "
            f"captioner=`{settings.models.captioner}`, "
            f"answerer=`{settings.models.answerer}`"
        )
        with gr.Tabs():
            with gr.Tab("Upload"):
                _upload_tab()
            with gr.Tab("Gallery"):
                _gallery_tab()
            with gr.Tab("Search"):
                _search_tab()
            with gr.Tab("Image Search"):
                _image_search_tab()
            with gr.Tab("QA"):
                _qa_tab()
            with gr.Tab("Eval"):
                _eval_tab()
    return demo


def main() -> None:
    setup_logging()
    log = get_logger("segrag.frontend")
    host = os.getenv("GRADIO_HOST", "0.0.0.0")
    port = int(os.getenv("GRADIO_PORT", "7860"))
    log.info("gradio.startup", host=host, port=port, api_base=api_client.api_base())
    demo = build_ui()
    demo.launch(server_name=host, server_port=port, show_error=True)


if __name__ == "__main__":
    main()
