"""Caption sanitization utilities.

Strips JSON remnants from caption strings so the frontend never shows raw
JSON to users, even when a model (or mock) accidentally embeds structured data
in the prose field.
"""

from __future__ import annotations

import json
import re


def sanitize_caption(text: str | None) -> str | None:
    """Remove trailing JSON blocks from a caption string.

    This is a defence-in-depth measure: captions should only contain natural
    language prose, but model-generated responses sometimes include structured
    JSON that the split logic (``_split_caption_and_json``) couldn't fully
    separate.  This function ensures the frontend never displays raw JSON.

    Parameters
    ----------
    text : str or None
        The raw caption string, possibly containing JSON artefacts.

    Returns
    -------
    str or None
        The cleaned caption with trailing JSON blocks removed.
    """
    if not text:
        return text

    cleaned = text.strip()
    while True:
        # Find the last '{' in the string.
        last_brace = cleaned.rfind("{")
        if last_brace == -1:
            break

        # Walk backward from the end to find the matching opening brace.
        depth = 0
        start_brace = -1
        for i in range(len(cleaned) - 1, -1, -1):
            ch = cleaned[i]
            if ch == "}":
                depth += 1
            elif ch == "{":
                depth -= 1
                if depth == 0:
                    start_brace = i
                    break

        if start_brace == -1:
            break

        candidate = cleaned[start_brace:]
        try:
            json.loads(candidate)
            # Valid JSON at the end — strip it.
            cleaned = cleaned[:start_brace].strip()
            continue
        except json.JSONDecodeError:
            # Check for inline JSON fragments delimited by spaces or newlines
            # (common when a model mixes prose and JSON inline).
            segment = cleaned[start_brace:]
            stripped = _strip_trailing_json_fragment(segment)
            if stripped != segment:
                cleaned = cleaned[:start_brace] + stripped
                cleaned = cleaned.strip()
                continue
            break

    return cleaned if cleaned else text.strip()


def _strip_trailing_json_fragment(segment: str) -> str:
    """Attempt to strip common JSON-like fragments from a mixed string.

    Handles cases like:
        ``some text {\"tags\": [\"a\"]} more text``
    where a JSON object appears in the middle of prose.
    """
    # Remove standalone { ... } blocks that look like JSON
    cleaned = re.sub(r"\{[^{}]*\"[^\"]*\"\s*:\s*[^{}]*\}", "", segment)
    return cleaned
