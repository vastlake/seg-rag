"""Seg-RAG: Segmentation-augmented multimodal semantic asset library."""

# Linux Chroma compatibility shim. ChromaDB requires sqlite >= 3.35, but most
# Linux distros ship 3.31. Swap in pysqlite3 if available; harmless on macOS.
try:
    __import__("pysqlite3")
    import sys

    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

__version__ = "0.1.0"
