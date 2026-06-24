"""Custom exceptions used across Seg-RAG."""


class SegRAGError(Exception):
    """Base exception for all Seg-RAG errors."""


class ConfigError(SegRAGError):
    """Raised when configuration is invalid or missing."""


class IngestionError(SegRAGError):
    """Raised when image ingestion fails."""


class SegmentationError(SegRAGError):
    """Raised when segmentation fails."""


class CaptionError(SegRAGError):
    """Raised when caption generation fails."""


class EmbeddingError(SegRAGError):
    """Raised when embedding generation fails."""


class IndexError_(SegRAGError):
    """Raised when vector store operations fail."""


class RetrievalError(SegRAGError):
    """Raised when retrieval fails."""


class AnswerError(SegRAGError):
    """Raised when RAG answerer fails."""
