"""Text chunking."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_harness_service.core.exceptions import ConfigurationError


def chunk_text(text: str, *, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split into chunks of at most chunk_size characters; blank chunks are dropped."""
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ConfigurationError("chunk_overlap must be smaller than a positive chunk_size")
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [chunk for chunk in splitter.split_text(text) if chunk.strip()]
