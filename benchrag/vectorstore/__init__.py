"""VectorStore package — strategy interface + local/cloud backends."""

from benchrag.vectorstore.base import (
    VectorStore,
    VectorStoreEntry,
    VectorStoreError,
    parse_vector_store_id,
)
from benchrag.vectorstore.local_qdrant import LocalQdrantStore
from benchrag.vectorstore.pinecone import PineconeError, PineconeStore
from benchrag.vectorstore.qdrant_cloud import QdrantCloudStore
from benchrag.vectorstore.registry import VectorStoreRegistry

__all__ = [
    "LocalQdrantStore",
    "PineconeError",
    "PineconeStore",
    "QdrantCloudStore",
    "VectorStore",
    "VectorStoreEntry",
    "VectorStoreError",
    "VectorStoreRegistry",
    "parse_vector_store_id",
]
