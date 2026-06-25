"""Milvus 2.6 vector store integration."""

import os
from typing import Optional


class MilvusStore:
    """Milvus vector store client for embedding storage and ANN search."""
    
    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[str] = None,
        alias: str = "default",
    ):
        self.host = host or os.getenv("MILVUS_HOST", "localhost")
        self.port = port or os.getenv("MILVUS_PORT", "19530")
        self.alias = alias
        self._connected = False
    
    def connect(self):
        if self._connected:
            return
        try:
            from pymilvus import connections
            connections.connect(
                alias=self.alias,
                host=self.host,
                port=self.port,
            )
            self._connected = True
        except ImportError:
            raise ImportError(
                "pymilvus not installed. Run: pip install pymilvus>=2.6"
            )
    
    def disconnect(self):
        if self._connected:
            try:
                from pymilvus import connections
                connections.disconnect(self.alias)
            except ImportError:
                pass
            self._connected = False
    
    def create_collection(
        self,
        name: str,
        dimension: int = 768,
        metric_type: str = "IP",
    ):
        """Create a collection with auto-detected dimension."""
        self.connect()
        from pymilvus import Collection, CollectionSchema, FieldSchema, DataType
        
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dimension),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=1024),
        ]
        schema = CollectionSchema(fields)
        collection = Collection(name=name, schema=schema)
        collection.create_index(
            field_name="embedding",
            index_params={
                "metric_type": metric_type,
                "index_type": "IVF_FLAT",
                "params": {"nlist": 1024},
            }
        )
        return collection
    
    def insert(self, collection_name: str, embeddings: list, texts: list[str], sources: Optional[list[str]] = None):
        """Insert embeddings into collection."""
        self.connect()
        from pymilvus import Collection
        
        collection = Collection(name=collection_name)
        entities = [
            embeddings,
            texts,
            sources or [""] * len(texts),
        ]
        collection.insert(entities)
        collection.flush()
    
    def search(self, collection_name: str, query_vector: list, top_k: int = 10) -> list[dict]:
        """ANN search in Milvus collection."""
        self.connect()
        from pymilvus import Collection
        
        collection = Collection(name=collection_name)
        collection.load()
        results = collection.search(
            data=[query_vector],
            anns_field="embedding",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=top_k,
            output_fields=["text", "source"],
        )
        hits = []
        for result in results[0]:
            hits.append({
                "id": result.id,
                "score": result.score,
                "text": result.entity.get("text"),
                "source": result.entity.get("source"),
            })
        return hits
