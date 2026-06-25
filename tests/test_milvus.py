"""Tests for Milvus 2.6 integration."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.stores.milvus import MilvusStore

def test_milvus_import():
    assert MilvusStore is not None

def test_milvus_init_defaults():
    store = MilvusStore()
    assert store.host == "localhost"
    assert store.port == "19530"
    assert store.alias == "default"

def test_milvus_init_custom():
    store = MilvusStore(host="milvus.example.com", port="19531", alias="prod")
    assert store.host == "milvus.example.com"
    assert store.port == "19531"
    assert store.alias == "prod"

def test_milvus_connect_no_driver():
    store = MilvusStore()
    with pytest.raises((ImportError, Exception)):
        store.connect()
