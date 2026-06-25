"""Tests for HPC-ColPali embedding encoder."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.embeddings.colpali import ColPaliEncoder


def test_colpali_import():
    assert ColPaliEncoder is not None


def test_colpali_init_defaults():
    encoder = ColPaliEncoder()
    assert encoder.model_name == "vidore/colpali-v1.2"
    assert encoder.device == "cpu"
    assert encoder.batch_size == 4
    assert encoder._model is None
    assert encoder._processor is None


def test_colpali_init_custom():
    encoder = ColPaliEncoder(
        model_name="vidore/colpali-v1.1",
        device="cuda",
        batch_size=8,
    )
    assert encoder.model_name == "vidore/colpali-v1.1"
    assert encoder.device == "cuda"
    assert encoder.batch_size == 8


def test_colpali_lazy_init_fails_without_deps():
    encoder = ColPaliEncoder()
    import sys
    # Simulate missing colpali by checking ImportError is raised
    with pytest.raises(ImportError, match="colpali not installed"):
        encoder._lazy_init()


def test_encode_page_fails_without_deps():
    encoder = ColPaliEncoder()
    with pytest.raises(ImportError):
        encoder.encode_page("nonexistent.png")


def test_encode_pages_fails_without_deps():
    encoder = ColPaliEncoder()
    with pytest.raises(ImportError):
        encoder.encode_pages(["nonexistent.png"])


def test_encode_mixed_precision_fails_without_deps():
    encoder = ColPaliEncoder()
    with pytest.raises(ImportError):
        encoder.encode_with_mixed_precision(["nonexistent.png"])
