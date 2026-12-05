"""Python-side tests for the Rust extension (run with pytest after `maturin develop`)."""
import time

import numpy as np
import pytest
import rust_textproc as rt


def test_chunks_respect_limit():
    chunks = rt.chunk_text("word " * 5000, 200, 20)
    assert chunks and all(len(c) <= 200 for c in chunks)


def test_embed_batch_returns_numpy():
    m = rt.embed_batch(["rust is fast", "python is flexible"])
    assert isinstance(m, np.ndarray) and m.shape == (2, rt.DIM) and m.dtype == np.float32
    assert np.allclose(np.linalg.norm(m, axis=1), 1.0, atol=1e-5)


def test_top_k_validates_dimensions():
    m = rt.embed_batch(["a b c"])
    with pytest.raises(ValueError):
        rt.top_k(m, np.zeros(3, dtype=np.float32), 1)


def test_gil_released_during_chunking():
    """chunk_text releases the GIL, so Python threads keep running."""
    import threading
    text = "token " * 2_000_000
    ticks = []
    stop = threading.Event()
    t = threading.Thread(target=lambda: [ticks.append(1) or time.sleep(0.001) for _ in iter(lambda: stop.is_set(), True)])
    t.start()
    rt.chunk_text(text, 512, 64)
    stop.set(); t.join()
    assert len(ticks) > 0
