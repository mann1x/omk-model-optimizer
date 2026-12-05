"""bm-903: qad_export.stamp_imatrix_kv writes llama-quantize's quantize.imatrix.* KVs from a GGUF imatrix (CPU)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

LC = Path(os.environ.get("OMK_LLAMA_CPP", "/opt/llama.cpp"))
sys.path.insert(0, str(LC / "gguf-py"))
gguf = pytest.importorskip("gguf")
from omk_qad.qad_export import stamp_imatrix_kv  # noqa: E402


class FakeWriter:
    """Records the KVs a GGUFWriter would get."""

    def __init__(self):  # noqa: D107
        self.kv = {}

    def add_string(self, k, v):  # noqa: D102
        self.kv[k] = v

    def add_uint32(self, k, v):  # noqa: D102
        self.kv[k] = v


def _imatrix_gguf(path: Path, names, datasets, chunks):
    w = gguf.GGUFWriter(str(path), arch="imatrix")
    w.add_string("general.type", "imatrix")
    w.add_array("imatrix.datasets", datasets)
    w.add_uint32("imatrix.chunk_count", chunks)
    w.add_uint32("imatrix.chunk_size", 512)
    for n in names:
        w.add_tensor(f"{n}.in_sum2", np.ones(4, np.float32))
        w.add_tensor(f"{n}.counts", np.ones(1, np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_kv_from_gguf_imatrix(tmp_path):
    """A GGUF imatrix: file name, first dataset, the file's own entry count, chunks."""
    p = tmp_path / "imatrix_combined.gguf"
    _imatrix_gguf(p, ["blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.1.attn_q.weight"],
                  ["/data/x/calib_train.txt", "/data/y/agentic.jsonl"], 17895)
    w = FakeWriter()
    kv = stamp_imatrix_kv(w, {"path": str(p), "entries": {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}}, gguf)
    # entries_count counts the FILE's entries (as llama-quantize does), not the remapped record (split targets)
    assert kv == {"file": "imatrix_combined.gguf", "dataset": "calib_train.txt", "entries_count": 3,
                  "chunks_count": 17895}
    assert w.kv == {"quantize.imatrix.file": "imatrix_combined.gguf", "quantize.imatrix.dataset": "calib_train.txt",
                    "quantize.imatrix.entries_count": 3, "quantize.imatrix.chunks_count": 17895}


def test_kv_from_pt_record_and_none():
    """A .pt imatrix record gives the same KVs; no imatrix writes none."""
    w = FakeWriter()
    kv = stamp_imatrix_kv(w, {"path": "/r/imatrix.pt", "datasets": ["/c/mix.jsonl"], "chunk_count": 256,
                              "entries": {"x": 1, "y": 2}}, gguf)
    assert kv == {"file": "imatrix.pt", "dataset": "mix.jsonl", "entries_count": 2, "chunks_count": 256}
    assert stamp_imatrix_kv(FakeWriter(), None, gguf) is None
