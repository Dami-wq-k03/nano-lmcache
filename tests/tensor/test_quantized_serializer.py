import io
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from nano_lmcache.core.prefix_cache import ChunkedPrefixCache  # noqa: E402
from nano_lmcache.storage.disk import DiskKVCache  # noqa: E402
from nano_lmcache.storage.serializers import Serializer  # noqa: E402
from nano_lmcache.tensor.serializers import (  # noqa: E402
    QuantizedTensorSerializer,
    TensorSerializer,
)

pytestmark = pytest.mark.torch
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_round_trip(dtype, device):
    torch.manual_seed(0)
    original = torch.randn(3, 2, 2, 128, 16, device=device).to(dtype)
    original = original.transpose(-1, -2).requires_grad_()
    before = original.detach().clone()
    serializer = QuantizedTensorSerializer()
    assert isinstance(serializer, Serializer)

    restored = serializer.loads(serializer.dumps(original))

    assert restored.shape == original.shape
    assert restored.dtype == dtype
    assert restored.device.type == "cpu"
    assert not restored.requires_grad
    assert torch.equal(original, before)
    reference = before.cpu().float()
    error = (restored.float() - reference).abs()
    bound = reference.abs().amax(dim=-2, keepdim=True) / 254
    bound = bound + torch.finfo(dtype).eps * reference.abs() + 1e-6
    assert torch.all(error <= bound)
    assert error.norm() / reference.norm() < 0.015


@pytest.mark.parametrize("dtype", DTYPES)
def test_zero_vectors(dtype):
    original = torch.zeros(2, 2, 2, 4, 8, dtype=dtype)
    serializer = QuantizedTensorSerializer()
    for value in (0, 1):
        original[0, 0, 0, 0] = value
        assert torch.equal(serializer.loads(serializer.dumps(original)), original)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_payload_is_compact_and_preserves_shape(dtype):
    original = torch.ones(28, 2, 8, 16, 128, dtype=dtype)
    data = QuantizedTensorSerializer().dumps(original)
    payload = torch.load(io.BytesIO(data), weights_only=True)
    assert payload["values"].dtype == torch.int8
    assert payload["values"].shape == original.shape
    assert payload["scales"].dtype == torch.float32
    assert payload["scales"].shape == (*original.shape[:-2], 1, original.shape[-1])
    # Each group of 16 tokens occupies 16 INT8 bytes plus one FP32 scale.
    packed_bytes = payload["values"].nbytes + payload["scales"].nbytes
    assert packed_bytes == original.nbytes * 20 // 32
    assert packed_bytes <= len(data) < original.nbytes
    assert original.nbytes < len(TensorSerializer().dumps(original))


@pytest.mark.parametrize("value", ["not a tensor", torch.ones(2, dtype=torch.int64)])
def test_rejects_unsupported_values(value):
    with pytest.raises(TypeError):
        QuantizedTensorSerializer().dumps(value)


def test_restricted_loading():
    buffer = io.BytesIO()
    torch.save({"payload": print}, buffer)
    with pytest.raises(pickle.UnpicklingError):
        QuantizedTensorSerializer().loads(buffer.getvalue())


@pytest.mark.parametrize(
    "serializer", [TensorSerializer(), QuantizedTensorSerializer()]
)
def test_disk_prefix_round_trip(tmp_path, serializer):
    def open_cache():
        return ChunkedPrefixCache(
            chunk_size=16, namespace="test",
            storage=DiskKVCache(tmp_path, serializer=serializer),
        )

    shared = list(range(32))
    generator = torch.Generator().manual_seed(0)
    chunks = [torch.randn(2, 2, 2, 16, 8, generator=generator) for _ in range(2)]
    open_cache().store(shared + [50], chunks)
    match = open_cache().lookup(shared + [90])
    assert match.matched_tokens == len(shared)
    for restored, original in zip(match.values, chunks, strict=True):
        if isinstance(serializer, TensorSerializer):
            assert torch.equal(restored, original)
        else:
            error = (restored - original).abs()
            assert error.max() > 0
            half_step = original.abs().amax(dim=-2, keepdim=True) / 254
            assert torch.all(error <= half_step + 1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_qwen3_checkpoint_quantized_reuse(device):
    pytest.importorskip("transformers")
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    model = os.environ.get("NANO_LMCACHE_TEST_MODEL")
    if model is None:
        try:
            model = snapshot_download(
                "Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca",
                local_files_only=True,
            )
        except LocalEntryNotFoundError:
            pytest.skip("set NANO_LMCACHE_TEST_MODEL to local Qwen3-0.6B weights")

    script = Path(__file__).resolve().parents[2] / "benchmarks/bench_quantized_kv.py"
    output = subprocess.check_output([
        sys.executable, str(script), "--model", model, "--device", device,
        "--warmup", "0", "--repeats", "1",
    ], text=True)
    environment, *records = map(json.loads, output.splitlines())
    assert environment["device"] == device
    dtypes = [record["dtype"] for record in records]
    assert dtypes == ["torch.float16", "torch.bfloat16"]
    for record in records:
        chunk = record["tensor"]
        assert chunk["shape"] == [28, 2, 8, 16, 128]
        assert chunk["int8_bytes"] < chunk["raw_bytes"] < chunk["lossless_bytes"]
        assert 0 < chunk["relative_l2"] < 0.015

        report = record["model"]
        assert (report["prompt_tokens"], report["cached_tokens"]) == (267, 256)
        for field in ("K_error", "V_error"):
            assert report["B_lossless"][field] == {"max_abs": 0.0, "relative_l2": 0.0}
            assert 0 < report["C_int8"][field]["relative_l2"] < 0.015
        for reuse in (report["B_lossless"], report["C_int8"]):
            assert reuse["greedy_positions"] == 11
            # Allow low-precision variation across devices on this fixed prompt.
            assert reuse["logits_vs_A"]["relative_l2"] < 0.05
            assert 9 <= reuse["greedy_matches"] <= 11
            assert reuse["next_token_match"]
