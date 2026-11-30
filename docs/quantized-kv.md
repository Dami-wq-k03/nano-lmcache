# Qwen3-0.6B with INT8 prefix KV on disk

On a 267-token transit-plan prompt, Qwen3-0.6B reused 256 tokens from disk
and computed the remaining 11. With INT8 prefix KV, the model chose the same
next token as full recomputation at 11 of 11 suffix positions in FP16 and
10 of 11 in BF16. Both matched at the final prompt position.

## Serialization of one Qwen3-0.6B KV chunk

For each dtype, the benchmark takes the first complete KV chunk from the
model's shared prefix (token positions 0–15). Its shape is
`[28, 2, 8, 16, 128]`: 28 layers, keys and values, 8 KV heads, 16 tokens
and 128 channels per head. The measurements below cover that one chunk.

For both dtypes the raw tensor occupied **1,835,008 bytes**. Lossless
serialization produced **1,836,188 bytes** and INT8 serialization produced
**1,148,376 bytes**, including FP32 scales and the PyTorch container.
The raw-to-INT8 ratio was **1.598×**, a **37.4%** reduction from raw bytes.
Every 16 values along the token axis share one 4-byte scale.

| Original dtype | INT8 encode (ms) | INT8 decode (ms) | Max abs KV error | KV relative L2 error |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 1.843 | 0.605 | 1.5 | 0.367% |
| BF16 | 1.626 | 0.654 | 2.0 | 0.410% |

Times are medians of 30 in-memory operations after 5 warmups per operation.
Encoding covers quantization and serialization. Decoding covers loading the
bytes and restoring the original dtype on CPU. Relative L2 is the norm of
the reconstruction error divided by the norm of the original chunk, computed
in FP32.

## Model results

The benchmark warms the cache with the transit document followed by “what
does the plan add?” and tests the same document followed by “why do critics
object?” It reuses 16 complete chunks of 16 tokens each. Baseline A processes
the full test prompt in the same dtype. B and C reopen the disk cache and
process the suffix using lossless and INT8 prefix KV, respectively.
See the [benchmark](../benchmarks/bench_quantized_kv.py) and
[shared document](../examples/demo_kv_reuse.py).

| Model dtype | Prefix KV | Max abs K error | Max abs V error | Max abs logit error vs A | Logit relative L2 vs A | Greedy matches vs A | Final token prediction matches A |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| FP16 | B (lossless) | 0 | 0 | 0.06640625 | 0.214% | 11/11 | Yes |
| FP16 | C (INT8) | 1.75 | 0.212890625 | 0.3515625 | 1.047% | 11/11 | Yes |
| BF16 | B (lossless) | 0 | 0 | 0.50390625 | 1.702% | 10/11 | Yes |
| BF16 | C (INT8) | 2 | 0.25 | 0.6875 | 2.090% | 10/11 | Yes |

K and V errors compare all 16 cached chunks before and after the disk round trip.
Logit errors compare the 11 suffix positions with the corresponding positions
in A. Relative L2 is `norm(reuse_logits - full_logits) / norm(full_logits)`
on those positions, computed in FP32 and shown as a percentage.

Lossless reuse preserved every cached K and V value. Its BF16 logits still
differed enough from A to change one greedy choice. Full-prompt and suffix
execution use different computation shapes, which can affect low-precision
rounding. Both BF16 reuse modes matched A at 10 positions. The benchmark
reports aggregate counts, so the position of each mismatch is unknown.
Each prediction uses the fixed prompt tokens as input. Autoregressive
generation quality and end-to-end latency require separate measurements.

## Reproduce on CPU

This run used the local `Qwen/Qwen3-0.6B` checkpoint at revision
`c1899de289a04d12100db370d81485cdf75e47ca` on an Intel Core i7-12700F,
with one PyTorch thread, Python 3.11.18, PyTorch 2.6.0+cu124, and
Transformers 5.20.2. From the repository root, pass the directory
containing the downloaded weights and tokenizer:

```bash
python benchmarks/bench_quantized_kv.py --device cpu --threads 1 --model /path/to/Qwen3-0.6B
```

The script loads the checkpoint with `local_files_only=True`. Each dtype
produces one JSON record with the first chunk's measurements in `tensor`
and the full-prefix reuse results in `model`.
