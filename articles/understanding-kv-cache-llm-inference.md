# The Hidden Memory Cost of Long-Context LLMs: Understanding the KV Cache

**Research note 002 · 19 December 2026**  
**Topics:** Deep Learning · LLM Inference · ML Engineering · AI Engineering

## Why context length matters

A model's parameter count tells us how much weight storage it needs, but not the complete memory requirement of serving it. As a conversation, document or agent workflow grows, an autoregressive Transformer can accumulate a substantial key-value (KV) cache. That memory is generally tied to each active sequence, so concurrent requests amplify the cost.

Three recent December 2026 preprints illustrate why this is an important engineering problem: Coda studies host-memory offloading, SealKV explores compressed cache representations, and Huang et al. examine model compression alongside runtime acceleration. Their results are experiment-specific; the calculation below is an independent educational example, not a reproduction of their benchmarks.

## What exactly is a KV cache?

A Transformer attention layer computes query (Q), key (K) and value (V) representations. In simplified single-head notation:

```text
Attention(Q, K, V) = softmax(Q Kᵀ / sqrt(d)) V
```

During autoregressive generation, the model receives a sequence and produces tokens one at a time. Causal attention lets a new token attend to earlier tokens. The key and value representations of those earlier tokens need not be computed again for every generation step.

| Phase | What happens |
|---|---|
| Prefill | Process the prompt and build key/value entries for its tokens. |
| Decode | Generate the next token, use its query with the cached keys and values, and append new key/value entries. |

Caching reduces repeated computation of earlier K and V projections. It does **not** eliminate attention to previous tokens: in ordinary full attention, the new query still interacts with the growing context. Long contexts can therefore increase both memory usage and the amount of data moved during decoding.

## Derive the memory formula

For an ideal dense cache with uniform precision, identical dimensions in every layer and equal-length independent sequences:

```text
KV cache bytes =
    2 × layers × KV heads × head dimension × tokens × sequences × bytes per value
```

The factor of 2 represents the K and V tensors. Use the number of **KV heads**, not necessarily the number of query heads. Grouped-query attention lets multiple query heads share K and V, making the number of KV heads a major memory-budget parameter.

For this hypothetical architecture:

- 32 Transformer layers
- 8 KV heads per layer
- 128 dimensions per KV head
- 16-bit keys and values (2 bytes each)

The payload per token per sequence is:

```text
2 × 32 × 8 × 128 × 2 = 131,072 bytes = 128 KiB
```

At 32,768 tokens, the resulting cache alone is **4 GiB**. Four independent sequences of that length would require **16 GiB** just for the ideal 16-bit cache.

## Practical experiment: estimate cache memory with Python

Run the accompanying dependency-free [calculator](../examples/kv_cache_budget.py):

```bash
python examples/kv_cache_budget.py
```

The core calculation is:

```python
def kv_cache_gib(layers, kv_heads, head_dim, tokens, sequences=1, bits=16):
    payload_bits = 2 * layers * kv_heads * head_dim * tokens * sequences * bits
    return payload_bits / 8 / (2 ** 30)

print(kv_cache_gib(32, 8, 128, 32768))  # 4.0 GiB
```

### Calculated payload per sequence

| Context (tokens) | 16-bit | 8-bit | 4-bit |
|---:|---:|---:|---:|
| 2,048 | 0.250 GiB | 0.125 GiB | 0.0625 GiB |
| 8,192 | 1.000 GiB | 0.500 GiB | 0.250 GiB |
| 32,768 | 4.000 GiB | 2.000 GiB | 1.000 GiB |
| 65,536 | 8.000 GiB | 4.000 GiB | 2.000 GiB |

**Interpretation:** Doubling context doubles the ideal cache payload. Halving precision from 16 bits to 8 bits halves that payload, but a serving system may not achieve the same proportional reduction in actual GPU memory or latency.

This model excludes weight storage, temporary activations, attention workspace, padding, paging overhead, quantization scales and other metadata. Some implementations reuse shared prefixes or use sliding-window attention; their cache behaviour can differ. GiB is a binary unit (2³⁰ bytes), not a decimal GB. The calculator's inputs describe an illustrative architecture, not a specific named LLM.

## Three engineering approaches in current research

| Approach | Core idea | Trade-off to evaluate |
|---|---|---|
| KV cache quantization | Represent cached values with fewer bits and reconstruct as needed. | Quality degradation, metadata, dequantization overhead and support for fast kernels. |
| KV cache offloading | Store some cached state in host memory and transfer it when required. | GPU–host transfer bandwidth, synchronization and latency. |
| Speculative decoding with cache-aware serving | Draft several candidate tokens and verify them, coordinating cache usage with decoding. | Acceptance rate, verification cost and scheduling complexity. |

- **SealKV (1 December 2026):** Yang et al. propose block-oriented compression and fused decoding/attention operations to reduce cache traffic while managing reconstruction quality.
- **Coda (14 December 2026):** Yue et al. combine sparse-attention drafting with full-cache verification and a hierarchical cache to reduce repeated host-to-GPU transfers without intentionally approximating the final verified computation.
- **Compression and acceleration survey (16 December 2026):** Huang et al. distinguish static model-weight costs from request-dependent runtime costs and discuss how optimization choices interact with workloads.

These are preprints, and reported improvements are tied to their chosen models, hardware and settings. They should not be treated as guaranteed deployment speedups.

## What an ML engineer should actually benchmark

For the same model and workload, compare a reference cache implementation with an optimized configuration:

1. Hold the model, prompts, generation settings and output length limits constant.
2. Test several context lengths and concurrency levels.
3. Measure peak GPU memory, time to first token, time per output token, and throughput (tokens/second).
4. Evaluate output quality, including long-range retrieval and reasoning, not only average accuracy.
5. Report hardware, framework version, precision, cache configuration and repeated-run variability.

An optimization that saves memory but destroys useful long-range recall is not necessarily an improvement. The right configuration depends on the service's quality, latency and capacity requirements.

## Practice

A different hypothetical Transformer has 24 layers, 4 KV heads, a head dimension of 128, and a 16-bit cache. Calculate the memory for 16,384 cached tokens and two independent sequences. Then change precision to 8 bits and use the calculator to check your reasoning.

## References

1. Yue et al. (14 December 2026), [Coda: Efficient Long-Context LLM Serving via Lossless KV Cache Offloading](https://arxiv.org/abs/2612.22688).
2. Yang et al. (1 December 2026), [SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference](https://arxiv.org/abs/2612.02036).
3. Huang et al. (16 December 2026), [Model Compression and Inference Acceleration for Large Language Models: A Survey](https://arxiv.org/abs/2612.27335).

*Educational research synthesis; the memory calculations are theoretical and the Python calculator was tested locally. No GPU benchmark was performed.*
