"""Estimate the ideal KV-cache payload of a decoder-only Transformer.

This is a memory-budget calculator, not an inference benchmark.
Run: python examples/kv_cache_budget.py
"""
from dataclasses import dataclass

GIB = 2 ** 30


@dataclass(frozen=True)
class CacheConfig:
    layers: int = 32
    kv_heads: int = 8
    head_dim: int = 128

    def bytes_per_token(self, bits: int = 16) -> int:
        if min(self.layers, self.kv_heads, self.head_dim) <= 0:
            raise ValueError("All architecture dimensions must be positive.")
        if bits not in (4, 8, 16, 32):
            raise ValueError("Use 4, 8, 16 or 32 bits.")
        # Two tensors: key and value. Round up total bits to full bytes.
        total_bits = 2 * self.layers * self.kv_heads * self.head_dim * bits
        return (total_bits + 7) // 8

    def cache_gib(self, tokens: int, sequences: int = 1, bits: int = 16) -> float:
        if tokens < 0 or sequences < 1:
            raise ValueError("Tokens must be nonnegative and sequences positive.")
        return self.bytes_per_token(bits) * tokens * sequences / GIB


def main() -> None:
    cfg = CacheConfig()
    print(f"16-bit cache per token: {cfg.bytes_per_token() / 1024:.0f} KiB")
    print("Tokens | 16-bit GiB | 8-bit GiB | 4-bit GiB")
    for tokens in (2048, 8192, 32768, 65536):
        values = [cfg.cache_gib(tokens, bits=b) for b in (16, 8, 4)]
        print(f"{tokens:6} | {values[0]:10.3f} | {values[1]:9.3f} | {values[2]:9.3f}")

    print(f"4 sequences x 32768 tokens (16-bit): {cfg.cache_gib(32768, 4):.1f} GiB")
    print("Payload only: excludes weights, activations, quantization metadata and allocator overhead.")

    # Sanity checks for the stated hypothetical architecture.
    assert cfg.bytes_per_token() == 131072
    assert cfg.cache_gib(8192) == 1.0
    assert cfg.cache_gib(32768, 4, 8) == 8.0
    assert cfg.cache_gib(65536, bits=4) == 2.0


if __name__ == "__main__":
    main()
