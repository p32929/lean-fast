# lean-fast

Run open-weight LLMs faster with **exactly the same output** as normal decoding (greedy, full-precision weights).

## The algorithm: read fewer bytes per token, provably without changing a single token

Decoding speed on CPUs is set by how many bytes must be read per generated token. With `B` = bytes of all
weights, the engine reads per token

```
bytes/token = B · c · (1 − h + h·s_h) · (γ·s_g + 1) / E[tokens per check]
```

| factor | what it is | how it is cut | why the output cannot change |
|---|---|---|---|
| `c` ≈ 0.78 | lossless 12-bit packing of BF16 weights | per 256-weight block, the ≤16 distinct high bytes go in a table; each weight = 4-bit index + low byte | `dec_enc_block` (Lean): decoding returns the original bits |
| `h·(1−s_h)` | vocabulary scoring (h ≈ 26% of bytes for Qwen3-0.6B) | an 8-bit sketch scores every word with a proven error bound; only words that could still win are scored exactly (`s_h` ≈ 0.65 incl. sketch) | `filter_safe` (Lean) + Cauchy–Schwarz / floating-point bound in `model.rs` |
| `γ·s_g + 1` | one full check per round, plus the guesser's reads | guesser = n-gram copies (free, `s_g` = 0) and/or a small same-family model (`s_g` = its size ratio) | `spec_exact`, `specTree_exact` (Lean): any guesses, same output |
| `E[tokens per check]` | 1 + accepted guesses | a **tree** of alternative guesses is checked in one pass; the longest branch the model agrees with is kept | `specTree_exact` (Lean) |

Floating-point exactness: every value for a token is computed by the same operations in the same order whether
that token is alone, in a batch, or a node of a guess tree (fixed-order sums, one thread per value, attention over
the token's own ancestors in order), so one checking pass is bit-identical to one-at-a-time decoding.
`lf check` verifies this on the real model.

Measured dead end (kept here so nobody retries it): making a dense model guess for itself from a subset of its
weights ("MoE from a dense model"): below ~50% of the weights the guesses collapse (69% → 18% → 2% right).

## Layout

- `lean/SpecDecode.lean`: the proofs (`spec_exact`, `specTree_exact`, `filter_safe`, `dec_enc_block`).
- `engine/`: our own Rust inference engine, no dependencies (Qwen3 dense, original BF16 weights, any OS/CPU).

```
cargo build --release
lf check --model models/Qwen3-0.6B                           # batch/tree == one-at-a-time, bit for bit
lf bench --model models/Qwen3-1.7B --draft models/Qwen3-0.6B
lf serve --model models/Qwen3-0.6B --addr 0.0.0.0:8080        # OpenAI-compatible API
```

Models: original releases from huggingface.co/Qwen (config.json, tokenizer.json, *.safetensors) in `models/<name>/`.
