# lean-fast

Run open-weight LLMs faster with **exactly the same output**.

- `lean/SpecDecode.lean`: proof that guess-and-check decoding gives exactly the model's own output, for any guesser (`spec_exact`).
- `engine/`: our own Rust inference engine (Qwen3 dense, original BF16 weights, CPU, any OS). Every number for a token is computed the same way alone or in a batch, so checking several guesses in one pass is bit-for-bit identical to one-at-a-time decoding.

```
cargo build --release
lf check --model models/Qwen3-0.6B                      # batch == single, bit for bit
lf bench --model models/Qwen3-4B --draft models/Qwen3-0.6B
lf serve --model models/Qwen3-0.6B --addr 0.0.0.0:8080   # OpenAI-compatible API
```

Models: original releases from huggingface.co/Qwen (config.json, tokenizer.json, *.safetensors) in `models/<name>/`.
