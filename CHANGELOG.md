# Changelog

What changed in lean-fast, newest first. It has no version numbers or releases, so changes are grouped by month.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## 2026-12

### Added

- First version: faster decoding with exactly the same output, with a Lean proof and its own Rust engine.
- `cost` command: the time to check k tokens in one pass.
- A small guesser that reads only the most important weights of each layer; the full model still checks every token.
- The n-gram guess length grows after hits and shrinks after misses.
- Qwen3.5 and Qwen3.8 models: Gated DeltaNet with exact rewind, gated attention, partial rotary and the built-in MTP guesser.
- Fewer bytes read per token with no change to the output: lossless 12-bit weight packing, word scoring with a proven bound, and a tree of guesses checked in one pass.

### Changed

- One faster matrix path for one or many tokens, giving the same result bit for bit either way.
- Checking several tokens is about 1.3x faster in a micro-benchmark.
- Zero dependencies: its own JSON reader, and models read with plain Rust, so it builds with only Rust on any OS.
- No memory allocations in the inner matrix loop.
