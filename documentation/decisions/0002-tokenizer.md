# 0002: Byte-level BPE tokenizer, trained by us

Date: 07/12/2026. Status: accepted.

## Options considered
- Character or byte tokens only: simplest, but sequences 4x longer, wasting context and compute.
- SentencePiece unigram: strong, but an external C++ dependency and less transparent.
- **Byte-level BPE (chosen):** no unknown tokens for any language (Hindi, emoji and binary-safe), simple to implement and test, standard in GPT-2 / Llama-3 class models.

## Decision
- Our own trainer (`llm_core/tokenizer.py`) with incremental pair counts, GPT-2 style pre-split so merges stay within words.
- Vocabulary 4096 for prototypes (small models spend too much capacity on large embedding tables). Revisit (32k to 64k) when the model and data grow, and when Indian languages matter.
- Eight special tokens reserved now (`bos`, `eos`, `pad`, image start/end, tool call/result, json) so ids stay stable across phases.
- Special-token text in user input is ignored unless explicitly allowed, so prompts cannot inject control tokens.

## Result
On TinyStories: 3832 merges learned in 2 s, 3.98 bytes per token on held-out text.
