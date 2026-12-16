# semantic-walk

Research codebase for semantic walk experiments over Simple English Wikipedia embeddings (`all-MiniLM-L6-v2`).

## Setup

```bash
uv sync
```

Download the Wikipedia MiniLM corpus into `data/`:

```bash
mkdir -p data
hf download jwswj/wikipedia-en-embeddings wiki_minilm.ndjson.gz --repo-type=dataset --local-dir data
```

Audit, normalize, and verify local MiniLM compatibility (requires LM Studio running on `http://localhost:1234/v1` with `text-embedding-all-minilm-l6-v2@f16` set to context length `256` and `qwen_qwen3-4b-instruct-2507` loaded):

```bash
uv run python scripts/verify_corpus.py
```

For OpenRouter calls (`deepseek/deepseek-v4.1-flash-1214`, reasoning disabled, pinned to `deepinfra/fp8`), copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`.

## Tests

```bash
uv run pytest -v
```

## Documentation

- [Corpus Audit & Embedding Compatibility Notes](docs/corpus_verification.md)
- [Anchor Distance Calibration Results](docs/calibration_results.md)
