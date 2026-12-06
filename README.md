# AURA

AURA (Adaptive User-aware Reasoning Assistant) is a final-year research project.
It studies whether an evolving, structured user-state architecture improves preference
adaptation over no memory, chat history, RAG memory, and a static profile.

Module 1 provides the shared Ollama client and a reproducible baseline benchmark only.
It uses Qwen2.5 through Ollama; later modules add user state, storage, orchestration,
an API, and a UI.

## Setup

1. Install Python 3.11+ and [Ollama](https://ollama.com/).
2. Create and activate a virtual environment.
3. Run `pip install -r requirements.txt`.
4. Copy `.env.example` to `.env` only if you need non-default settings.
5. Pull the models: `ollama pull qwen2.5:1.5b` and `ollama pull qwen2.5:3b`.
6. Start Ollama (normally it runs automatically; otherwise use `ollama serve`).

## Run

```powershell
$env:PYTHONPATH = "backend"
pytest backend/tests -q
python eval/bench.py
```

Benchmark CSV files are written to `eval/results/` and are ignored by Git.
