# Local LLM Transmission

![Models](https://img.shields.io/badge/Routing%20Table-10%20categories%20x%207%20models-blue)
![Hardware](https://img.shields.io/badge/Hardware-Jetson%20Nano%208GB-green)
![Tests](https://img.shields.io/badge/Tests-25%20passed-brightgreen)
![Modes](https://img.shields.io/badge/Modes-quality%20%7C%20fast%20%7C%20auto%20%7C%20mtp-orange)

> A local-first LLM router that classifies prompts by task type and routes
> each to the best local model for the job — keeping cloud token use to a
> minimum. Built from real benchmark data (20 models, 10 prompt categories)
> measured on a NVIDIA Jetson Nano 8GB with llama.cpp CUDA.

## Why?

Cloud LLMs (GPT-4, Claude, GLM-5) are powerful but cost tokens per request.
Many tasks — writing a Python function, generating HTML, proving a math
result, drafting clinical prose — can be handled **entirely locally** on a
Jetson with quality scores of 9-10/10. This router intercepts prompts,
classifies them, and dispatches to the local model that produces the best
answer for that specific task type.

**The cloud is still available** for big-picture reasoning, multi-step
planning, or tasks the local models can't handle. But for the 80% of
prompts that are focused single-task requests, local is free.

## How It Works

```
User prompt
    │
    ▼
┌──────────────┐
│  Classifier  │  Keyword + heuristic matching (<1ms, pure Python)
│  (10 types)  │  → category + confidence
└──────┬───────┘
       │
       ▼
┌──────────────┐
│   Router     │  Looks up best model for (category, mode)
│  (3 modes)   │  → ModelConfig with llama.cpp params
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  llama-cli   │  Runs locally with -ngl 99 -fa on (CUDA)
│  (Jetson)    │  → output text + timing
└──────────────┘
```

## The 10 Task Categories

Derived from the [jetson-llm-benchmark](https://github.com/drwjkirkpatrick-web/jetson-llm-benchmark)
project, which tested 20 LLMs across 10 prompt types on this exact hardware.

### Coding Categories

| Category | Description | Best Quality Model | Q | Speed | Best Fast Model | Q | Speed |
|----------|-------------|--------------------|---|-------|-----------------|---|-------|
| `python_code` | Python scripting, data processing | DeepSeek R1 7B | 10 | 6.5 t/s | Gemma 2 2B | 9 | 24.9 t/s |
| `html_css` | HTML/CSS web pages, frontend | DeepSeek R1 1.5B | 10 | 7.1 t/s | Granite 3.2 2B | 9 | 26.9 t/s |
| `c_system` | C programming, embedded, threads | DeepSeek R1 1.5B | 10 | 10.0 t/s | Gemma 2 2B | 9 | 25.0 t/s |
| `basic_retro` | BASIC, retro computing | DeepSeek R1 7B | 10 | 6.9 t/s | Granite 3.2 2B | 8 | 27.0 t/s |
| `julia_numeric` | Julia, numerical computing | DeepSeek R1 7B | 10 | 7.1 t/s | Granite 3.2 2B | 9 | 27.0 t/s |
| `general_code` | General algorithms, data structures | Granite 3.2 2B | 8 | 27.2 t/s | Granite 3.2 2B | 8 | 27.2 t/s |

### General Categories

| Category | Description | Best Quality Model | Q | Speed | Best Fast Model | Q | Speed |
|----------|-------------|--------------------|---|-------|-----------------|---|-------|
| `poetry_creative` | Poetry, iambic pentameter, verse | Gemma 2 2B | 9 | 25.1 t/s | Gemma 2 2B | 9 | 25.1 t/s |
| `prose_clinical` | Clinical writing, docs, reports | DeepSeek R1 7B | 10 | 7.1 t/s | Gemma 2 2B | 8 | 25.2 t/s |
| `creative_writing` | Stories, narrative, fiction | DeepSeek R1 1.5B | 9 | 13.3 t/s | Gemma 2 2B | 8 | 25.2 t/s |
| `math_proof` | Math proofs, logical reasoning | DeepSeek R1 1.5B | 10 | 9.2 t/s | Gemma 2 2B | 9 | 25.2 t/s |

## The 7 Routed Models

Only the models that won at least one category tier are in the routing table:

| Model | Params | Quant | Size | Quality Range | Speed Range | Thinking? |
|-------|--------|-------|------|---------------|-------------|-----------|
| Gemma 3 1B | 1.0B | Q4_K_M | 0.76 GB | 5-8/10 | 38 tok/s | No |
| DeepSeek R1 1.5B | 1.5B | Q4_K_M | 1.12 GB | 9-10/10 | 7-13 tok/s | Yes (--jinja) |
| Granite 3.2 2B | 2.63B | Q4_K_M | 1.44 GB | 8-9/10 | 27 tok/s | No |
| Gemma 2 2B | 2.61B | Q4_0 | 1.51 GB | 8-9/10 | 25 tok/s | No |
| Qwen 2.5 3B | 3.09B | Q4_K_M | 1.79 GB | 7-8/10 | 20 tok/s | No |
| Qwen2.5-Coder 3B | 3.09B | Q4_K_M | 1.82 GB | 7-8/10 | 20 tok/s | No |
| DeepSeek R1 7B | 7.62B | Q2_K | 2.80 GB | 10/10 | 6.5 tok/s | Yes (--jinja) |

> **Thinking models** (DeepSeek R1) reason step-by-step before answering.
> They need `--jinja` flag, 4000 token limit, and `-c 2048` context (7B).
> Slower but produce the highest quality answers — perfect for batch tasks.

## Three Routing Modes

### `quality` (default) — Best Answer
Always picks the model with the highest quality score for the category.
DeepSeek R1 models dominate here (10/10 on most categories).
Speed: 6-13 tok/s. Use when quality matters more than speed.

### `fast` — Interactive
Always picks the fastest model that still scores Q >= 7.
Gemma 2 2B and Granite 3.2 2B dominate here (25-27 tok/s, Q 8-9).
Use for quick answers, rapid prototyping, interactive sessions.

### `auto` — Smart Balance
Uses quality tier for complex reasoning tasks (Python, C, Julia, BASIC,
math proofs, clinical writing) and fast tier for simpler ones (HTML,
general code, poetry, creative writing).
Best balance for mixed workloads.

### `mtp` — Maximum Throughput Priority
Auto-switches to whichever model has the best Quality-Speed metric
(`QS = (quality × tok/s) / 10`) for each category. This is the fastest
setting — it picks the model that delivers the most quality-adjusted
tokens per second. In practice this means Gemma 3 1B (38 tok/s, Q=8)
for 9 of 10 categories and Gemma 2 2B (25 tok/s, Q=9) for poetry.
Use when you want maximum output speed and the answer doesn't need to
be perfect — quick drafts, rapid prototyping, bulk generation.

## Installation

```bash
git clone git@github.com:drwjkirkpatrick-web/local-llm-transmission.git
cd local-llm-transmission
pip install -e .  # or just use PYTHONPATH
```

### Prerequisites

- **llama.cpp** built with CUDA: `~/llama.cpp/build/bin/llama-cli`
- **Model files** in `~/models/bench-gguf/` (symlinks to GGUF files)
- **Jetson Nano 8GB** with JetPack (or any CUDA-capable Linux system)
- Python 3.10+

See [jetson-llm-benchmark](https://github.com/drwjkirkpatrick-web/jetson-llm-benchmark)
for model download links and llama.cpp build instructions.

## Usage

### CLI

```bash
# Route only (preview which model would be selected)
python -m router.router --route-only "Write a Python function to sort a list"

# Run the prompt locally (quality mode)
python -m router.router "Write a Python function to sort a list"

# Fast mode for quick answers
python -m router.router -m fast "Create an HTML page with flexbox"

# Auto mode (smart balance)
python -m router.router -m auto "Prove by induction that sum(i) = n(n+1)/2"

# MTP mode (maximum throughput — fastest setting)
python -m router.router -m mtp "Write a Python function to sort a list"

# Read prompt from stdin
echo "Write a C thread-safe queue" | python -m router.router --stdin
```

### Python API

```python
from router import LocalLLMRouter

router = LocalLLMRouter(mode="auto")

# Preview routing (no GPU needed)
info = router.route_only("Write a Python function to parse CSV")
print(f"Routed to: {info['model']} (Q={info['quality']}/10)")

# Actually run the model
result = router.run("Write a Python function to parse CSV")
print(result["output"])
print(f"Speed: {result['actual_tps']} tok/s")
print(f"Cloud tokens saved: {result['cloud_saved']}")
```

## Benchmark Data Source

All quality scores and speeds come from real benchmarks run on this exact
Jetson Nano 8GB device on August 18, 2026. The full benchmark data (20
models, 10 prompt types, 100 individual test runs) is available at:

- **Repo:** [jetson-llm-benchmark](https://github.com/drwjkirkpatrick-web/jetson-llm-benchmark)
- **Data:** `quality_scores.json`, `coding_quality_scores.json`
- **PDFs:** Multi-Prompt Benchmark Report, Coding Benchmark Report

### Benchmark Methodology

- **General suite:** 5 prompts (code, iambic pentameter, clinical prose,
  creative writing, math proof). Quality scored 1-10 by LLM judge.
- **Coding suite:** 5 prompts (HTML/CSS, Python, C, TRS-80 BASIC, Julia).
  Quality scored 1-10 by LLM judge.
- **Speed:** Measured via `llama-bench` (prompt + generation tok/s) and
  wall-clock timing during actual prompt generation.
- **Hardware:** Jetson Nano 8GB, 32 Tensor Cores (sm_87), GUI off,
  `-ngl 99 -fa on` (all layers on GPU, flash attention enabled).

## Project Structure

```
local-llm-transmission/
├── router/
│   ├── __init__.py        # Package exports
│   ├── classifier.py      # PromptClassifier — keyword + heuristic matching
│   └── router.py          # LocalLLMRouter — model selection + llama-cli runner
├── data/
│   └── routing_table.json # Category → model mapping (from benchmark data)
├── tests/
│   └── test_router.py     # 20 tests (classification + model selection)
├── .gitignore
└── README.md
```

## License

MIT