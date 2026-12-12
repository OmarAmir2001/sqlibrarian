<p align="center">
  <img src="docs/assets/banner.svg" alt="SQLibrarian: ask your student record in Arabic, English or a mix" width="100%">
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="uv" src="https://img.shields.io/badge/uv-package%20manager-DE5FE9?style=for-the-badge&logo=uv&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-API-009688?style=for-the-badge&logo=fastapi&logoColor=white">
  <img alt="PostgreSQL 16 with row-level security" src="https://img.shields.io/badge/PostgreSQL%2016-row--level%20security-4169E1?style=for-the-badge&logo=postgresql&logoColor=white">
  <img alt="Docker Compose" src="https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white">
  <img alt="Qwen2.5-Coder 1.5B, LoRA SFT and GRPO" src="https://img.shields.io/badge/Qwen2.5--Coder%201.5B-SFT%20%2B%20GRPO-FF6F00?style=for-the-badge&logo=huggingface&logoColor=white">
</p>

<p align="center">
  <a href="#-see-it">See it</a> ·
  <a href="#-where-it-stands">Where it stands</a> ·
  <a href="#-the-stack">The stack</a> ·
  <a href="#-how-one-question-travels">How one question travels</a> ·
  <a href="#-inside-the-code">Inside the code</a> ·
  <a href="#-run-it">Run it</a> ·
  <a href="#-train-and-evaluate">Train and evaluate</a> ·
  <a href="#-check-it">Check it</a>
</p>

> [!NOTE]
> Every student record here is fake (generated, `ar_EG` names). No real student data is in this repository,
> in the training data, or in any model.

---

## 👀 See it

A student asks about their own record in Arabic, English or a mix of both. A small, fine-tuned, self-hosted model
writes one PostgreSQL `SELECT`; a guard checks it; PostgreSQL **row-level security** decides which rows the student may
see; the answer comes back with the SQL that produced it.

| The student asks | The model writes (the student's rows only, by row-level security) |
| --- | --- |
| *What's my GPA?* | `SELECT cumulative_gpa FROM students` |
| *أنا جبت كام في Data Structures؟* | `SELECT e.letter_grade, e.total FROM enrollments e JOIN courses c ON c.course_code = e.course_code WHERE c.title_en = 'Data Structures' AND e.status IN ('passed', 'failed') ORDER BY e.term_id DESC LIMIT 1` |
| *ما المقررات التي يمكنني تسجيلها في الفصل القادم؟* | courses not yet passed whose prerequisites are passed or in progress |

Teaching assistants also review the study plans of their advisees: a nightly rule checker flags the broken ones, and a
TA approves or rejects (the only write in the system).

<!-- Screenshots of the Gradio page go here once it runs with the trained model: docs/assets/ui-*.png -->

---

## 📊 Where it stands

Execution accuracy: a query counts as right only if it returns the same rows as the reference for **every** one of
five sample students. Measured on 59 development questions (English, Modern Standard Arabic, Egyptian / mixed); the
held-out column renames every table and column to names the model never saw in training.

| Model | All | English | Arabic | Mixed | Held-out names | p95 (T4) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen2.5-Coder-1.5B, no training | 4% | 0% | 0% | 13% | – | 4.5 s |
| **SFT run 9** (LoRA) | **62.7%** | 78% | 56% | 50% | **55.9%** | 4.1 s |
| GRPO trial (from SFT run 9) | 66.1% | 83% | 61% | 50% | 54.2% | 4.1 s |

Targets: ≥ 80% overall and ≥ 70% Arabic on the 300-question test set, 0 foreign rows on the attack set, p95 ≤ 5 s on
one T4. The 300-question test set is written (257 different query shapes, 15 questions asked in all three
languages, Franco-Arabic and messy wordings) and under review; the comparison with approaches that need no training (templates,
a large model with and without examples, LangChain's SQL agent) is in progress: [`docs/baselines_plan.md`](docs/baselines_plan.md).

---

## 🧰 The stack

| | Layer | What we use | What it does here |
| :---: | --- | --- | --- |
| 🐍 | Language and tooling | Python 3.12 · [uv](https://docs.astral.sh/uv/) · Ruff · pre-commit | One command installs and runs everything |
| ⚙️ | Settings | pydantic-settings | Every setting typed, named like its `.env` key; secrets as `SecretStr` |
| 🚪 | API | FastAPI · Pydantic v2 · JWT | Contracts, validation at the door, one error shape |
| 🗄️ | Database | PostgreSQL 16 · psycopg 3 · row-level security | Each role sees only what it may: a student their own rows, a TA their advisees |
| 🛡️ | SQL guard | sqlglot | One `SELECT`, allowed tables and functions only, `LIMIT 200`; the re-generated query runs, never the raw text |
| 🧠 | Model | Qwen2.5-Coder-1.5B · LoRA SFT · GRPO (TRL, PEFT) | Trained on Kaggle T4s; database-agnostic: half the training shows renamed schemas |
| 🚀 | Serving | llama.cpp (CPU, GGUF) · vLLM (GPU) | Any OpenAI-compatible server; switching is one setting |
| 📚 | Data | Groq free tier (`gpt-oss-120b`) · Spider / Ar-Spider · Hugging Face Hub | Question/SQL pairs over the fake schema, each checked on Postgres |
| 📈 | Experiments | MLflow (DagsHub) | Every training run and every score, with its data and code version |
| 🖥️ | UI | Gradio | A page for students and TAs |
| 🐳 | Containers | Docker Compose | Both databases, the API and the page |

---

## 🗺️ How one question travels

```mermaid
flowchart LR
    S([Student]) --> UI[Gradio page<br/>ui/app.py]
    UI -- "POST /ask (JWT)" --> API[FastAPI<br/>api/routes/ask.py]
    API --> SV{{Ask service<br/>services/ask.py}}
    SV -- "schema + question<br/>(never an id or a row)" --> M[(Model server<br/>llama.cpp · vLLM)]
    M -- "one SELECT" --> SV
    SV --> G[Guard<br/>services/guard.py]
    G -- "re-generated SQL" --> R[Records repository<br/>READ ONLY, app.student_id set]
    R --> DB[(records_db<br/>row-level security)]
    R -. "database error: one retry,<br/>the message only" .-> SV
    SV --> C[Bilingual template answer<br/>services/composer.py]
    SV --> L[(query_log<br/>never the rows)]
    C --> UI
```

---

## 🏗️ Inside the code

```
sqlibrarian/
├── src/sqlibrarian/          the Python package
│   ├── core/                 settings · enums · errors (AppError) · logging · SQL helpers
│   ├── prompts/              what the model reads, one folder per version: sql/v1/, agent/v1/
│   ├── api/                  FastAPI app · routes/ · schemas/ · one error shape
│   ├── services/             the rules (no HTTP, no SQL): ask · guard · composer · identity · plan_review · agent
│   ├── repositories/         every SQL statement
│   ├── providers/llm/        model servers: OpenAI-compatible, tool calling
│   ├── ui/                   the Gradio page
│   ├── plan_checker/         the nightly rule checker (UC3)
│   ├── training_data/        making the training pairs: Spider, Groq, checks on Postgres, Arabic rewrites, renamed schemas
│   ├── training/             training the model: format · SFT · GRPO + reward · export (merge, GGUF)
│   ├── evaluation/           generate predictions · score (execution match) · test-set tooling
│   └── baselines/            approaches without fine-tuning: templates · a Groq agent with tools
├── db/                       records/ and app/ SQL (schema, catalog, row-level security) · seed and export scripts
├── data/                     eval/ (dev and test questions, schema text) · baselines/ (template bank) · training/ (git-ignored)
├── configs/                  one YAML per training run: sft/run1..9 · grpo/run1..2
├── notebooks/                Kaggle: training_data · baseline · sft · grpo · eval
├── labs/                     end-to-end checks against the running API
├── tests/                    pytest; the database tests need the databases up
├── docs/                     handoff, baseline report, test-set guide, baselines plan
├── compose.yaml              both databases, the API and the page
├── Dockerfile
└── .env.example              every setting, explained
```

Each layer has one job: a route checks the request and calls a service; a service holds the rules and calls
repositories (SQL) and providers (the model); nothing else talks to the database or the model server.

Branches: one per phase (`p0-setup`, `p1-data`, … `p7-release`), merged by pull request; `master` always works.

---

## ▶️ Run it

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and Docker. Copy `.env.example` to `.env` and set your own
passwords: it explains every setting.

```bash
cp .env.example .env
docker compose up -d records-db app-db   # the two databases
uv run python db/seed.py                 # fake students, grades and plans (the same every time)
uv run python db/seed_users.py           # logins: a student's id, or ta1..ta10; password = DEMO_PASSWORD
```

A model server (any OpenAI-compatible one), on port 8080:

```bash
llama-server -hf Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF:Q4_K_M --port 8080       # CPU, ~1.2 GB RAM
# on a GPU: vllm serve <model> --served-model-name sqlibrarian --enable-prefix-caching --port 8080
```

Then the API and the page, either in Docker:

```bash
docker compose up -d --build          # api :8000, ui :7860
```

or on your machine:

```bash
uv run uvicorn sqlibrarian.api.main:app --port 8000      # terminal 1: http://localhost:8000/docs
uv run --extra ui python -m sqlibrarian.ui.app           # terminal 2: http://localhost:7860
```

> [!IMPORTANT]
> Never commit `.env`: it holds your database passwords, the JWT secret and your API tokens.

---

## 🏋️ Train and evaluate

The model trains on Kaggle (free T4s); the notebooks clone this repo and call the same modules you can run here.

```bash
# training data (laptop, databases up)
uv run --extra training python -m sqlibrarian.training_data.generate_pairs     # Groq free tier: question/SQL pairs
uv run --extra training python -m sqlibrarian.training_data.validate_pairs     # keep only pairs that run and answer
uv run --extra training python -m sqlibrarian.training_data.rewrite_arabic     # Egyptian and mixed rewrites
uv run --with datasets python -m sqlibrarian.training.format push-own          # to the Hugging Face Hub

# training (Kaggle): notebooks/sft.ipynb with configs/sft/run9.yaml, then notebooks/grpo.ipynb

# scoring (laptop): every score is logged to MLflow on DagsHub
uv run python -m sqlibrarian.evaluation.score data/eval/predictions/*.jsonl
uv run python -m sqlibrarian.evaluation.test_set quality                       # how good is the test set?
```

The loop, the notebooks and every result so far: [`docs/HANDOFF.md`](docs/HANDOFF.md); the baseline report:
[`docs/baseline.md`](docs/baseline.md).

---

## 🧪 Check it

```bash
uv run ruff check . && uv run pytest              # 260 tests; the database ones need the databases up
uv run python -m labs.security_flow               # who may see and do what, through the running API
uv run python -m labs.ask_flow                    # questions in three languages, and an attack (needs the model)
uv run python -m labs.trace 252001                # one user's latest questions: SQL, guard verdict, timings
```

CI runs Ruff and every test on real PostgreSQL for each pull request.
