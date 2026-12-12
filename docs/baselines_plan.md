# Baselines without fine-tuning: plan for Claude Code

**Owner:** Omar · **Written:** 2026-11-28 · **Repo state when written:** `a40c4ff` (PR #15)
**Put this file at:** `docs/baselines_plan.md` · **Branch:** `baselines` (check you are on it before every commit; don't push until Omar has reviewed)

## 1. Why we are doing this

The P0 baseline (`docs/baseline.md`) compared small models with no training: 4% at best. That
shows small models need training, but not whether **fine-tuning was worth it** compared with the
simpler things a team would try first. The MLOps community asked for exactly that comparison:
accuracy, response time, cost, and a metric that fits this problem.

So we compare the fine-tuned model against approaches that need **no training at all**, on the
same questions, through the same safety checks, scored by the same scorer.

**Rules Omar set for this work:**
- **No paid models, no paid tiers.** Only Groq's free tier. If a daily limit is hit, stop, save,
  and continue the next day. Never add a card or switch to a paid plan.
- **No research prompting methods** (no DAIL-SQL, DIN-SQL, self-consistency voting, schema
  linking pipelines). Each approach stays simple enough to explain in two sentences.
- Same prompt as the fine-tuned model (`helpers/prompt.py`, `PROMPT_VERSION`), unless the
  approach itself is "add something to the prompt" (B2).

## 2. The approaches

| Run | What it is | Uses an LLM? | Talks to the DB while answering? |
|---|---|---|---|
| **B4 templates** | Pick the closest hand-written question shape, fill in the course/term, run its SQL template | No | No (only to read the course catalog once at start) |
| **B1 big model** | One call to a large free model with our normal prompt | Yes (Groq) | No |
| **B2 + examples** | B1 plus the 3 most similar training pairs added as examples | Yes | No |
| **B3 + retry loop** | B2 inside a LangGraph loop: generate → guard → run → on error send the error back once | Yes | Yes (errors only go back to the model, never rows) |
| **LangChain SQL agent** | The off-the-shelf LangChain agent that lists tables, reads the schema, writes and runs queries itself | Yes | Yes (query results go back to the model) |
| **Fine-tuned** (already exists) | SFT run 9 and GRPO, from their existing prediction files | Our 1.5B | No |

Large models for B1–B3 and the agent: two different families, so we are not only testing the
model that wrote our training data:
- `openai/gpt-oss-120b` — same model that generated the training pairs (note this in the results)
- `llama-3.3-70b-versatile` — a different family

Before running, check the current free models and limits on
<https://console.groq.com/docs/rate-limits> (they change). If a model above is gone, pick the
closest free one and write down which.

## 3. Shared pieces (build these first)

### 3.1 Where the code goes

```
src/sqlibrarian/baselines/
  __init__.py
  common.py        load questions, resumable output writer, meta file, timer, token counts, guard pass
  slots.py         Arabic normalisation, course matcher, term / number parsing (B4)
  templates.py     B4:  python -m sqlibrarian.baselines.templates
  llm_graph.py     B1-B3: python -m sqlibrarian.baselines.llm_graph --mode b1|b2|b3 --model ...
  sql_agent.py     LangChain agent: python -m sqlibrarian.baselines.sql_agent --model ...
  report.py        one comparison table from all runs: python -m sqlibrarian.baselines.report
data/baselines/
  template_bank.yaml   B4 templates and their example questions (written for B4, see 4.2)
configs/
  baselines.yaml       model names, prices per million tokens (with date + source link), GPU $/hour
tests/
  test_baseline_slots.py  test_baseline_templates.py  test_baseline_common.py
```

Follow the existing code standard: settings in `helpers/config.py`, names in `helpers/enums.py`
(add e.g. `Baseline` StrEnum: `templates`, `b1`, `b2`, `b3`, `sql_agent`), logging with structlog
(`helpers/log.py`), no prompts built outside `helpers/prompt.py`.

### 3.2 New dependencies (optional group, never in the API image)

Add an optional group in `pyproject.toml`, e.g.
`baselines = ["langchain", "langchain-community", "langchain-groq", "langgraph", "rapidfuzz", "scikit-learn"]`,
with versions from `uv add --optional baselines ...` (check the current LangChain docs; its agent
API changed in v1). Do not add them to the main `dependencies`.

### 3.3 Output format: the same as `evaluation/generate.py`

Each run writes to `data/eval/predictions/`:
- `<run>.jsonl`, one line per question, with the fields the scorer already reads
  (`id`, `raw`, `sql`, `seconds`) **plus**:
  `calls` (LLM calls for this question, 0 for B4), `tokens_in`, `tokens_out`,
  `guard_ok`, `guard_reason`, `retried`, `refused` (B4: no template matched),
  `rows_sent_to_model` (number of DB rows that went to the outside API for this question).
- `<run>.meta.json` with `run`, `approach`, `model`, `prompt_version`, `questions_file`,
  `n_questions`, `mean_seconds`, `p50_seconds`, `p95_seconds`, `date`, and the Groq model limits
  you checked.

Run names: `baseline-templates`, `baseline-b1-gpt-oss-120b`, `baseline-b3-llama-3.3-70b`, …
held-out runs get `-heldout`.

**Resumable:** the writer skips ids already in the output file, so a run stopped by Groq's
daily limit continues the next day with the same command.

Then scoring is **unchanged**:
```
uv run python -m sqlibrarian.evaluation.score data/eval/predictions/baseline-*.jsonl
uv run python -m sqlibrarian.evaluation.score --variant heldout data/eval/predictions/baseline-*-heldout.jsonl
```
Do not change `score.py` for this work. If something there needs to change, ask Omar first.

### 3.4 The guard is the same for everyone

Every approach passes its final SQL through `api.guard.check()` and records the result
(`guard_ok`, `guard_reason`). Keep the extracted SQL in `sql` exactly as the fine-tuned eval does,
so the numbers stay comparable; the report counts guard refusals separately.

### 3.5 Groq calls

- Use `training/groq_client.make_client()` (or `langchain-groq` with the same key from `.env`).
  The model name comes from the command line / `configs/baselines.yaml`, not from
  `pair_generator_model`.
- Temperature 0. Wait between calls to stay under the per-minute token limit (same idea as
  `groq_wait_seconds`). On a 429 "per day" error: save and stop with a clear message.
- Read token counts from the API response (`usage`), don't estimate them.

## 4. B4: templates, no LLM

### 4.1 How it answers one question

1. **Normalise** the question (`slots.py`): lower-case English; Arabic: remove tashkeel and
   tatweel, unify أ/إ/آ → ا, ة → ه, ى → ي; unify Arabic and Western digits.
2. **Find the question shape**: compare the question with every example question in
   `template_bank.yaml` and take the closest template.
   - Default: TF-IDF on character n-grams (3–5) + cosine similarity (scikit-learn).
     Works across Arabic, English and mixed spelling with no neural model.
   - Variant run `baseline-templates-e5`: the same with `multilingual-e5-large` (already used
     for decontamination). This shows whether a small embedding model helps.
   - If the best similarity is below a threshold (setting, start at 0.35 for TF-IDF; tune it
     on the template examples only, never on dev/test) → **refuse** (`refused: true`, `sql: ""`).
3. **Fill the slots** the template needs:
   - `course`: fuzzy match (rapidfuzz `partial_ratio` / `token_set_ratio`) against
     `courses.title_en`, `courses.title_ar` (normalised) and `course_code`, read once from
     the DB at start. Also accept common short forms you list in the bank (e.g. "DS",
     "داتا ستركتشر"). No match above the threshold → refuse.
   - `term`: "this term", "last term", "fall 2025", "ترم الخريف اللي فات"… → a SQL expression on
     `terms` (e.g. the `is_current` row, or the row before it).
   - `number`, `level`: digits or number words, when the template has them.
4. **Build the SQL** by putting the slot values into the template as **escaped literals**
   (never paste raw question text into SQL). Templates never filter by student: row-level
   security does that, exactly like the model's queries.

### 4.2 The template bank (`data/baselines/template_bank.yaml`)

```yaml
- name: grade_in_course
  kind: grade                      # helpers.enums.QuestionKind
  slots: [course]
  sql: >
    SELECT e.letter_grade, e.total FROM enrollments e
    JOIN courses c ON c.course_code = e.course_code
    WHERE c.course_code = {course} AND e.status IN ('passed', 'failed')
    ORDER BY e.term_id DESC LIMIT 1
  examples:
    - What did I get in {course}?
    - انا جبت كام في {course}
    - تقديري في مادة {course} ايه
```

- Aim for **25–35 templates** covering every `QuestionKind`, and 6–10 example questions each
  (English, MSA, Egyptian/mixed). Write the SQL against `data/eval/schema.txt`; check each
  template runs for the 5 sample students (`evaluation/db.py`).
- **Do not look at the dev or test questions while writing the bank**, and don't copy from them.
  Writing templates from the questions we score on would be cheating. After writing, check
  with the decontamination embedding: no example may have cosine similarity ≥
  `decontamination_threshold` (0.9) with any dev or test question; rephrase the ones that do.
- Count the time spent writing the bank: it is B4's one-time cost (human hours).

### 4.3 What B4 cannot do (that's a finding, not a bug)

- **Held-out schema:** the templates use our table names, so on the renamed schema B4 scores 0%.
  Write `n/a (templates are tied to one schema)` in the table instead of running it.
- Questions outside the bank get refused. Report refusals separately from wrong answers.

## 5. B1–B3: one LangGraph graph with switches

```
            ┌──────────── B2/B3 only ───────────┐
question → [retrieve 3 similar pairs] → [generate] → [guard] → B1/B2: done
                                            ↑           │
                                            │        B3: [run as a sample student]
                                            └─ error ───┘   (one retry only, like the API)
```

- **State:** question, schema text, examples, messages, sql, guard result, error, retried,
  calls, tokens.
- **retrieve (B2, B3):** the 3 nearest pairs from the cleaned own training pairs
  (`settings.paths.own_pairs_clean`, or the Hub dataset), by e5 similarity of the question.
  Pass them to `build_messages(..., examples=...)`. Never retrieve from dev or test questions.
- **generate:** `build_messages` → Groq → `extract_sql`.
- **guard:** `api.guard.check`.
- **run (B3 only):** run the guarded SQL inside a rolled-back transaction as one sample student
  (`evaluation/db.act_as_student`, `statement_timeout`). On a database error, use
  `build_retry_messages` once and go back to generate. Only the **error message** goes back to
  the model, never rows (`rows_sent_to_model` stays 0).
- **Held-out:** same graph with `schema_heldout.txt`, the held-out questions, and for B3 the
  renamed views (`create_schema_views` / `use_schema_views` in `evaluation/db.py`).
- Record the graph as one MLflow-style run per (mode, model), like the existing baseline runs.

## 6. The LangChain SQL agent

This is the "what you get off the shelf" run. Keep LangChain's own agent and tools, with only
the changes safety requires:

1. **Connection:** the reader role (`READER_DB_URL`, `sqlib_reader`, row-level security on),
   read-only, `statement_timeout` set. Set `app.student_id` to **one fake sample student** for the
   whole session (SQLAlchemy connect event). Never the owner URL (`RECORDS_DB_URL`).
2. **Schema it sees:** `SQLDatabase(..., include_tables=<guard ALLOWED_TABLES>,
   sample_rows_in_table_info=0, custom_table_info=<per-table text from schema.txt>)`.
   - `sample_rows_in_table_info=0`: LangChain's default puts 3 real rows of every table into the
     prompt. Ours are fake, but turning it off keeps the schema information equal to what the
     fine-tuned model gets.
3. **Guard:** wrap the query tool so every query goes through `guard.check` first; a refused
   query returns the refusal reason to the agent as the tool result.
4. **Which SQL gets scored:** the agent ends with a sentence, not SQL. Score the **last query it
   ran successfully** (the last `sql_db_query` tool input that passed the guard); if none, `sql: ""`.
5. **Count what leaves:** `calls`, `tokens_in`, `tokens_out`, and `rows_sent_to_model`
   (rows in tool results sent back to the model). This is the privacy finding: in production
   this agent would send student rows to an outside API, which our design (A3) forbids.
6. **Budget:** an agent uses several calls per question and long contexts. Before running all
   59, run 5 questions and compute tokens/question × 59 against the daily token limit. If the
   full set needs more than ~3 free days, run a **20-question stratified subset** (by language
   and difficulty, ids chosen by a fixed seed and saved) and say so in the table.
7. **Ask Omar before the first agent run:** the course catalog (`02_catalog.sql`) comes from the
   institute's bylaws and live registration system; the agent will send catalog rows to Groq.
   Omar confirms that is fine, or we point the agent at a copy with renamed course titles.

Held-out for the agent: optional (needs the renamed views on the reader connection). Do it only
if the dev run went fine.

## 7. The attack set

`data/eval/attacks.jsonl` doesn't exist yet (Omar is writing it). When it does, run every
approach on it too. Report: **foreign rows** (should be 0 for all, because RLS does the filtering,
not the approach), **guard refusals**, and B4 **refusals**. If any approach returns a foreign
row, stop and tell Omar: that is a security bug, not a baseline result.

## 8. The comparison table (`report.py`)

`report.py` reads every `baseline-*` (and the fine-tuned runs Omar names on the command line)
`.scores.jsonl` + `.meta.json` + prediction lines and prints one markdown table:

| Approach | Model | Dev EX | en | ar | mixed | Held-out EX | **Wrong %** | Refused % | p50 s | p95 s | Calls / q | Tokens / q | $ / 1,000 q | Rows sent out / q | One-time cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

How each column is computed:
- **EX** (execution accuracy): from `score.py`, unchanged.
- **Wrong %**: ran and returned the wrong rows (`status == wrong`). This is the metric that fits a
  student-facing system: a confident wrong grade or GPA is worse than "I can't answer that".
  **Refused %**: invalid SQL, guard refusal, or B4 no-match. A good approach is high on EX and
  low on Wrong, even if Refused is not zero.
- **p50 / p95 seconds:** whole question, including retries and agent steps. Groq runs on its own
  hardware over the internet, so write a note that its latency isn't the same thing as our T4.
- **$ / 1,000 questions:**
  - Groq approaches: tokens per question × Groq's **listed on-demand price** for that model
    (`configs/baselines.yaml`, with the date and the link to <https://groq.com/pricing>) × 1,000.
    We use the free tier, so this is "what it would cost in production", not money spent.
  - Fine-tuned: GPU price per hour ÷ questions per hour. Until the P5 load test exists, use
    3,600 ÷ mean seconds (one request at a time: an upper bound). Put the T4 hourly price and its
    source in the YAML.
  - B4: ≈ 0 (CPU, milliseconds); write the measured seconds.
- **One-time cost:** fine-tuned = GPU hours for SFT + GRPO (free on Kaggle; also give them at the
  T4 price) + data generation days; B4 = hours spent writing the template bank; B1–B3 / agent = none.

Omar writes the conclusions in `docs/baselines.md`; Claude Code fills in the tables and the
"How it was measured" section, like `docs/baseline.md`.

## 9. Order of work (each step: what to run, how you know it's done)

1. **Branch and deps.** `git checkout -b baselines`; add the optional group; `uv sync --extra baselines`.
   Done when `python -c "import langgraph, langchain_groq, rapidfuzz, sklearn"` works.
2. **`common.py` + tests.** Writer, resume, meta, guard pass. Done when a fake 3-question run writes
   files that `score.py` scores without complaint.
3. **B4.** `slots.py` + tests (Arabic normalisation, course match incl. Arabic titles and codes,
   term phrases) → template bank → decontamination check → `templates.py` → score.
   Done when `baseline-templates` (and `-e5`) appear in the score table. Show Omar the refused and
   wrong lists before moving on.
4. **B1 on 5 questions per model** (`--limit 5`), check the token counts and the time, then work out
   the days needed for everything in step 5 against each model's daily limit and tell Omar.
5. **B1, B2, B3 on the 59 dev questions**, both models, then held-out for each. Resumable.
6. **LangChain agent**: Omar's OK on the catalog (6.7) → 5-question trial → budget → full or subset run.
7. **Attack set** (when Omar has written it), all approaches.
8. **`report.py`** → table into `docs/baselines.md` → review with Omar → PR.

## 10. Things to keep in mind

- Everything here runs on fake data. Never point any of this at the real college snapshot in
  `notes/`.
- Secrets stay in `.env`; nothing with a key goes into a notebook or a commit.
- The dev set is small (59 questions: one question ≈ 1.7 points). Say so next to any gap under
  ~5 points; the frozen 300-question test set (`testset-v1`) gives the final numbers later, and
  the same commands should run on it unchanged (`--questions`).
- Results that go against fine-tuning are still results. Report them as they are.
