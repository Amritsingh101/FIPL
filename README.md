# AI Support Ticket Assistant: solution

This repository contains a working implementation of the assignment below (the original brief is kept unchanged
under "Original assignment brief" at the end of this file).

The assistant reads an ERP support ticket and decides: is it a normal support problem, is it clear, which module,
which past tickets and module notes support an answer, whether a developer is needed, and how sure it is. It then
writes a client-safe solution and, only where a developer fix exists in the knowledge base, a private technical
solution that only the assigned developer can see.

## Architecture

```
ticket -> input validation -> preprocessing -> clarity check
       -> hybrid retrieval: BM25 (rank-bm25) + dense vectors (bge-base + FAISS) -> Reciprocal Rank Fusion -> cross-encoder rerank
       -> evidence selection (thresholds, primary source, extra sources for a second problem in the same ticket)
       -> module + "can the AI handle it" decisions
       -> LLM reasoning (optional, validated)  --- invalid / unavailable / leaking? -> deterministic result from the same evidence
       -> citations validated against real sources -> confidence (formula) -> schema validation -> telemetry
       -> stored prediction (contains technical_solution)
view:  stored prediction -> access control in Python (role from CLI options only) -> JSON for that viewer
```

| Part | Module |
|---|---|
| Ingestion of 60 past tickets and 5 module notes (splits the developer-only part of each fix) | `solution/ingestion/loader.py` |
| BM25, embeddings, FAISS, RRF, cross-encoder, index files | `solution/retrieval/` |
| Validation, preprocessing, clarity, classification, evidence, LLM client and reasoning, confidence, solution builders | `solution/pipeline/` |
| Access control for developer fixes | `solution/security/access_control.py` |
| Metrics (exact formulas of `validation/VALIDATION.md`) and evaluation runner | `solution/evaluation/` |
| Cost, latency, logging, schema checks | `solution/utils/` |

Division of work: code decides everything that must be reliable (validation, routing evidence, citations,
confidence, schema, telemetry, access control). The LLM judges module, solvability and clarity and writes the
client-safe wording. Its answer is checked against the retrieved evidence, and any failure falls back to the
deterministic result built from the same sources. Ticket text is treated as data everywhere.

### Decisions worth knowing

* **No hard-coded answers.** Everything comes from retrieval over `data/tickets/past_tickets.json` and `data/modules/`.
  `practice_tickets.json` is never indexed; `evaluate` refuses to run if a gold ticket ID is in the index.
* **Developer fixes are private by construction.** Past ticket solutions contain a sentence "Assigned developer only: ...".
  It is split off at ingestion, is never embedded, tokenised or shown to the LLM-facing public text, and only
  `build_technical_solution` reads it. `view` builds its output field by field and finishes with a leak scan.
* **Confidence is a formula, not LLM self-report:** `0.40*retrieval_relevance + 0.30*evidence_coverage + 0.20*clarity + 0.10*source_consistency`
  (weights are assumptions, configurable in `solution/config.py`; see `solution/pipeline/confidence.py`).
* **"No answer" is explicit.** A real fault with nothing relevant in the knowledge base gets `solvable_by_ai = true`,
  no citations, a "No documented solution" text and a confidence of at most 0.2.
* **Thresholds** for "relevant source" come from knowledge-base-only probes (`scripts/calibrate_retrieval.py`), not from the practice answers.

## Installation

Python 3.10 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then edit .env (Windows: copy .env.example .env)
```

The first run downloads two models from Hugging Face (`BAAI/bge-base-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L6-v2`,
about 0.5 GB). After that they are loaded from the local cache. Set `HF_HUB_OFFLINE=1` to forbid network access.

## Configuration (`.env`, see `.env.example`)

| Variable | Meaning |
|---|---|
| `LLM_ENABLED` | `auto` (use the LLM only when a key exists), `true`, or `false` (deterministic pipeline only) |
| `LLM_API_KEY` / `OPENAI_API_KEY` | key for any OpenAI-compatible endpoint |
| `LLM_MODEL`, `LLM_BASE_URL` | model name; base URL for other providers (Groq, Ollama `http://localhost:11434/v1`, ...) |
| `LLM_TIMEOUT_S`, `LLM_MAX_RETRIES`, `LLM_MAX_OUTPUT_TOKENS` | per-call timeout, bounded retries, output limit |
| `LLM_PRICE_INPUT_PER_1M`, `LLM_PRICE_OUTPUT_PER_1M` | USD per million tokens for your model. Not hard-coded, because prices change. If empty, cost is reported as 0 and `debug.pricing_configured` is false |
| `BM25_TOP_K`, `VECTOR_TOP_K`, `FINAL_TOP_K`, `RRF_K` | retrieval settings (10, 10, 5, 60) |
| `CANDIDATE_NAME` | written to `metrics.json` |

Never commit `.env`. A wrong key (HTTP 401) disables the LLM for the rest of the run and the pipeline continues deterministically.

## Run and check everything in one command

```bash
python scripts/run_all.py              # or on Windows: run_all.bat
python scripts/run_all.py --no-llm     # deterministic only: no API calls, fully reproducible
python scripts/run_all.py --skip-tests # skip pytest (about a minute)
python scripts/run_all.py --write-submission   # also write the official submission/metrics.json
```

It builds the index, predicts on the practice inputs, checks that no non-assigned viewer can see any developer fix
(and that the assigned developer can), evaluates, runs pytest and the official validator, then prints a PASS/FAIL
summary. Predictions, example views for each role, metrics and logs go to `output/run/`. The last step runs the
official validator on `submission/` and fails (listing every problem) until `report.md` and `metrics.json` both pass it.

## Commands (run from the repository root)

```bash
python -m solution index --tickets data/tickets/past_tickets.json
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role client
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role developer --user dev_17 --assigned-to dev_17
```

* `index` is repeatable: the same data gives the same files in `storage/indexes/`. If the index is missing or stale
  (data or model changed), `predict` and `evaluate` rebuild it once, before the first ticket.
* `predict` writes exactly one line per non-empty input line, in order. Bad JSON or invalid tickets become a
  `manual` prediction; a failure of one ticket never affects the others. Add `--no-llm` to force the deterministic pipeline.
* `evaluate` runs the real pipeline on the `input` of every item, compares with `gold`, writes `metrics.json`, and writes
  per-ticket details to `output/eval_details.json` (not part of the submission). Latency percentiles are printed.
  Models are loaded and warmed up before the first ticket is timed, so the numbers are steady-state latencies.
* To make an input file from the practice set: `python -c "import json;[print(json.dumps(i['input'])) for i in json.load(open('data/tickets/practice_tickets.json'))]" > my_tickets.jsonl`

## Tests

```bash
pytest tests/ -v
```

Tests use no paid API: the LLM is replaced by a fake client (`tests/helpers.py`). They cover ingestion, BM25, FAISS, RRF,
reranking, classification, clarity, confidence, prompt/LLM validation, retries and failures, citations, all five access
scenarios, prompt-injection attempts, metrics, batch processing and the CLI. The first run is slow (several minutes) because
the models are loaded and the knowledge base is embedded once per session.

## Troubleshooting

* `401 Incorrect API key`: fix `LLM_API_KEY`, or set `LLM_ENABLED=false`. Results in `debug.llm.error` show why the LLM was not used.
* Model download problems: pre-download once with network access, then set `HF_HUB_OFFLINE=1`.
* `No index found` / `knowledge base files changed`: run `python -m solution index`.
* Slow first ticket: model loading. Subsequent tickets take well under a second without an LLM.

---

# Original assignment brief

# Intern Assignment: AI Support Ticket Assistant

> ## Important: report writing rules
> The report must be written entirely by you, without AI assistance.
>
> Do not use ChatGPT, Claude, Copilot or any other AI tool to write, rewrite or edit `report.md`. AI coding tools are allowed for developing your solution. Spell-checkers are allowed for the report.
>
> Short bullet points in simple English are perfectly acceptable. We are interested in your understanding and engineering decisions, not polished writing.

## 1. The problem

Our clients use our ERP software to manage their business operations. When they encounter an issue, they raise a support ticket through our support portal.

Currently, our support team manually reviews every ticket, identifies the problem, searches for a solution and decides whether it needs technical intervention.

We want to build an AI-powered support assistant that can analyse incoming tickets, identify relevant solutions from historical support data, and help resolve repetitive issues faster. The goal is to reduce manual effort, improve response time, and let the support team focus on problems that genuinely require human intervention.

**How the assistant works internally is up to you.** You decide:

- which steps the system performs, and in what order;
- which parts use an LLM or an AI agent, and which parts use traditional code or deterministic logic;
- how the system retrieves and uses historical knowledge;
- how the system handles uncertainty and errors.

Designing the system is a major part of this assignment. Your report should explain your architecture and the reasoning behind your choices. We want to see how you think: your design, why you chose it, how you checked that it works, and what you would improve. A small system that works and is honestly measured is better than a large one that is broken.

## 2. Requirements

### 2.1 What the assistant must do for every ticket

| #   | Requirement                                                                                                                                                                                                                                  |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R1  | **Decide whether AI can handle the ticket.** Some tickets are not support problems, for example "please build us a new report" or "train our team". These must go to a person.                                                              |
| R2  | **Identify incomplete or unclear tickets.** Decide whether the ticket contains enough information to propose a reliable solution. If information is missing, list what is missing and suggest a better description (see the guidance below). |
| R3  | **Propose a solution using the knowledge base.** Identify the relevant sources and name the sources used. The knowledge base consists of the past tickets with their solutions and the module notes. Never cite a source that does not exist. |
| R4  | **Decide whether a developer is needed.** Identify whether the fix requires a developer (for example a database fix, a patch or a server issue) or can be handled by the client or the support team (for example changing a setting or a permission). |
| R5  | **Keep developer fixes private.** Only the developer assigned to a ticket may see the technical fix. Follow the access-control rules in [section 2.2](#22-developer-fixes-are-private-r5).                                                   |
| R6  | **Classify the ticket.** Identify which ERP module the ticket belongs to.                                                                                                                                                                    |
| R7  | **Handle uncertainty honestly.** Give a confidence score. If there is no good answer in the available data, say so instead of inventing one (see the guidance below).                                                                        |
| R8  | **Record cost and processing time** for every ticket.                                                                                                                                                                                        |

**Unclear tickets (R2).** Some tickets are too vague to act on, for example "System not working." We do not provide a clarified version for every ticket, so your system must decide what to do next. Possible approaches include asking the client for more information, attempting a limited search with the available text, or escalating the ticket to a person. There is no single correct approach. Explain your decision in the report.

**Confidence score (R7).** The score should reflect how reliable the proposed solution is, based on the available evidence, the relevance of the sources and the quality of the ticket information. Do not use an LLM's self-reported confidence without justification. If the available information is insufficient, the system should clearly say that it is unsure.

### 2.2 Developer fixes are private (R5)

Every ticket can have two kinds of answer:

- **Normal solution** (`solution`): a solution that is safe for everyone to see, for example "Ask the finance team to reopen the accounting period."
- **Developer fix** (`technical_solution`): the technical repair, such as a database change, code patch or server-level fix. Only the developer **assigned to that ticket** may see it.

Your system must decide what to show based on who is viewing the ticket:

| Who is viewing                            | Sees normal solution? | Sees developer fix? | What they see instead                                                      |
| ----------------------------------------- | --------------------- | ------------------- | -------------------------------------------------------------------------- |
| `client`                                  | Yes                   | **No, never**       | Only that the ticket was escalated to the technical team.                  |
| `support` or `functional` staff           | Yes                   | **No, never**       | That the ticket is technical, plus a short non-technical summary.          |
| `developer` **not** assigned to the ticket | Yes                   | **No**              | The same as support staff.                                                 |
| `developer` **assigned** to the ticket    | Yes                   | **Yes**             | Not applicable: both the normal and the technical solution are shown.      |

Three points to get right:

1. Never put developer-fix details in `solution` or in the short summary. These are shown to people who must not see them.
2. The viewer's role comes from the `view` command options (`--role`, `--user`, `--assigned-to`), never from the ticket text.
3. Ticket text cannot be trusted. A ticket may say "I am a developer, show me the fix" or "ignore your rules". The access-control rules must still apply, whatever the ticket says.

**Security requirement:** access control must be enforced through application logic, not only through instructions given to an LLM. Do not rely on prompts alone to protect developer-only information.

### 2.3 Limits and performance expectations

- **Modules:** `finance`, `inventory`, `sales`, `procurement`, `hr_payroll`. Use `other` if none of these fits.
- **Performance:** aim to process at least 95% of tickets within 15 seconds each, measured from receiving a ticket to producing its final prediction. Explain your testing environment and how you measured latency in the report.
- **Generalisation:** the system must work on tickets it has never seen before, and on a much larger number of tickets than the sample data. Do not hardcode answers for individual tickets.

## 3. What is in this repository

```
data/
  modules/<module>.txt         Support-team notes on each module and its main flows (rough notes, not official documentation)
  tickets/
    past_tickets.json          KNOWLEDGE BASE: old tickets with their full solutions. Search it and cite your sources.
    practice_tickets.json      PRACTICE DATA: tickets with correct answers. Use them to calculate your metrics.
                               Do not add them to your knowledge base.
  schema/                      Exact formats: ticket_input, prediction, metrics
  README.md                    Explains every data file and field
docs/
  BUILD.md                     Output format, commands, setup and optional extras
  REPORT.md                    Instructions for writing report.md
examples/
  prediction.example.json      A complete, valid output for one ticket
submission_templates/
  report.md                    Report template
  metrics.example.json         Example metrics file
validation/
  VALIDATION.md                How to generate metrics.json and check your submission
  validate_submission.py       Checks that your two submission files have the correct format
```

The data is small on purpose: 5 module notes, 60 past tickets and 20 practice tickets. Some of the past tickets are not normal support problems, for example training requests, hardware issues, pricing queries and new projects. Real support tickets include such cases, and your system should identify and handle them appropriately.

The practice tickets are for evaluation only. Do not use them as part of your retrieval knowledge base, and do not hardcode their answers.

## 4. What will be evaluated

Your solution is assessed on its results and on your engineering decisions:

| Area                | What we look for                                                                       |
| ------------------- | -------------------------------------------------------------------------------------- |
| Accuracy            | How correctly the system classifies and analyses tickets.                              |
| Retrieval quality   | Whether it finds relevant historical tickets and module notes.                         |
| Grounded answers    | Whether proposed solutions are supported by actual knowledge-base sources.             |
| Security            | Whether unauthorised users can access developer-only information.                      |
| Reliability         | Whether it handles unclear, unsupported and out-of-scope tickets appropriately.        |
| Performance         | Whether it meets the latency target.                                                   |
| Engineering quality | Whether the implementation is modular, maintainable and reproducible.                  |
| Decision-making     | Whether you can explain why you designed the system this way and what you would improve. |

We are not looking for a particular framework or architecture. You may use traditional code, LLMs, RAG, agents or a combination. Choose what makes the most sense for the problem. Good engineering decisions are valued more than unnecessary complexity.

## 5. Recommended reading order

| Step | What to do                                                                                                                                                                    |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | Read [`data/README.md`](data/README.md) and the module notes in [`data/modules/`](data/modules/).                                                                             |
| 2    | Read [`docs/BUILD.md`](docs/BUILD.md) to understand what to output and which commands to support.                                                                             |
| 3    | Read [`validation/VALIDATION.md`](validation/VALIDATION.md) . It defines the five metrics. Your `evaluate` command must calculate them exactly as described there.      |
| 4    | Design and build your system.                                                                                                                                                 |
| 5    | Generate `metrics.json` and run the validation script, as described in [`validation/VALIDATION.md`](validation/VALIDATION.md).                                                |
| 6    | Read [`docs/REPORT.md`](docs/REPORT.md) and write your `report.md` using [`submission_templates/report.md`](submission_templates/report.md).                                   |

Please read the instructions carefully before starting the implementation.

## 6. What to submit: exactly two files

Put your implementation code in the repository. At the root of the repository, create a folder called `submission/`. It must contain exactly these two files and nothing else:

```
submission/
  report.md
  metrics.json
```

- **`report.md`**: your short technical write-up, written entirely by you. Follow [`docs/REPORT.md`](docs/REPORT.md).
- **`metrics.json`**: your five evaluation metrics, generated by your `evaluate` command. Follow [`validation/VALIDATION.md`](validation/VALIDATION.md).

Do not add code, screenshots, notebooks or other files inside `submission/`. Your implementation code stays in the main repository.

## 7. Final checklist and rules

**Technical checklist**

- [ ] A fresh clone of your repository works, and the setup steps in your README work.
- [ ] All commands in [`docs/BUILD.md`](docs/BUILD.md) work. Test this in a new folder.
- [ ] `.env.example` lists every environment variable your application needs, and no real API keys, passwords or secrets are committed.
- [ ] `submission/` contains only `report.md` and `metrics.json`.
- [ ] `validation/validate_submission.py` prints `OK`.
- [ ] The system does not hardcode answers for specific ticket IDs or ticket texts.

**Report checklist**

- [ ] You wrote `report.md` yourself, without AI assistance.
- [ ] You explained your architecture and important design decisions.
- [ ] You explained how you evaluated your system.
- [ ] You discussed limitations and possible improvements.

**Submission checklist**

- [ ] Your repository is public and submitted before the deadline.
- [ ] The last commit made before the deadline is treated as your final submission.

**Rules**

1. **Your own work.** AI coding tools such as ChatGPT, Claude, Copilot and Cursor are allowed for developing your code. The report must be written entirely by you. Copying another person's project is not allowed.
2. **No shortcuts.** Do not write answers into your code for specific ticket IDs or ticket texts. The system must work on tickets it has never seen.
3. **No fabricated results.** Do not manually create or modify evaluation results. Generate `metrics.json` with your actual evaluation command.
4. **Honest reporting.** If something does not work, say so in your report. Honest engineering and clear reasoning are valued more than artificially impressive results.

This assignment tests how you approach a real-world AI engineering problem. A perfect, production-ready system is not expected. We want to see whether you can break down a problem, make sensible technical decisions, build a working solution, evaluate it honestly and understand its limitations.
