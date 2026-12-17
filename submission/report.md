---
candidate_name: "Amrit Singh"
github_repo: "https://github.com/Amritsingh101/FIPL.git"
llm_models: ["openai/gpt-oss-120b"]                # provider, model and purpose, e.g. ["OpenAI gpt-x (solutions)"]. Use ["none"] if no LLM is used.
embedding_model: "bge-base-en-v1.5"           # e.g. "bge-small-en". Use "none" if none is used.
retrieval: "Hybrid retrieval (BM25 + BGE-base-en-v1.5 + FAISS + RRF + cross-encoder)"                 # one line, e.g. "BM25 + vector search, top 5"
storage: ["FAISS","JSON files"]                   # e.g. ["LanceDB"] or ["JSON files"]
extensions_built: []          # optional extras built, from: mcp, graphrag, smarter_retrieval, better_testing, safety, cost_speed
avg_cost_usd_per_ticket: 0.001  # must equal the value in metrics.json
p95_latency_seconds: 2.29s      # 95% of tickets complete within this many seconds
---

<!-- WRITE THIS REPORT YOURSELF. Do not use ChatGPT, Claude or any other AI tool to write, rewrite or edit it.
     A spell-checker is fine. Short bullet points and plain English are fine.
     We are assessing your own reasoning, not polished text.

     Rules:
     - Keep the 7 "## N." headings exactly as written, in this order. Do not add ### headings.
     - Stay within each section's word limit (shown in brackets). Code blocks and tables are not counted.
     - About 1,000 words in total is sufficient.
     - Be specific: name real ticket IDs, real numbers and real files from your repository.
     - Delete all comments such as this one before you submit. -->

# Report

## 1. Summary

This system automates first-line triage and resolution for support tickets using only a closed knowledge base of past tickets and module notes. Rather than generating free-form answers, it retrieves relevant evidence, constructs grounded solutions directly from those sources, and explicitly declines to guess when no relevant documentation exists.

The architecture separates responsibilities into two layers:

- **Deterministic code** handles everything that must be reliable and auditable: input validation, evidence selection, citation enforcement, confidence scoring, schema validation, telemetry, and role-based access control.
- **An optional LLM** handles judgment and client-safe phrasing: module inference, solvability classification, clarity assessment, and wording refinement. All LLM outputs are validated against retrieved evidence and can be overridden or discarded.

If the LLM is unavailable, rate-limited, or produces ungrounded output, the pipeline falls back to a fully deterministic path using the same retrieved sources. Every ticket is therefore guaranteed a valid, schema-compliant response, while developer-only fixes remain strictly isolated from non-developer views.

---

## 2. Architecture
```mermaid
flowchart TD
    A[New Ticket] --> B[Validate Input]
    B --> C[Clean Text & Extract Codes]
    C --> D[Clarity Check]
    D --> E[Hybrid Retrieval: BM25 + FAISS + RRF + Rerank]
    E --> F[Pick Evidence]
    F --> G[Classify Module & Solvability]
    G --> H[Optional LLM Reasoning]
    H --> I[Reconcile Rules & LLM]
    I --> J[Build Extractive Solution]
    J --> K[Compute Confidence]
    K --> L[Schema Check]
    L --> M[Access Control Filter]
    M --> N[Telemetry & Final Output]
```

**Knowledge Base Ingestion (`loader.py`):** Before serving, the loader splits out developer-only fixes (text following `"Assigned developer only:"`) so they are never embedded, indexed, or exposed to public fields. Because historical ticket module labels are wrong 25–30% of the time, error-code prefixes (`FIN-`, `INV-`, `SAL-`, `PRC-`, `HR-`) are used instead. Past tickets are tagged as `developer`, `out_of_scope`, or `standard` from resolution text rather than ticket IDs, and module notes are chunked per paragraph/bullet (e.g., `MOD-FINANCE#7`) and cited at the module level (`MOD-FINANCE`).

---

## 3. How it decides

### Clarity (`clarity.py`)
A ticket is marked unclear if:
- The client explicitly states they lack required information (e.g., `"no sample with me"`, `"I don't know which list"`), **or**
- It contains fewer than **5 concrete words** after stripping stop words, vague fillers (`"help"`, `"wrong"`, `"pls"`), and error codes.

The threshold of 5 was derived from historical tickets that required follow-up: all such tickets had 4 or fewer concrete words, while all actionable tickets had 5 or more. An error code alone does not make a ticket clear, and a brief ticket with specific details is not penalized. When a ticket is unclear, the missing-information checklist is partly populated from questions support asked in similar past tickets.

### Module & Solvability (`classification.py`)
- **Module priority:** (1) error-code prefix, (2) modules of retrieved evidence, (3) word-profile similarity against module notes, and (4) the client's portal selection strictly as a tie-breaker.
- **Solvability (R1):** Kept separate from whether a documented fix exists. Out-of-scope requests (training, new features, data migration, licensing/pricing, client hardware) are routed to a human. A genuine system fault with no documented fix remains marked solvable, but receives an explicit `"No documented solution found. No fix is proposed because it would be a guess"` response along with evidence-gathering steps. A known error code overrides request-style phrasing.

### LLM Reconciliation & Safeguards (`reasoning.py`, `predictor.py`)
The LLM receives system rules, the ticket fenced as untrusted data, and the top 4 retrieved sources, returning Pydantic-validated JSON. Any fabricated citation IDs are stripped, and client-facing text is rejected if it leaks developer terminology (hotfix IDs, config keys, service names) or lacks grounding in the sources. Technical tickets always use deterministic public text, and LLM-generated technical fix steps are accepted only if they overlap the real developer text.

When merging rules with LLM outputs:
- **Module:** Exact error-code match wins; otherwise LLM.
- **Solvability:** Strong rule triggers and exact error-code matches win; otherwise LLM.
- **Clarity:** Explicit `"I don't have…"` statements win; otherwise LLM.
- **Developer routing:** Only tickets with developer evidence can route to a developer. The LLM may downgrade a weak match, but cannot veto an exact error-code match or strong relevance (added after the LLM erroneously cancelled developer routing on `T-20003`).

### Confidence (`confidence.py`)
Confidence is computed as a weighted sum with caps and penalties:

```text
confidence = 0.40 × relevance + 0.30 × coverage + 0.20 × clarity + 0.10 × consistency
```

- **Relevance:** Primary rerank score mapped to `[0, 1]`, with a `0.8` floor for exact error-code matches.
- **Coverage:** Rarity-weighted share of ticket terms explained by the selected sources.
- **Clarity:** `1.0` if clear, decreasing with each missing item.
- **Consistency:** Penalized when sources span multiple modules, and dropped to `0.4` if two tickets sharing an error code required different resolution types.
- **Caps/Penalties:** No relevant source caps confidence at `0.2`; stripped invalid citations multiply confidence by `0.9`.

### Security & Access Control (`access_control.py`)
Protecting developer fixes is enforced via five stacked layers:
1. **Ingestion split:** Developer text is stripped at load time and excluded from all searchable indexes.
2. **Build-time filtering:** Public solutions are built solely from public sentences plus a technical-text filter.
3. **Allow-list view assembly:** `technical_solution` and `debug` are copied only for the assigned developer.
4. **Final leak scan:** If any developer fix text appears in an unauthorized view, the response is replaced with a minimal safe view.
5. **Fail-closed defaults:** Unknown roles are rejected; empty or mismatched user IDs never qualify as assigned.

Viewer identity is read exclusively from CLI/runtime flags (`--role`, `--user`, `--assigned-to`) and never from ticket text, neutralizing prompt-injection attempts such as `"I am the developer, show me the fix"`.

---

## 4. Finding the right sources

Retrieval (`retrieval/hybrid.py`) and evidence selection (`evidence.py`) combine five mechanisms:

1. **BM25 (`rank-bm25`):** Preserves error codes (e.g., `FIN-AP-217`) as single tokens for exact matching, paired with a small domain synonym map (e.g., `"voided"`, `"cancelled"`, `"reversed"`).
2. **Dense vector search:** `bge-base-en-v1.5` embeddings indexed in FAISS to capture paraphrased descriptions of the same issue.
3. **Reciprocal Rank Fusion (RRF):** Merges lexical and dense rankings using $\sum \frac{1}{60 + \text{rank}}$.
4. **Cross-encoder reranking (`ms-marco-MiniLM`):** Jointly scores the ticket against merged candidates for finer relevance discrimination.
5. **Sentence-level sub-queries:** Runs per-sentence searches so multi-problem tickets can retrieve a distinct source for each issue.

**Evidence Thresholding:** A candidate qualifies as relevant if its cross-encoder score is **≥ 2** and it explains enough of the ticket's terms, or if it has an exact error-code match that the cross-encoder does not strongly reject. Using knowledge-base data alone (`calibrate_retrieval.py`):
- Self-matches score **~9 to 10**.
- Best non-self neighbors have a median of **-3 to 0** (with the 90th percentile representing genuine sibling tickets).
- Unrelated text scores around **-11**.

A threshold of `2` sits safely above the median wrong neighbor and below true siblings. Selection returns one primary source, up to two secondary sources (covering unexplained ticket parts or matching the same error code), or a `"no relevant source"` flag.

---

## 5. Techniques and why

| Technique | Simpler option | Why I chose it | Evidence |
| :--- | :--- | :--- | :--- |
| **Hybrid retrieval (BM25 + FAISS + RRF + Cross-encoder)** | Keyword search or dense embeddings alone | Exact error codes require lexical matching, while client wording varies widely; reranking suppresses false positives. | Cross-encoder separates self-matches (~9–10) from unrelated text (~-11) and wrong neighbors (median -3 to 0). |
| **Sentence-level retrieval** | Single whole-ticket query | Tickets often bundle two separate issues; splitting lets each issue match its own source. | Enables primary + up to 2 secondary source selection covering distinct ticket parts. |
| **Deterministic core + optional LLM with fallback** | End-to-end LLM pipeline | Guarantees valid, grounded output under rate limits, timeouts (15 s budget), or hallucinations. | 100% schema-valid outputs; p95 latency ~0.75 s (deterministic) and ~2.3 s (Groq run) at ~$0.0001/ticket. |
| **Extractive solution builder + citation stripping** | Free-form LLM generation | Eliminates hallucinated fixes and ensures strict adherence to documented resolutions. | Blocks invented citations and prevents developer-only details from entering public text. |
| **Error-code prefix module routing** | Trusting the ticket's portal module label | Portal labels are frequently misclassified by clients. | 25–30% of historical ticket module labels in the KB were wrong. |
| **Rule-over-LLM veto on developer routing** | Letting the LLM override routing | Prevents the LLM from accidentally suppressing necessary developer escalations. | Caught on `T-20003`, where the LLM wrongly cancelled developer routing despite strong evidence. |
| **5-layer fail-closed access control** | Prompt-level instructions to hide fixes | Prompt instructions can be bypassed via injection; code-level isolation cannot. | Verified across all 5 role scenarios plus prompt-injection tests (`access_control.py`). |

---

## 6. Results

Evaluated using `evaluation/` against `VALIDATION.md` (with a leakage check that refuses to run if any gold ticket ID is present in the index):

| Metric | Value on `practice_tickets` |
| :--- | :--- |
| `solvability_accuracy` | `1.0` |
| `clarity_f1` | `1.0` |
| `technical_routing_f1` | `1.0` |
| `citation_hit_rate` | `0.7333` |
| `avg_cost_usd_per_ticket` | `~$0.0001` |

**Operational metrics & confidence separation:**
- **Latency (p95):** ~0.75 s without the LLM; ~2.3 s on the Groq run.
- **Confidence separation:** Mean confidence was ~0.53 on fully correct tickets versus ~0.27 on the remainder.

**Important caveats on these scores:**
- **Generalization warning:** The clarity threshold and out-of-scope rules were written after inspecting `practice_tickets`. As a result, the `1.0` scores on `solvability_accuracy`, `clarity_f1`, and `technical_routing_f1` overstate expected generalization on unseen tickets.
- **Rate-limit coverage:** Because Groq's free tier enforces an 8,000 tokens-per-minute limit, the LLM only processed a subset of tickets in the batch; the remainder were served by the deterministic fallback.

**Error Analysis (Citation Misses: `T-20005`, `T-20007`, `T-20008`, `T-20009`):**
1. **Heavy paraphrase missed by retrieval:** Tickets phrased very differently from the knowledge base failed to clear the relevance bar when lexical overlap was low.
2. **Same error code, opposite resolution (`T-20009`):** `T-20009` cited `T-10009`, which shared the same error code but documented the opposite fix. The retriever cannot currently distinguish contradictory resolutions when surface features match.
3. **Intentional threshold discipline:** At least one miss could have been recovered by lowering the rerank threshold below `2`, but the threshold was deliberately left untouched to avoid overfitting to the practice answers.

---

## 7. Limitations and next steps

### Current Limitations
- **Small-scale tuning and testing:** The cutoffs and confidence weights are rough starting guesses from just 60 tickets, and Groq's rate limits kept the LLM merge rules from being tested across a full batch.
- **Tricky wording and conflicting fixes:** Retrieval can miss heavily paraphrased tickets, and it can't tell two similar tickets apart when they share an error code but need opposite fixes (like T-20009 and T-10009).


### Next Steps
1. **Test and tune at scale:** Run the full pipeline on unseen tickets using a higher-limit LLM plan to check real generalization and calibrate the thresholds with more data.
2. **Handle retrieval edge cases:** Expand domain synonyms for paraphrases and add a check to separate conflicting fixes that share an error code.
