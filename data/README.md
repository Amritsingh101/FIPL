# Data

All data is synthetic or anonymised. Modules: `finance`, `inventory`, `sales`, `procurement`, `hr_payroll`.

Our **knowledge base** has two parts: the module notes (section 1) and the past tickets with their solutions (section 2).

## 1. Module notes: `modules/<module>.txt`

There is one plain-text file per module. These are informal notes written by our support team. They are **not** official documentation: they follow no fixed format and are sometimes uncertain or incomplete ("not sure", "ask functional"). They describe what each module does, its main flows and the problems we commonly see. Read these first. You can use them as a knowledge source and cite them. Their IDs are `MOD-FINANCE`, `MOD-INVENTORY`, `MOD-SALES`, `MOD-PROCUREMENT` and `MOD-HR_PAYROLL`.

## 2. Past tickets (the knowledge base): `tickets/past_tickets.json`

The past tickets form the knowledge base that your system searches and cites. Each ticket includes the full solution that resolved it. The file is a JSON list with one object per ticket. Cite tickets by `ticket_id`. The tickets cover the five modules and also include some that are **not** standard support problems (for example training, hardware, licence questions and new project requests).

| Field | Meaning |
|---|---|
| `ticket_id`, `created_at`, `client_id`, `priority`, `module`, `subject`, `description`, `attachments_text` | The original ticket, with the same fields as a new ticket (see `schema/ticket_input.schema.json`). `module` is the module the client selected on the portal. It can be correct, wrong or empty, so do not rely on it. |
| `root_cause` | Why the problem occurred. |
| `solution` | The full written solution: what the problem was, what to do, who does it, and what to avoid. |
| `resolution_steps` | The same fix as a list of steps, with menu paths, roles and settings. |
| `error_codes` | Error codes seen in the ticket (may be empty). |
| `config_keys` | System settings involved (may be empty). |
| `resolved_by_role` | Who resolved the ticket: `functional`, `support` or `developer`. |
| `time_to_resolve_hours` | How long the ticket took to resolve. |

`error_codes` and `config_keys` can serve as links if you build a knowledge graph.

## 3. Practice tickets: `tickets/practice_tickets.json`

The practice set contains tickets with correct answers, for testing your system. These tickets are **not** part of `past_tickets.json`. Do not add them to your knowledge base, otherwise your results will look better than they are. **Compute `submission/metrics.json` on this file.** Each item has the following form:

```json
{"input": { ...a ticket, same fields as a new ticket... },
 "gold":  { ...the correct answers... }}
```

| `gold` field | Meaning |
|---|---|
| `solvable_by_ai` | True or false. True means the ticket is a standard support problem that the assistant should attempt to handle. It does **not** mean the data contains the answer: a genuine problem with no answer in the data is still true. Requests such as training or new features are false. |
| `is_clear` | True or false. |
| `module` | The correct module. |
| `requires_technical_team` | True if a developer is needed. |
| `relevant_source_ids` | The knowledge-base sources a good answer would use: past ticket IDs and/or module note IDs (may be empty). |
| `reference_solution` | A short correct answer written by our support team. |

## 4. Schemas: `schema/`

The schemas define the exact JSON formats. Your output must follow `prediction.schema.json`, and `metrics.json` must follow `metrics.schema.json`. Complete examples are in [`../examples/`](../examples/).
