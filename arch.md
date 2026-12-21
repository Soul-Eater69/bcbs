# STTM Validation Skill Generator: Architecture and Flow

**Scope:** proof of concept. How DELIA turns an uploaded STTM (source-to-target mapping) into a validation skill that Databricks Genie uses to build a data-validation notebook.

---

## 1. What it does

| Input | Output |
|---|---|
| An STTM CSV uploaded to DELIA chat, plus a plain-language request ("generate the validation skill for epic, skip null checks") | A Markdown **validation skill** file that Genie reads to generate a PySpark validation notebook, saved and returned as a download link |

The validation skill tells Genie **exactly which checks to run** on the target table (row counts, key uniqueness, transformation recomputation, lookups, value drift…), with a ready Spark SQL query for each, and a fixed 16-field result record per check.

---

## 2. Why we changed the design

The first version asked one LLM call to write the **entire skill file** as a single long Markdown document from one large instruction file.

| Observation (10 full-size test runs) | Cause |
|---|---|
| 0 of 10 runs passed review | One very long output; too many instructions at once |
| Invented joins, wrong source tables, hard-coded PASS results | The model was guessing structure and plumbing it should not own |
| Checks included or skipped for the wrong reasons | No per-check structure to validate |
| Failures were all-or-nothing | One bad section meant regenerating the whole file |

**Design principle for the new version:**

> Code does everything predictable. The LLM only does the parts that need judgment, and returns them in a fixed structure that code can check.

---

## 3. Where STTM sits in DELIA

```mermaid
flowchart TD
    U[User message + STTM CSV] --> MS[Message service<br/>parses CSV into an STTM run]
    MS --> R[Router / supervisor<br/>LLM picks the right sub-agent]
    R --> IA[Impact analysis agent]
    R --> G[General agent]
    R --> S[STTM agent<br/>LLM: conversation + clarifying questions]
    S -->|inspect_file| RUN[(STTM run<br/>parsed rows, per request)]
    S -->|generate_items| P[Generation pipeline<br/>fixed steps]
    P --> ST[(Blob storage + SQL<br/>skill file + check items)]
    P --> S
    S --> RESP[Responder<br/>answer + download link + warnings]
```

| Component | Role |
|---|---|
| **Message service** | Parses the CSV once per request and attaches it to the request |
| **Router / supervisor** | Decides which sub-agent handles the request |
| **STTM agent** | Talks to the user, asks clarifying questions, turns the conversation into a short structured set of instructions, then calls the pipeline |
| **`inspect_file` tool** | Lets the agent look at slices of the parsed mapping |
| **`generate_items` tool** | Runs the fixed generation pipeline (below) |
| **Storage** | Saves the skill file and its structured check items for later revisions |
| **Context search** (DELIA pre-step) | Searches DELIA's knowledge sources before routing. **Skipped for STTM requests** (an STTM file is attached, or STTM is waiting for the user's answer): the STTM agent works only from the uploaded mapping |

---

## 4. The generation pipeline (inside `generate_items`)

A **fixed sequence**, not an open-ended agent loop. Every step has a bounded number of attempts.

```mermaid
flowchart TD
    A[Check request context<br/>code] --> B[Generate checks<br/>LLM, structured output]
    B --> C{Validate every check<br/>+ coverage<br/>code}
    C -->|all pass| E[Build skill file<br/>code]
    C -->|problems| D[One repair<br/>LLM, flagged checks only]
    D --> C2{Validate again<br/>code}
    C2 -->|pass| E
    C2 -->|still failing| X[Stop: clear error to user<br/>nothing published]
    E --> F[Review<br/>LLM: is anything false?]
    F -->|no findings| H[Save + return link]
    F -->|findings| G[One repair<br/>LLM, flagged checks only]
    G --> C3{Validate<br/>code}
    C3 -->|pass| F2[Re-check the same findings<br/>LLM]
    C3 -->|repair broke a check| K[Keep the earlier valid check<br/>finding becomes a warning]
    K --> W
    F2 -->|fixed| H
    F2 -->|still open| W[Save + return link<br/>with warnings shown to user]
```

**Limits:** at most 5 LLM calls per generation (generate, repair, review, repair, re-check). A clean run uses 2.

### Step by step

| # | Step | Who | What it does |
|---|---|---|---|
| 1 | Check request context | Code | Reads tables, schemas and layer from the mapping itself; checks the agent's decisions (business keys, notes) against the mapping (see §5) |
| 2 | Generate checks | LLM | Decides which V-checks apply to each table/column and writes each as a **structured item** (see §6) |
| 3 | Validate checks + coverage | Code | Checks facts: SQL parses, read-only, real table/column names only, no placeholders, cited mapping rows exist, required result columns present, required checks covered or explicitly skipped |
| 4 | Repair (once) | LLM | Receives only the flagged checks and the exact errors; returns only the fixed checks |
| 5 | Build the skill file | Code | Writes all fixed sections from templates and inserts the checks |
| 6 | Review | LLM | Answers one question per check: does anything contradict the mapping? Every finding must quote the exact text |
| 7 | Repair + re-check (once) | LLM | Fixes only flagged checks, then re-checks only those findings |
| 8 | Save and return | Code | Saves the file and its items; returns the download link, plus any open review findings as warnings |

---

## 5. Facts vs decisions: how the agent and code work together

Real mappings vary endlessly, so code does not try to interpret them case by case.

| Code | STTM agent (LLM) | User |
|---|---|---|
| Supplies **facts** about the mapping: key flags, missing source columns, transformations, rows with no target | **Interprets** the facts and decides: business keys, surrogate keys, what is unclear | Asked **only** when the agent is genuinely unsure |
| **Checks** the agent's decisions against the mapping (columns exist, pairs match real rows) | Corrects its decision when a check fails, or asks the user | Answers in plain language |

**Example.** A mapping flags `id` as a key, but `id` has no source column and is computed as `hash_key(key,'md5')`; `key` maps directly from the source.

1. Code reports these facts to the agent.
2. The agent decides: `id` is a generated (surrogate) key; the business key is `key → key`.
3. Code confirms `key → key` exists in the mapping.
4. Generation uses `key` for uniqueness and reconciliation checks, and adds a hash check (V12) for `id`.

No question is needed. If the agent's decision had failed a check, the error would go back to the agent (not to the user), and the agent would correct it or ask a clear question.

---

## 6. What the LLM produces: one item per check

The LLM no longer writes Markdown. It returns a validated list of check items:

```json
{
  "item_id": "V09:is_backlog",
  "check_id": "V09",
  "table": "gold.epic",
  "columns": ["is_backlog"],
  "why": "CASE on status and sprint name (row 43)",
  "joins": [{ "left": "epic.sprintsLatest", "right": "sprint.sprintId", "source_row": 38 }],
  "rule": "is_backlog = 'Yes' when status is To Do / Analysis / Ready and no sprint is assigned",
  "sql": "SELECT COUNT(*) AS records_checked, SUM(CASE WHEN ... THEN 1 ELSE 0 END) AS records_failed FROM ...",
  "pass_condition": "records_failed = 0"
}
```

| Rule | Reason |
|---|---|
| One item per check type per column; per-table checks once per table | Short SQL, precise retries, precise results in Genie |
| Every SQL returns `records_checked` and `records_failed` | Fills the standard result record with no guessing |
| Every join cites a real mapping row | Joins can be traced to the mapping, not invented |
| Skipped checks need a reason | Coverage is explicit and reviewable |

---

## 7. Who does what: code vs LLM

| Part of the skill file | Written by |
|---|---|
| Title, project, layer, source and target tables, keys | Code (templates) |
| Environment setup, catalogs, run ID | Code |
| The 16-field result record | Code |
| Instructions for Genie on how to run the skill | Code |
| **Which checks apply, and the check logic + SQL** | **LLM** |
| Skipped checks and gaps | Code, from the LLM's skip reasons |
| Assumptions and open questions | Code, from the LLM's output |

| Quality gate | Type | Blocks the run? |
|---|---|---|
| Item validation (facts about each check) | Code | Yes, after one repair |
| Coverage (required checks present or skipped) | Code | Yes, after one repair |
| Review (does anything contradict the mapping?) | LLM | No: open findings are published as warnings |

**Line we hold:** code only blocks on facts that are true or false regardless of how the SQL is written (does it parse, do the names exist, is it read-only). How a query is structured and whether the logic is right are judged by the reviewer.

---

## 8. Validation check catalogue (summary)

| Group | Checks | Applies when |
|---|---|---|
| Always | V01 tables exist · V02 schema · V03 row counts (by load mode) · V04 key unique / not null · V05 required columns · V16a/b/c missing keys, orphans, value drift · V_LAST system fields | Every mapping |
| Conditional | V06 dates/timestamps · V07 JSON / date keys · V08 renames and lookups · V09 calculations and CASE · V10 multi-table joins · V11 fact coverage · V12 hash keys · V13 string-to-number casts · V14 COALESCE defaults · V15 allowed CASE outputs | The mapping contains that kind of transformation |
| Unclear logic | V_CUSTOM | Written only if the logic is clear; otherwise skipped and listed as a gap |

---

## 9. Conversations and follow-up requests

Users refine results over several messages ("don't include null checks", "only validate is_backlog", "add null checks back").

```mermaid
sequenceDiagram
    participant U as User
    participant A as STTM agent (LLM)
    participant P as Generation pipeline
    participant S as Storage
    U->>A: "Generate the skill"
    A->>P: mapping + instructions: none
    P->>S: save skill file + check items
    P-->>A: link
    A-->>U: link
    U->>A: "Don't include null checks"
    A->>A: update instructions: exclude V05 (user request)
    A->>P: mapping + instructions + previous check items
    P->>S: save new version
    P-->>A: link (V05 listed as skipped: user request)
    A-->>U: link
```

| Design choice | Effect |
|---|---|
| The STTM agent turns the conversation into a short **structured instruction list** (exclusions, scope, notes) | Every step (generator, coverage check, reviewer) follows the same user decisions without reading the whole chat |
| Previous results are passed as **compact check items**, not the full Markdown | Revisions stay small and precise |
| Raw chat history stays with the agent only | Input size stays flat as the conversation grows |
| The agent asks its questions **before** building, then builds and publishes in one go | No half-finished work has to be carried between messages |
| Each published version saves its check items and the user's decisions next to the skill file | A later change ("skip null checks") starts from the last published version and only touches what changes |

**Effect on input size** (50-row mapping, measured offline):

| LLM call | Before | After |
|---|---|---|
| Reviewer | ~85k tokens (over the 64k limit) | ~19k |
| Generator (revision) | ~52k | ~28k |
| Validation repair | ~63k | ~4k |
| Reviewer repair | ~66k | ~10k |
| Re-check | ~86k (over limit) | ~9k |

---

## 10. Failure behaviour

| Situation | Result for the user |
|---|---|
| Missing or inconsistent request context | Clear message or clarifying question; nothing generated |
| Agent's key decision doesn't match the mapping | Returned to the agent, which corrects it or asks the user a clear question |
| Checks still invalid after one repair | Run stops with the exact checks and reasons; nothing published |
| Review findings still open after one repair | Skill published, with the open findings shown as warnings |
| Reviewer-requested repair breaks a check | The earlier valid check is kept; the finding is shown as a warning |
| Output too large or truncated | Run stops with a clear message |
| Storage failure | Run stops; partial uploads are rolled back |

Nothing is ever published silently with known validation errors.

---

## 11. Current status

| Area | Status |
|---|---|
| Structured generation, validation, review and repair | Implemented; the previous single-output version has been retired |
| Agent decides keys from mapping facts; code checks decisions | Implemented; live testing in progress |
| Context search skipped for STTM requests | In progress |
| Context and token reduction | Implemented; all calls fit the input budget in offline measurement |
| Multi-turn instructions | Implemented; live multi-turn testing in progress |
| Live runs on real mappings | Ongoing; validator rules are being tuned to accept all valid SQL styles |
| Code cleanup | Audit complete; cleanup in progress in small, tested batches |

### Next steps

1. Complete live multi-turn testing (generate → exclude a check → restore it).
2. Re-run the full-size mapping set and compare against the original 10-run baseline.
3. Finish the cleanup batches and trim the generator instructions.
4. Enable batching for very large mappings if output size requires it.

### Next iteration (designed, not yet built): the STTM agent as the generator

To handle open-ended user corrections ("rows 12–13 are lookups from Gold", "remove these rows"), the STTM agent will build the checks itself, using tools, while code keeps every guarantee.

```mermaid
flowchart LR
    A[STTM agent<br/>LLM] -->|edit_spec| SP[(Spec<br/>mapping + user decisions)]
    A -->|write_items / get_items| DR[(Draft checks)]
    A -->|validate_draft| V[Code checks]
    A -->|review_draft| RV[Reviewer<br/>separate LLM]
    A -->|publish| PB{Gate<br/>validated + reviewed?}
    PB -->|yes| ST[(Skill file + JSON)]
    PB -->|no| A
```

| Guarantee | How |
|---|---|
| Nothing unchecked is published | `publish` refuses unless the current draft passed validation and review |
| User corrections apply everywhere | the agent edits one spec (remove/update/add rows, set keys, notes); every check reads it |
| Bounded cost and time | caps on model calls, tool calls and repair rounds |
| Small context | drafts are stored outside the agent's conversation; tools return short summaries |

### Open questions for the mapping owners

| Question | Why it matters |
|---|---|
| Do `sprintsLatest` / `fixVersionsLatest` hold one ID or a list? | Determines how lookup checks join to the sprint and release tables |
| What are the actual load modes (append, merge, full) per table? | Drives the row-count check |
| Is the epic target a fact table? | Determines whether fact-coverage checks apply |
