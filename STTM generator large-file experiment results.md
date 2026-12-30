# STTM generator: large-file experiment results

Dec 30, 2026

## Decision

**Current mappings do not need partitioning.** In normal mode (templates on), one generator call covered 96–99.7% of all rows on every file, and 15 of 18 runs covered at least 90% of model rows. The largest file has 22 model rows, and the slowest call took 22 s.

## Setup

- **Files:** the six supported mappings with the most rows.

| Layer | File | Rows | Template rows | Model rows |
| --- | --- | --- | --- | --- |
| Bronze→Silver | jira\_epic | 88 | 67 | 22 |
| Bronze→Silver | jira\_prodmod | 74 | 53 | 22 |
| Bronze→Silver | jira\_story | 81 | 63 | 19 |
| Silver→Gold | jira\_epic | 95 | 86 | 9 |
| Silver→Gold | jira\_prodmod | 83 | 72 | 12 |
| Silver→Gold | jira\_story | 92 | 77 | 15 |

- **Run:** all rows in one generator call, then today’s pipeline (validate, item repair, review, review repair, re-check). No partitioning, no gap-fill.
- **Two modes, 3 runs per file each:** templates on (production: code writes direct, rename and table-level checks) and templates off (the model writes every check).
- **Model rows** are the rows code templates cannot check, such as casts, regex, custom functions, CASE logic and lookups.

## Results with templates on

All 18 runs published. Coverage counts a row as covered when it has a valid check or a reasoned skip.

Means of 3 runs:

| File | All-row coverage after repair (%) | Rows silently skipped | Published | Slowest call (s) |
| --- | --- | --- | --- | --- |
| B→S epic | 97.7 | 2.0 | 3/3 | 22 |
| B→S prodmod | 98.6 | 0.3 | 3/3 | 19 |
| B→S story | 99.6 | 0.7 | 3/3 | 18 |
| S→G epic | 99.7 | 0.7 | 3/3 | 18 |
| S→G prodmod | 99.6 | 0.0 | 3/3 | 13 |
| S→G story | 99.6 | 1.3 | 3/3 | 18 |

Model rows only:

| File | Model-row coverage after repair, runs 1 / 2 / 3 (%) | Rows silently skipped per run | Model-check depth (/10) | Model checks shallow | Slowest call (s) |
| --- | --- | --- | --- | --- | --- |
| B→S epic | 73 / 100 / 100 | 0–6 | 6.9 | 0% | 22 |
| B→S prodmod | 86 / 100 / 100 | 0–1 | 6.1 | 28% | 19 |
| B→S story | 100 / 100 / 95 | 0–2 | 9.5 | 0% | 18 |
| S→G epic | 100 / 100 / 89 | 0–2 | 3.2 | 54% | 18 |
| S→G prodmod | 100 / 92 / 100 | 0 | 4.3 | 43% | 13 |
| S→G story | 93 / 93 / 100 | 0–4 | 5.1 | 38% | 18 |

- **Three runs fell below 90%:** B→S epic run 1 (the model skipped 6 rows in that run only), B→S prodmod run 1 (the model used the Gold epic table in a prodmod check), and S→G epic run 3 (1 of 9 rows).
- **Hallucinations:** 0.3–2 per run, mostly unknown columns; no unknown tables.
- **Depth is reported for model-written checks only.** Code-template checks score 0.9/10 because a direct-copy check is simple by design, and including them hides the model’s quality.
- **Silver→Gold checks are weaker** (mostly null-only or join-only) because the STTMs give no join key for the lookup columns, so the model cannot compare values.

## Templates on vs off

With templates off, the model skipped most simple rows; with templates on, it covered nearly everything. Means of 3 runs.

| File | All-row coverage after repair, on / off (%) | Rows silently skipped, on / off | Published, on / off | Slowest call, on / off (s) |
| --- | --- | --- | --- | --- |
| B→S epic | 97.7 / 19.7 | 2.0 / 64.7 | 3/3 / 2/3 | 22 / 18 |
| B→S prodmod | 98.6 / 97.3 | 0.3 / 17.7 | 3/3 / 3/3 | 19 / 48 |
| B→S story | 99.6 / 71.2 | 0.7 / 19.7 | 3/3 / 2/3 | 18 / 46 |
| S→G epic | 99.7 / 32.6 | 0.7 / 64.0 | 3/3 / 2/3 | 18 / 51 |
| S→G prodmod | 99.6 / 28.9 | 0.0 / 78.7 | 3/3 / 2/3 | 13 / 39 |
| S→G story | 99.6 / 40.9 | 1.3 / 32.3 | 3/3 / 3/3 | 18 / 47 |

- **Templates off, the model sampled instead of covering every row.** Its skip notes said it wrote checks for “representative” direct mappings. Skipped rows were spread through the file, and output stayed far below the 20k-token limit, so this was not truncation.
- **Direct rows were skipped most:** 51% of direct rows in Bronze→Silver and 66% in Silver→Gold went unchecked.
- **Templates off also nears the 60 s gateway limit:** the slowest call took 51 s while writing only 15–57 checks.
