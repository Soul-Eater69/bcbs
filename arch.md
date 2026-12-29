# STTM generator: partition design

Dec 29, 2026

## Decision

**Up to 60 model rows go in one call. Above 60, the mapping is split into `ceil(rows / 60)` even partitions.** For example, 140 rows become 3 partitions of about 47.

- **Model rows** are the rows left after code templates cover the simple checks (V01–V05, V16a/b, direct and rename V16c).
- **Why 60:** at 60 rows, 9 of 9 runs published, 0.4% of checks were wrong and 90% of rows were covered. At 80 rows, coverage fell to 58%.
- **Nothing changes today:** the largest file has 22 model rows, so it still runs in one call.

## Flow

```mermaid
flowchart TD
    P["Plan partitions<br/>units, owners, context"]
    G1["Generate partition 1"]:::llm
    G2["Generate partition 2"]:::llm
    G3["Generate partition 3"]:::llm
    M["Merge<br/>owner wins, dedupe"]
    V["Validate"]
    IR["Item repair<br/>failing items only"]:::llm
    GF["Gap-fill<br/>rows with no check"]:::llm
    R1["Review partition 1"]:::llm
    R2["Review partition 2"]:::llm
    R3["Review partition 3"]:::llm
    C["Consistency checks<br/>across partitions"]
    RR["Repair + re-check<br/>flagged items only"]:::llm
    PUB{"Every partition ≥ 90%<br/>and key/join checks valid?"}
    OK["Publish"]
    FAIL["Fail, keep good partitions as draft"]

    P --> G1 & G2 & G3
    G1 & G2 & G3 --> M
    M --> V --> IR --> GF
    GF --> R1 & R2 & R3
    R1 & R2 & R3 --> C --> RR --> PUB
    PUB -- yes --> OK
    PUB -- no --> FAIL

    classDef llm fill:#cce3fd,stroke:#2f6fdb,stroke-width:2px;
```

Blue boxes are LLM calls; white boxes are code.

LLM call · Code, no LLM\
Plan partitions · units, owners, context\
Generate partition 1 · Generate partition 2 · Generate partition 3\
Merge · owner wins, dedupe\
Validate\
Item repair · failing items only\
Gap-fill · rows with no check\
Review partition 1 · Review partition 2 · Review partition 3\
Consistency checks · across partitions\
Repair + re-check · flagged items only\
Publish or fail · coverage ≥ 90%, critical OK

Generation and review run once per partition, in parallel (at most 3 at a time for now). Everything else runs once on the merged set.

## Planner (code, no LLM)

1. **Group:** rows whose transformations use each other’s columns form a unit. A unit is never split.
2. **Share:** the business key, surrogate key, joins and lookups go to every partition as read-only context.
3. **Pack:** place units largest first, each into the partition with the fewest rows.

Example from the epic Bronze→Silver STTM:

```
Unit A: summary, description, successCriteria, searchText, descriptionTokens
        (searchText uses the first three; descriptionTokens uses description)
Unit B: sprints, sprintsLatest
Unit C: fixVersions
Unit D: jiraUrl   Unit E: id   (both use key, which is shared)
Shared context in every partition: key, join to bronze
```

Matching is by column name, so an alias can be missed. Gap-fill and the consistency checks catch it.

## Before generation

Code sets the facts every partition must agree on: business key, target layer, full table names, load mode, and any choice the user already made. If one is unclear, the agent asks the user first. Otherwise two partitions could pick different keys.

## Each partition

One generator call with today’s prompt, plus: the rows to write checks for, the rows to read only, and the shared facts. Table-level checks are written once by code templates, not by partitions.

## Merge (code)

| Rule | What it does |
| --- | --- |
| Ownership | Keep a check only from the partition that owns the row; log the rest |
| Item IDs | Include the row, e.g. `V06:r22:resolutiondate`, so IDs can’t clash |
| Conflicts | Same ID twice: keep the owner’s version |
| Table-level checks | Taken once from templates |
| Provenance | Each check records its partition |

## After merge

1. **Validate** (code), **repair** failing items in one call, **validate** again.
2. **Gap-fill:** one call for rows with no check and no reasoned skip. This fixes the model stopping early.
3. **Review** per partition, at most 60 checks each, because the reviewer found fewer problems on large sets. Then review repair and re-check. Open findings become warnings.
4. **Cross-partition checks** (code): the same column checked twice, different keys or joins, duplicate target columns.

## Publish rule

| Problem | Result |
| --- | --- |
| Partition returns bad output | Retry once; if it fails again, its rows are listed as not generated |
| Check still invalid after repair | Drop it; list it as not generated, with the reason |
| Check can never fail (`WHERE 1 = 0`, constant count) | List as not checked, with the reason |
| Reviewer finding still open | Keep the check, show a warning |

**Publish only when every partition has at least 90% coverage and no table-level, key or join check is invalid.** Coverage per partition = owned rows with a valid check or a reasoned skip ÷ owned rows. Dropped checks, missing rows and the rows of a failed partition count as not covered. Normal runs scored 91–96%.

```
P1: 46 / 47 = 98%  ✓
P2: 44 / 47 = 94%  ✓
P3: 38 / 47 = 81%  ✗
```

If a partition is below 90%:

1. Gap-fill that partition only, for its missing rows.
2. Still below 90%: regenerate that partition once.
3. Still below 90%: the run fails and nothing is published. The other partitions are kept as a draft, and the user is told which columns are missing and why.

```
59 checks published
⚠ Not generated (1)
  V09 workName: SQL used table 'idp_master.bronze', which is not in the mapping
```

## Changes after publish

The agent works out which columns a request touches. Code regenerates only the partitions that own those columns, keeps the rest, then validates.

| Tool | What it does |
| --- | --- |
| `get_state(columns?, items?, include?)` | Read only: rows, checks, shared facts, warnings, history |
| `apply_change(changes, decisions?, mapping_edits?)` | Actions `add`, `revise`, `regenerate`, `remove`, `restore` on columns, check IDs or `"all"`; code validates |
| `publish()` | Reviews changed checks only, runs the publish rule, publishes |

| Request | What happens |
| --- | --- |
| “Fix the `resolutiondate` check” | Revise one check; one partition |
| “Drop the `sprintsLatest` check” | Remove; no model call |
| “Use `id` as the key, not `key`” | Change the shared fact; regenerate all partitions |
| “Undo that” | Restore the previous version; no model call |

## Stored plan

The partition plan is saved in the JSON sidecar, so each check can be traced to its partition and regenerated later. A single-call run stores one partition.

```json
{"partition_plan": {"cap": 60,
   "shared_decisions": {"business_key": "key", "layer": "silver"},
   "partitions": [{"id": "p2", "owned_rows": ["r22", "r23"], "context_rows": ["r1", "r12"]}]},
 "items": [{"item_id": "V06:r22:resolutiondate", "partition": "p2"}]}
```

## Budget

With N partitions a run makes about 2N + 4 model calls (3 partitions: about 10; today: about 5). New limits: at most 2N + 5 calls, a total output-token cap, and an overall request timeout. Per-call limits stay as they are.

## Architecture

```mermaid
flowchart TD
    U["User<br/>STTM CSV or a change"] --> S["Supervisor<br/>routes STTM requests"]
    S --> A["STTM deep agent<br/>decides what to change and when"]:::agent
    A --> T1["get_state<br/>reads the stored file"]
    A --> T2["apply_change<br/>edits a draft; code validates"]
    A --> T3["publish<br/>finishes the change"]

    subgraph PL["Pipeline (code + LLM calls)"]
        direction LR
        PN["Planner<br/>units, shared rows, pack"] --> GN["Generate per partition<br/>parallel, up to 60 rows each"]
        GN --> MG["Merge<br/>owner wins, row in item ID"]
        MG --> VR["Validate and repair<br/>plus one gap-fill call"]
        VR --> RV["Review per partition<br/>plus cross-partition checks"]
        RV --> RL["Publish rule<br/>90% per partition, keys valid"]
    end

    T2 -- "affected partitions only" --> GN
    T3 -- "review + rule" --> RV
    RL -- "only if it passes" --> ST["Stored output<br/>Blob: skill .md + JSON sidecar with partition plan<br/>Azure SQL: file_records"]
    T1 -. reads .-> ST

    classDef agent fill:#cce3fd,stroke:#2f6fdb,stroke-width:2px;
```

User · STTM CSV or a change\
Supervisor · routes STTM requests\
STTM deep agent · decides what to change and when\
get\_state · reads the stored file\
apply\_change · edits a draft; code validates\
publish · finishes the change\
affected partitions only\
review + rule\
Pipeline (code + LLM calls)\
Planner · units, shared rows, pack\
Generate per partition · parallel, up to 60 rows each\
Merge · owner wins, row in item ID\
Validate and repair · plus one gap-fill call\
Review per partition · plus cross-partition checks\
Publish rule · 90% per partition, keys valid\
only if it passes\
Stored output · Blob: skill .md + JSON sidecar with the partition plan · Azure SQL: file\_records

The agent only chooses the change and when to finish. Review and the publish rule always run in code, so nothing is published unless it passes.
