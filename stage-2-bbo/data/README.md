# Local BBO data

## Module 14 reporting cutoff

The [Module 14 overview](../README.md) and strategy reflection use the fixed
[Week 3 notebook snapshots](#week-3-notebook-snapshots): **191 observations
through round 2**, with 12, 12, 17, 32, 22, 22, 32 and 42 rows for Functions 1–8.
The submitted Week 3 queries were selected from that evidence.

The accumulated data include the twelfth-query return. Week 5–10 snapshots
contain returns through rounds 4–9 respectively. Use the Week 3 snapshots
to reproduce the Module 14 decisions.

## Source data and recovery

The initial input and output `.npy` files were collected on 24 September 2026.
They are ignored by Git because access is course-restricted.

The layout and verification results below describe the local intake and
analysis records. A fresh checkout does not contain the starter archive,
source feedback, accumulated arrays or weekly CSVs. Restore authorised local
files or use the [historical recovery route](#recovering-earlier-snapshots)
before running the analyses.

The original `Initial_data_points_starter.zip` was retained unchanged at intake.
Restore its extracted files under `initial_data/function_1/` through
`initial_data/function_8/`, each containing `initial_inputs.npy` and
`initial_outputs.npy`. Keep these
original observations unchanged and store later accumulated observations separately.

Verified starting shapes:

| Function | Input rows | Dimensions |
| --- | ---: | ---: |
| 1 | 10 | 2 |
| 2 | 10 | 2 |
| 3 | 15 | 3 |
| 4 | 30 | 4 |
| 5 | 20 | 4 |
| 6 | 20 | 5 |
| 7 | 30 | 6 |
| 8 | 40 | 8 |

All arrays loaded with `allow_pickle=False`; outputs have shape `(rows,)`.
Values are finite, all input coordinates lie in `[0, 1)`, and input rows are
distinct within each function. There are 175 observations in total.

The local `import-verification-2026-09-24.json` records file hashes and checks.
See the [intake notes](../docs/module-12-intake.md) for the official data link and
submission rules. Do not add the supplied arrays to the repository.

## Current accumulated observations through round 12

The email received on 14 December 2026 at 02:19 GMT contained the twelve
cumulative rounds. Both attachments agree with the eleven earlier returns,
the sixteen result lines in the email body and the [reviewed Week 12 batch](../submissions/Week_12/submissions.txt).
F4, F6 and F7 improved. The arrays and CSVs now contain 22, 22, 27, 42, 32,
32, 42 and 52 observations, totalling **271**. The [Round 12 record](../submissions/round-12-results.json)
retains the hashes of the source files and evaluated batch.

With the authorised starter arrays and the twelve local round directories
restored, rebuild from the capstone repository root.

~~~powershell
.\run-python.ps1 stage-2-bbo/scripts/import_round_results.py --round 12
~~~

## Current-cohort refresh on 21 December 2026

Of 25 known repositories, nine changed, thirteen were unchanged, one was
empty and two were unavailable. This refresh covers the existing list.
The live discussion required sign-in. Six histories contributed 129 additional
scored records, bringing the audit to 470 validly formatted pairs.
Another 34 scored rows failed input checks and 104 inputs had no output.

The replacement log corrected 16 historical inputs across two full rounds.
For both rounds, the revised F1, F5, F7 and F8 inputs reproduce the reported
scores to within 1e−9. Both versions remain in the audit. A separate history
with 60 rows contains unresolved mismatches across these functions. Excluding
that history leaves **410 rows from five contributors** for comparisons before
coordinate checks. Each entrant–function–round appears once. Repeats in distinct rounds count separately.

The ignored folder `cohort/2026-12-21/` contains the branch audit, changed
paths, source files pinned to commits, their hashes, `build_snapshot.py`,
`standings-audit.json` and eight CSVs. Rebuilding the audit uses the
10 December snapshot as its baseline. The [2024 archive](../side-quests/historical-cohort-2024/README.md)
retains 874 separate rows including 185 additional starters. The
[final query record](../submissions/Week_13/README.md) identifies their role.

Published sources include the
[corrected submission log](https://github.com/tomxandrews/bbocapstone-s1/blob/354c356ddb4d90791a8f76718c669c2c1287f0c3/data/submissions_log.csv),
[query history](https://github.com/mkamar17/bbocapstone/blob/b5b78dde023df613888009519048f3f17b1dc226/project/stage-two/query_history.py),
[notebook history](https://github.com/kosina/bbocapstone/blob/618d102869aa7a898bacecd45561503474111947/capstone_bbo.ipynb),
[query log](https://github.com/originalaby/imperial-ml-capstone/blob/bb778fdc29cb5c9037493e9d8288b79b8d0272ff/data/queries.csv)
and [weekly submissions](https://github.com/Avi-techAI/capstone_project/blob/d5b6189b016d3c4ce62e61c281da6eb542d94215/black_box_optimisation/data/submissions.json).

## Previous accumulated observations through round 11

The 4 December 2026 email at 12:11 GMT adds one measurement per function.
Both cumulative attachments agree with the ten preceding rounds. Seven
points match the primary proposals. F7 matches the earlier candidate recorded
in the frozen forecast file. The local arrays and CSVs then contained 21, 21,
26, 41, 31, 31, 41 and 51 observations, totalling **263**.
[Round 11 results and source hashes](../submissions/round-11-results.json) ·
[Evaluated inputs](../submissions/Week_11/confirmed-inputs.txt)

For historical recovery only, run the following in a separate checkout with
exactly eleven source rounds.

~~~powershell
.\run-python.ps1 stage-2-bbo/scripts/import_round_results.py --round 11
~~~

## Published cohort comparison on 4 December 2026

The [standings notebook](../notebooks/round_11_cohort_comparison.ipynb) uses
`cohort/2026-12-04/standings-audit.json`. Of 25 previously identified
repositories, 18 had unchanged branches, three had updates, two were empty
and two were inaccessible. Six entrants had usable returns spanning rounds
2–8 at their latest publication. There are 272 distinct entrant–function–round
records. Each entrant gets credit for their own result when several entrants
evaluated the same point. Unscored proposals and out-of-domain inputs are excluded.

The local snapshot contains the branch checks, pinned source blobs and a
rebuild script that combines the November audits with the updated histories.
Restore that snapshot to rerun the cohort notebook. The official notebooks
read the result records and frozen predictions in Git. The updated histories are available from the following repositories.
[query history](https://github.com/mkamar17/bbocapstone/blob/100983f6351c7fbbe8a551f4b823a755accdcb5e/project/stage-two/query_history.py) ·
[weekly submissions](https://github.com/Avi-techAI/capstone_project/blob/68635e4813433cae117405d1a2d8f42ee4077ca1/black_box_optimisation/data/submissions.json) ·
[function histories](https://github.com/arwelbrown/black-box-capstone/tree/09a6265b93a6828c55214ce17f4a276bf660fb10/history).

## Current-cohort refresh on 10 December 2026

All 25 known public repository addresses were revisited. Eight changed, 13
had unchanged branches, two were empty and two were unavailable. Three supplied
69 additional scored records. The dated snapshot contains 341 accepted
entrant–function–round records from six entrants. Its audit flags 27 scored
records with invalid inputs and 96 published inputs awaiting a score.

The local `cohort/2026-12-10/` directory contains branch heads, changed-file
lists, pinned source copies with SHA-256 hashes, the rebuild script, the audit
and eight function CSVs. The [Week 12 notebook index](../submissions/Week_12/initial-proposal.md)
describes how these rows enter each calculation. The 4 December snapshot is
the baseline. Three updated histories supplied additional scores:
[published feedback](https://github.com/tomxandrews/bbocapstone-s1/blob/3ec138e98d047e6820c280b74311bac6204851ac/data_manager.py),
[notebook history](https://github.com/kosina/bbocapstone/blob/ba39036cd1c283424f3882aa3a6e868c36793bab/capstone_bbo.ipynb)
and [function histories](https://github.com/arwelbrown/black-box-capstone/tree/cd7451e9a1c7d2a0cacab6099d826d2645f624b8/history).

## Previous accumulated observations through round 10

The return received on **30 November 2026 at 09:11 GMT** adds one measurement
per function. The cumulative attachments agree with rounds 1–9 and all eight
new inputs match the confirmed Week 10 submission. The 255 official rows in
`accumulated/` comprise **20, 20, 25, 40, 30, 30, 40 and 50** observations for
Functions 1–8. The [round 10 record](../submissions/round-10-results.json)
contains the full-precision scores and source hashes.

## Previous accumulated observations through round 9

The Week 9 results arrived on **25 November 2026 at 12:51 GMT**. The original
cumulative attachments match all eight preceding rounds. All eight latest
inputs match the submitted batch. Importing them adds one observation per
function and brings the total to **247**. The [round 9 record](../submissions/round-09-results.json)
preserves full-precision returns and source hashes.

The local folder `rounds/round-09/` holds the original attachments
(3,755 and 1,469 bytes), the sixteen result lines and source metadata.

## Week 10 notebook snapshots

Functions 1–4 use `notebooks/Function_N/Week_10/official/observations.csv`.
Functions 5–8 use `notebooks/Function_N/Week_10/observations.csv`. These
snapshots end at round 9. The files contain **19, 19, 24, 39,
29, 29, 39 and 49** official observations respectively.

For Functions 1–4, the retained-peer comparison appends the same **6, 5, 5
and 6** published rows from the corresponding Week 9 pooled CSVs to the new
official copies. Preserve peer IDs and labels. The separate local audit in
`Week_10/cohort/` records the source and resulting hashes.

## Full-cohort refresh on 25 November 2026

The local `cohort/2026-11-25/` snapshot contains **490 rows** across the eight
functions, including **247 official observations** and **243 published
returns**. The refresh added 26 peer returns from three pinned sources. Six
reported inputs with a coordinate of 1.000000 were excluded. The local audit
holds the pinned files, source locations and hashes, exclusions, historical
provenance and per-function CSV fingerprints. See the [Week 10 notebook
runners](../docs/reproducing-the-analyses.md#week-10-reviews).

## Previous accumulated observations: round 8

The Week 8 results arrived on **23 November 2026 at 14:55 GMT**. Both cumulative
attachments agree with the seven previous rounds, and all eight returned
inputs match the Week 8 submission. The eight new observations bring the
official total to **239**. The [round 8 record](../submissions/round-08-results.json)
contains the exact returns, source hashes and best observed values.

The Git-ignored folder `rounds/round-08/` holds the original attachments
(3,349 and 1,310 bytes), the sixteen result lines and source metadata. Rebuild
the accumulated NumPy arrays and CSVs from the Capstone root:

~~~powershell
.\run-python.ps1 stage-2-bbo/scripts/import_round_results.py --round 8
~~~

## Week 9 notebook snapshots

Functions 1–4 use `notebooks/Function_N/Week_09/official/observations.csv`.
Functions 5–8 use `notebooks/Function_N/Week_09/observations.csv`. These
Git-ignored copies of the round 8 accumulated CSVs contain **18, 18, 23, 38,
28, 28, 38 and 48** official rows respectively. They preserve the Week 8
observations and add one row per function with observation ID `round-08`
and source round `8`. To recreate the Week 9 files, copy each round 8
accumulated CSV to its corresponding notebook path.

For Functions 1–4, append the **6, 5, 5 and 6** retained peer rows from the
corresponding Week 8 pooled CSVs to the new official copies. The resulting
pooled counts are **24, 23, 28 and 44**. Keep the peer IDs and original peer
round labels, and record the new official and pooled CSV hashes in each
Week 9 cohort audit. The local audits also retain the previous pooled CSV and
audit hashes. Held-out comparisons use only official rows as targets.

## Previous accumulated observations: round 7

The Week 7 results arrived on **12 November 2026 at 03:39 GMT**. The cumulative
attachments reconcile with the prior six rounds and all eight latest inputs
match the prepared submission. Adding each return once gives **231 official
observations**. The [round 7 record](../submissions/round-07-results.json) has the
exact outputs, source hashes and changes to the best observed values.

The Git-ignored folder `rounds/round-07/` holds the original attachments
(2,941 and 1,148 bytes), feedback lines and source metadata. The Week 8
snapshots below retain the round 7 state for notebook reproduction.

## Week 8 notebook snapshots

Functions 1–4 use `notebooks/Function_N/Week_08/official/observations.csv`.
Functions 5–8 use `notebooks/Function_N/Week_08/observations.csv`. To recreate
these Git-ignored snapshots, copy the round 7 accumulated CSVs to those paths.
Alternatively, append the matching point and output from the round 7 record
to a copy of each Week 7 CSV. Use `round-07` as the observation ID and `7` as
the source round. The expected official counts for Functions 1–8 are
**17, 17, 22, 37, 27, 27, 37 and 47**.

For Functions 1–4, the Week 8 `cohort/observations.csv` files append the
**6, 5, 5 and 6** retained `peer-` rows from their Week 7 cohort CSVs to the
new official CSVs. These pooled snapshots and the local `cohort/data-audit.json`
provenance records are Git-ignored. The Week 8 notebooks use the saved Week 7
selection records to recover the pre-return forecasts.

## Full-cohort refresh on 23 November 2026

The local `cohort/2026-11-23/` snapshot contains 456 observations, including
239 official rows through round 8 and 217 published peer returns. It adds 23
peer returns to the earlier intake. Each `function_N/observations.csv` and the
official source file are fingerprinted in `dataset-audit.json`, with pinned
repository commits and retained provenance. Local snapshots supply the
[full-cohort notebooks](../results/week-09-cohort-review.md). The Week 9
official model reviews use their own recorded training snapshots.

## Cohort refresh on 12 November 2026

The local `cohort/2026-11-12/` snapshot contains 231 official Week 8 rows and
194 distinct published peer returns, including 151 new to the October intake.
Use its eight `function_N/observations.csv` files for fresh peer-assisted
comparisons. The local `README.md` records the findings, and
`dataset-audit.json` records the pinned sources and checksums. Saved Week 8
executions refer to their fingerprinted input snapshots.

## Previous accumulated observations: round 6

The Week 6 results email arrived on **2 November 2026 at 07:28 GMT** and was
ingested on 5 November. Its original cumulative attachments contain all six
rounds, agree exactly with the retained history and match all eight inputs in
`submissions/Week_06/submissions.txt`. Adding each return once gives **223
observations**: 16, 16, 21, 36, 26, 26, 36 and 46 rows for Functions 1–8.
Functions 1, 2, 6, 7 and 8 improve their numerical incumbents; Function 1 remains
practically zero.

`rounds/round-06/` retains the original attachments (2,523 and 991 bytes),
plain email body and source metadata. From the Capstone root, rebuild with:

```powershell
.\run-python.ps1 stage-2-bbo/scripts/import_round_results.py --round 6
```

The [round 6 record](../submissions/round-06-results.json) retains exact outputs,
proposal matches, before/after incumbents and source hashes. Source data and
accumulated arrays remain local and Git-ignored.

## Week 7 notebook snapshots

The official Week 7 CSVs are independent copies of the round 6 accumulated
CSVs. Functions 1–4 use `notebooks/Function_N/Week_07/official/observations.csv`;
Functions 5–8 use `notebooks/Function_N/Week_07/observations.csv`. The schema and
`float_precision="round_trip"` loading are unchanged. All 215 Week 6 rows are
preserved exactly, followed by one `round-06` row per function.

To recover a fresh checkout, restore Week 6 and append each function's point
and output from the round 6 record, keeping the earlier CSV intact. Expected
counts are **16, 16, 21, 36, 26, 26, 36 and 46**. Preserve Function 1's signed
non-zero value at full precision.

Functions 1–4 retain exactly **6, 5, 5 and 6** peer rows from their Week 6 pooled
CSVs, giving **22, 21, 26 and 42** pooled rows. Append only the old `peer-` rows
to each new official CSV. The local `cohort/data-audit.json` records the current
CSV hashes and previous CSV/audit hashes while retaining the original source
commits and hashes. Peer rows do not enter official progress or change the
query allowance. No peer repositories were refreshed.

## Previous accumulated observations: round 5

The Week 5 results email arrived on **30 October 2026 at 14:57 GMT**. Its original
attachments contain all five rounds and agree exactly with the retained history.
All eight returned inputs match `submissions/Week_05/submissions.txt`. Adding
each new return once gives **215 observations**: 15, 15, 20, 35, 25, 25, 35 and
45 rows for Functions 1–8. Function 4 is the only new incumbent, at
`0.6501304054949952`.

`rounds/round-05/` retains the unchanged attachments (2,099 and 825 bytes), plain
email body and source metadata. Rebuild from the capstone root with:

```powershell
.venv\Scripts\python.exe stage-2-bbo/scripts/import_round_results.py --round 5
```

The [round 5 result record](../submissions/round-05-results.json) retains exact
outputs, proposal matches, before/after incumbents and source hashes. The local
`import-verification-2026-10-30.json` records byte lengths, exact CSV/NumPy
agreement, idempotency and preservation of 891 historical files. The original
arrays, raw feedback and weekly CSVs remain Git-ignored.

## Week 6 notebook snapshots

The official Week 6 CSVs are independent copies of the round 5 accumulated CSVs.
Functions 1–4 use `notebooks/Function_N/Week_06/official/observations.csv`;
Functions 5–8 use `notebooks/Function_N/Week_06/observations.csv`. Their schema is
`observation_id,source_round,x1,...,y`, loaded with `float_precision="round_trip"`.
All 207 Week 5 rows are preserved exactly, followed by one `round-05` row per
function with `source_round` equal to 5. No peer rows enter these official snapshots.

For a fresh checkout, recover the Week 5 snapshots below, then append each
function's `point` and `output` from the round 5 result record. Expected counts
are **15, 15, 20, 35, 25, 25, 35 and 45**. Preserve the earlier CSVs and the
very small non-zero signed Function 1 output; do not round it to zero.

### Week 6 retained-peer model comparisons

Functions 1–4 also have local `Week_06/cohort/observations.csv` snapshots with
the unchanged retained 20 October peer rows: **6, 5, 5 and 6 peers**, giving
**21, 20, 25 and 41 pooled rows**. Official CSVs remain unchanged. The official
prediction notebooks compare GP fits with and without peer training on the
same official held-out targets. Neural comparisons use official observations.

Reconstruct each pooled CSV by appending only the retained Week 5 `peer-` rows
to the current official CSV. The new local `cohort/data-audit.json` records
current/previous CSV and audit hashes, source commits, source-file hashes and
counts. Pinned files were verified without refreshing repositories; pending
peer outputs are not added. These CSVs and detailed audits remain Git-ignored.
See the [model review](../results/week-06-model-review.md) for scope selection.

## Previous accumulated observations: round 4

The Week 4 results email arrived on **23 October 2026 at 03:53 BST**. Its
original attachments contain all four rounds and agree exactly with the retained
history. All eight returned inputs match `submissions/Week_04/submissions.txt`.
Importing the eight new returns gives **207 observations**: 14, 14, 19, 34, 24,
24, 34 and 44 rows for Functions 1–8. Function 7 is the only new incumbent,
at `2.6189682154023832`.

`rounds/round-04/` retains the unchanged attachments (1,679 and 661 bytes),
plain email body and source metadata. The existing importer rebuilt `accumulated/`
from all source rounds; importing twice produced identical files. Rebuild from
the capstone root with:

```powershell
.venv\Scripts\python.exe stage-2-bbo/scripts/import_round_results.py --round 4
```

The [round 4 result record](../submissions/round-04-results.json) retains proposal
matches, full-precision outputs, before/after incumbents and source hashes.
The local `import-verification-2026-10-23.json` records attachment byte lengths,
exact CSV/NumPy agreement, idempotency and preservation of earlier files.
The original arrays, raw feedback and weekly CSVs remain Git-ignored.

## Week 5 notebook snapshots

The official Week 5 CSVs for Functions 1–8 are independent copies of the
round 4 accumulated CSVs, containing **207 observations**. Functions 1–4
now keep their copies in `notebooks/Function_N/Week_05/official/observations.csv`
alongside their official notebooks; Functions 5–8 still use
`notebooks/Function_N/Week_05/observations.csv`. They retain the
`observation_id,source_round,x1,...,y` schema and full float64 precision.
Each earlier Week 4 snapshot is preserved exactly, followed by one `round-04`
row with `source_round` set to 4. No pooled cohort observations are included.

For a fresh checkout, recover Week 4 as described below, then append each
function's `point` and `output` from the round 4 result record. Expected counts
are 14, 14, 19, 34, 24, 24, 34 and 44. Preserve the earlier CSVs and load the
new snapshots with `float_precision="round_trip"`.

## Function 1 Week 5 cohort comparison

The notebooks in `notebooks/Function_1/Week_05/cohort/` use **20 rows**:
the unchanged 14 official observations followed by six accepted peer returns
from the retained 20 October study. Both `official/` and `cohort/` contain
`exploration.ipynb`, `model_predictions.ipynb`, their own `observations.csv`
and `figures/`. Discussion lives in the week-level `report.md`. The final
saved coverage query is retained.

Reconstruct the snapshot from the earlier Function 1 study's 19-row CSV.
Verify that its 13 non-peer rows exactly match the current official history
through round 3, then append only its six `peer-` rows to the current
14-row official CSV. Retain the shared initial batch once, preserve the
`observation_id,source_round,x1,x2,y` schema and load full float64 precision.
All 20 outputs are non-zero: preserve scientific notation and sign, including
the very small positive and negative returns. Do not round them to zero.

The local `cohort/data-audit.json` retains source commits, checksums,
previous exclusions, duplicate handling and CSV hashes. All four retained
source files were verified against the pinned audit without refreshing
repositories. CSVs and the detailed audit remain Git-ignored.

Peer round labels do not enter the owner's fixed-plan timeline. The model
comparison fits signed-log and magnitude targets separately, scores identical
official held-out targets and compares fits on a common candidate pool.
These self-reported peer returns do not change the confirmed owner incumbent
or query allowance.

## Function 2 Week 5 cohort comparison

The two notebooks in `notebooks/Function_2/Week_05/cohort/` use a separate local
`observations.csv`: all 14 official Week 5 rows, followed by five accepted
peer rows from the retained 20 October 2026 study. The adjacent `data-audit.json` records
the source commits and checksums, earlier exclusions, duplicate handling and the
new pooled CSV hash. Both files remain Git-ignored. The official CSV is unchanged.

The week-level `report.md` presents both analyses. The `official/` and `cohort/`
folders each contain `exploration-review.ipynb`, `model_predictions.ipynb`,
their own `observations.csv`, `figures/` and local `.coverage-cache/`.

The earlier study's Function 2 CSV contains 18 rows: 13 then-official rows and
five IDs beginning with `peer-`. Reconstruct the new 19-row snapshot by retaining
those five peer rows and combining them with the current official Week 5 CSV.
Verify that the earlier study's non-peer rows match the current CSV through
round 3, and preserve the `observation_id,source_round,x1,x2,y` schema and full
float64 precision. Do not append the shared starting rows again. The accepted
source files, pinned audit and original CSV are needed to verify provenance;
this comparison does not refresh repositories or fill pending results.

Peer round numbers are per-source labels, not an owner query timeline. The
cohort review's fixed-plan storyboard therefore uses only the official history.
The model comparison separately checks pooled LOO metrics, the same 14 official
target rows, and one common candidate pool. Peer records remain self-reported;
the comparison does not establish a new confirmed return or increase the query budget.

## Function 3 Week 5 cohort comparison

The two notebooks in `notebooks/Function_3/Week_05/cohort/` use a local
`observations.csv` with **24 rows**: the 19 official Week 5 rows followed
by five accepted peer records from the retained 20 October study. The companion
`data-audit.json` records commits, source checksums, previous exclusions,
duplicate handling and CSV hashes. Both files remain Git-ignored; the official
CSV is unchanged.

The week-level `report.md` presents the discussion and cohort comparison.
Both `official/` and `cohort/` contain `exploration-review.ipynb`,
`model_predictions.ipynb`, their own `observations.csv`, `figures/` and local
`.coverage-cache/`. Their data and model results were preserved during the move.

Reconstruct the snapshot by taking the five `peer-` rows from the earlier
Function 3 pooled CSV and appending them to the current official Week 5 CSV.
Verify the earlier non-peer rows against the current data through round 3.
Keep `observation_id,source_round,x1,x2,x3,y`, full float64 precision, and the
15 shared initial rows exactly once. Pending outputs and invalid coordinates
remain excluded; equal outputs at distinct inputs remain separate records.

The historical fixed-plan storyboard uses only the official timeline. Model
checks compare the same 19 official targets with and without peer training
rows, then score both GP policies on a common candidate pool. These are
retrospective checks on self-reported, adaptively sampled data; no portal
submission or extra owner query allowance follows from this comparison.

## Function 4 Week 5 cohort comparison

The notebooks in `notebooks/Function_4/Week_05/cohort/` use **40 rows**: all
34 official observations followed by the six accepted `peer-` rows from the
retained 20 October Function 4 study. The sibling `official/` folder contains
the unchanged official CSV, the observation review and a new Week 5 model run.
Both versions use `observation_review.ipynb`, `model_predictions.ipynb`,
`observations.csv`, `figures/` and a local `.coverage-cache/`. Their discussion
and comparison live in the week-level `report.md`.

Reconstruct the pooled snapshot from the earlier study's 39-row CSV: first
check that its 33 non-peer rows exactly match the current official history
through round 3, then append only its six peer rows to the current 34-row
official CSV. Preserve `observation_id,source_round,x1,x2,x3,x4,y` and full
float64 precision. Retain the shared initial batch once. Earlier duplicate
reports, pending returns and invalid coordinates stay excluded; distinct
valid inputs with equal reported outputs remain separate records.

The local `cohort/data-audit.json` retains source commits, checksums, exclusions
and snapshot hashes. All four pinned source files were checked against the
earlier audit without refreshing repositories. The pooled snapshot contains
one positive peer-reported output, 0.712146; values are not clipped to zero.
The CSVs, detailed audit and coverage caches remain Git-ignored.

Peer round labels do not enter the owner's historical progress or the saved
Week 4 forecast check. The model comparison scores identical official targets
with and without peer training rows, then compares the fits on common
candidates and both actual proposals. Neither proposal is a portal submission.

## Accumulated observations: round 3

The Week 3 return was imported on **14 October 2026**, giving **199 observations**:
13, 13, 18, 33, 23, 23, 33 and 43 rows for Functions 1–8 respectively.
This includes the Week 1 and Week 2 returns imported on 5 and 8 October,
plus one new observation per function from Week 3.
The import preserved the original 175 rows and starter archive.

On a machine holding the complete intake, the local layout is:

- `rounds/round-01/` retains complete decoded `inputs.txt` and `outputs.txt`
  attachment text, the plain email body and source metadata. Attachment text
  byte lengths agree with the email metadata (419 and 160 bytes).
- `rounds/round-02/` retains the original downloaded attachments (839 and 330
  bytes), the plain email body and source metadata. These attachments contain
  both rounds; the first round matches the retained return exactly and is
  included only once in the accumulated datasets.
- `rounds/round-03/` retains the original downloaded attachments (1,259 and 494
  bytes), the plain email body and source metadata. Their three-round cumulative
  history agrees exactly with the earlier returns; each observation is included
  only once. The email arrived at 10:16 BST on 14 October 2026.
- `accumulated/function_N/inputs.npy` and `outputs.npy` hold the initial rows
  followed by the confirmed round observations, in matching order.
- `accumulated/function_N/observations.csv` provides the same data with stable
  observation IDs and `source_round` (`0` means an initial observation).
- The [results record](../submissions/round-03-results.json) links returned
  values to proposals and source hashes. All eight proposals matched; all
  returned coordinates are new, finite, correctly dimensioned and in `[0, 1)`.

Use `accumulated/` for new analyses. Historical first-query notebooks deliberately
continue to load `initial_data/`, preserving their original evidence. No existing
loader was silently redirected. The initial and accumulated `.npy` arrays use
float64; small non-zero outputs are preserved without decimal-place rounding.

Rebuild the accumulated files with
`.venv/Scripts/python.exe stage-2-bbo/scripts/import_round_results.py --round 3`
from the capstone root. It checks all functions before writing, reconciles the
email and attachments, verifies the latest proposals, and rebuilds from source
rounds rather than appending blindly. It accepts a single-round return or a
complete cumulative history, checking earlier entries against the retained
rounds. Future imports require consecutive source round directories and the
matching proposal JSON or `submissions/Week_NN/submissions.txt` (eight lines in
function order). The results record identifies and hashes the proposal source.
Both raw and accumulated observations remain course-restricted and Git-ignored.

## Week 3 notebook snapshots

`notebooks/Function_1/Week_03/observations.csv` through
`notebooks/Function_8/Week_03/observations.csv` hold independent copies of the
round 2 accumulated CSVs used by the Week 3 notebooks. Each retains the existing
`observation_id,source_round,x1,...,y` schema, with initial observations followed
by `round-01` and `round-02`. Values retain their full float64 precision.

Week 3 submission and its subsequent return are confirmed in the
[submission log](../submissions/README.md). These historical snapshots retain
191 observations through round 2; the third return is in the Week 4 copies.

These snapshots are Git-ignored and remain fixed when later rounds are imported.
The local `import-verification-2026-10-08.json` records their hashes, row counts,
exact CSV/NumPy agreement and preservation checks. All eight returned inputs
match the saved Week 2 submission lines; repeated imports produce identical
files. The Week 2 snapshots and existing notebooks remain unchanged.

## Week 4 notebook snapshots

`notebooks/Function_1/Week_04/observations.csv` through
`notebooks/Function_8/Week_04/observations.csv` are independent copies of the
round 3 accumulated CSVs. They contain 199 observations in total, with the
existing Week 3 rows followed by `round-03` and `source_round` set to 3.
All eight inputs match `submissions/Week_03/submissions.txt`. Function 7 is
the only new incumbent, at `2.55241765269229`.

The local `import-verification-2026-10-14.json` records attachment-size checks,
source hashes, reconciliation of the cumulative history, exact CSV/NumPy
agreement, rebuild idempotency and preservation of earlier notebooks and
local edits. The snapshots remain Git-ignored. On a fresh checkout, recover
Week 3 as below, then append each function's `point` and `output` from
[`round-03-results.json`](../submissions/round-03-results.json), retaining
full precision and the existing schema. Expected counts are 13, 13, 18, 33,
23, 23, 33 and 43. Leave the earlier weekly CSVs unchanged.

## Recovering earlier snapshots

The superseded `stage-2-bbo/Week2_Notebooks/` directory was removed from the
current tree after its analyses were rehomed under `notebooks/Function_N/Week_NN/`.
Commit `ef9494d2b58b71cd2c16d7f9d92a0608d4f70ed8` retains its three practice
notebooks and round 1 datasets for all eight functions. No additional archive
is needed. This cleanup does not remove those files from Git history.

To recover the eight Week 2 CSVs locally, run the following from the capstone
repository root in PowerShell. It requires that historical commit to be
available and refuses to overwrite an existing weekly CSV:

```powershell
@'
from pathlib import Path
import subprocess

snapshot = "ef9494d2b58b71cd2c16d7f9d92a0608d4f70ed8"
targets = [Path(f"stage-2-bbo/notebooks/Function_{n}/Week_02/observations.csv")
           for n in range(1, 9)]
if any(path.exists() for path in targets):
    raise SystemExit("A Week 2 CSV already exists; inspect it before restoring.")
payloads = [subprocess.check_output([
    "git", "show", f"{snapshot}:stage-2-bbo/Week2_Notebooks/function_{n}/observations.csv"
]) for n in range(1, 9)]
for path, payload in zip(targets, payloads):
    with path.open("xb") as output:
        output.write(payload)
'@ | python -
```

The restored CSVs contain **183 observations**: 11, 11, 16, 31, 21, 21, 31
and 41 rows for Functions 1–8. They match the historical NumPy arrays exactly
when parsed as float64. `source_round` is numeric: 0 for the initial rows and
1 for the first returned observation.

For Week 3, create separate CSVs from those snapshots and append the matching
function's `point` and `output` from
[`round-02-results.json`](../submissions/round-02-results.json), with
`observation_id` set to `round-02` and `source_round` to 2. Preserve coordinate
order and full float64 precision. The resulting counts must be 12, 12, 17, 32,
22, 22, 32 and 42 (**191 total**). Leave the Week 2 snapshots unchanged.

The 175 initial rows can also be recovered by selecting `source_round == 0`.
The historical `inputs.npy` and `outputs.npy` files contain the same rows plus
round 1; removing their final row reconstructs all sixteen original arrays.
Their reconstructed hashes were verified against the intake hashes retained
in [`round-01-results.json`](../submissions/round-01-results.json).

This recovers the numerical observations, not the original email bodies or
attachments. The normal import script still requires the complete local source
history described above; it does not retrieve files from Git automatically.
All recovered working files should remain in the ignored data or weekly CSV paths.
