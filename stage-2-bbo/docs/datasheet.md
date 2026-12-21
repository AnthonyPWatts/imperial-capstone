# Datasheet for the eight black-box optimisation functions

**Updated 21 December 2026 · 271 observations through Round 12**

The [final eight inputs](../submissions/Week_13/submissions.txt) were
[submitted on 21 December](../submissions/Week_13/submission-confirmation.json).
Their scores are pending. The last measurements arrived on 14 December.

## Motivation

I kept this history to choose the next experiment on each of eight unknown functions.
One row records the score the course portal returned for a particular input, or a
measurement supplied at the start. Higher scores are better, including on functions
with negative values. Each function has its own coordinates and score scale.

The Imperial College London programme supplied the initial data and the portal
evaluations. I assembled the history from these two sources. I could not verify who
created the original data or how the work was funded.

## Composition

The 175 starter observations and 96 returned queries cover **270 distinct
function–input pairs**. F2 accounts for the difference. The same input pair
produced two scores, and both observations matter when estimating variability.

| Function | Coordinates | Starter rows | Returned queries | Official rows | Distinct inputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| F1 | 2 | 10 | 12 | 22 | 22 |
| F2 | 2 | 10 | 12 | 22 | 21 |
| F3 | 3 | 15 | 12 | 27 | 27 |
| F4 | 4 | 30 | 12 | 42 | 42 |
| F5 | 4 | 20 | 12 | 32 | 32 |
| F6 | 5 | 20 | 12 | 32 | 32 |
| F7 | 6 | 30 | 12 | 42 | 42 |
| F8 | 8 | 40 | 12 | 52 | 52 |
| **Total** | | **175** | **96** | **271** | **270** |

For example, F2’s CSV row `round-10,10,0.5,0.5,0.7556301923046136` gives the
observation ID, round, two input coordinates and returned score, in that order.
Round 0 identifies starter data. The coordinates are anonymous numerical settings.
Zero is a valid setting and 1 is outside the allowed range. The score has no
specified physical unit. Each function also has NumPy arrays with one input vector
and one scalar output per row. [File layout and field definitions](../data/README.md)

## Collection process

I loaded the course arrays on 24 September. The files give the starting locations and
scores but do not say how those locations were chosen. I selected later inputs
adaptively, first filling gaps or following promising scores, then testing more
specific ideas. The portal accepted coordinates to six decimal places. The results
email establishes which inputs the portal evaluated. In [Round 11](../submissions/Week_11/README.md),
F7 used an earlier candidate. The other seven inputs matched the proposals.
In [Round 12](../submissions/round-12-results.json), all eight matched the reviewed batch.

### Advisory sources

The course’s GitHub discussion led me to published peer histories. I also used
a public 2024 archive whose first starter set matched ours. These sources influenced
query selection. Only the starter data and my own portal returns count towards
the performance figures in the [model card](model-card.md).

| Source for the final decision | Rows before coordinate checks | Locations after checks |
| --- | ---: | ---: |
| [Current cohort, 21 December](../data/README.md#current-cohort-refresh-on-21-december-2026) | 410 | 380 |
| [2024 archive](../side-quests/historical-cohort-2024/README.md) | 874 | 779 |

The current-cohort audit excluded a 60-row history with unresolved discrepancies,
leaving five contributors. The archive includes 185 additional starter rows.
The location counts sum across functions within each source. The two sources
can overlap, and individual models may use smaller local samples.

## Preprocessing and checks

I retained the original arrays and cumulative feedback locally. The import counts
each round once even when later emails include it again. All 96 expected returns
through Round 12 are present. The coordinates and scores are finite. The CSVs
preserve the original values, including the signs of very small F1 scores shown
on a signed-log scale in some plots. To reproduce this edition from a later
export, select `source_round <= 12` for each function.

For the [Week 13 analysis](../notebooks/Shared/week_13_review.py), I compared
locations at six decimal places. I excluded matches to official inputs from each
advisory fit and combined repeated locations within each external sample using
the median score. I kept the individual external returns at overlapping inputs
separately. For example, eight archived F2 centre scores informed the chance
of a new record without also entering the Gaussian process fits.

## Uses and sampling limits

Use the history to replay a decision, fit a model for one function or track its
best observed score. The later samples concentrate on promising regions. For
example, none of F5’s 20 starter points touched a portal limit (`0` or `0.999999`).
Eleven of my twelve queries did. The remaining query, in Round 11, set every
coordinate to `0.999353`. The search concentrated on the upper corner and
provides little evidence about prediction error elsewhere. Each function needs its own
scale when comparing scores.

## Distribution

The numerical rows describe experiments and contain no participant identifiers.
The source emails and the audit that identifies individual contributors stay local.
This repository contains the decision records and results. The course supplies the restricted starter arrays and each learner’s
feedback. Public peer repositories have their own reuse terms. Whether those scores
may be reused for assessment remains unresolved in the project’s
[data-use review](capstone-data-policy.md). [Course data access](module-12-intake.md)

## Maintenance

I maintain the project copy. Report a suspected error in [repository issues](https://github.com/AnthonyPWatts/imperial-capstone/issues)
with the function, round and observation ID. Dated [round records](../submissions/README.md)
identify the evaluated inputs and source files. The Git history records corrections to
this datasheet so readers can distinguish a corrected value from a new evaluation.
