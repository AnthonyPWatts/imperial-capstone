# Datasheet for the eight black-box optimisation functions

**Round-ten edition · 24 September to 30 November 2026**

## Motivation

I kept this history to choose the next experiment on each of eight unknown functions.
One row records the score the course portal returned for a particular input, or a
measurement supplied at the start. Higher scores are better, including on functions
with negative values. Each function has its own coordinates and score scale.

## Composition

The course supplied 175 starter observations. Ten rounds added one evaluation per
function per round, bringing the total to 255.

| Function | Coordinates | Starter rows | Returned queries | Official rows through round 10 |
| --- | ---: | ---: | ---: | ---: |
| F1 | 2 | 10 | 10 | 20 |
| F2 | 2 | 10 | 10 | 20 |
| F3 | 3 | 15 | 10 | 25 |
| F4 | 4 | 30 | 10 | 40 |
| F5 | 4 | 20 | 10 | 30 |
| F6 | 5 | 20 | 10 | 30 |
| F7 | 6 | 30 | 10 | 40 |
| F8 | 8 | 40 | 10 | 50 |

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
specific ideas. The portal accepted coordinates to six decimal places. All eight
round-ten inputs matched the batch confirmed on 28 November when the scores came
back on 30 November. [Decision and submission record](../submissions/Week_10/README.md)

The course’s GitHub profile-sharing discussion led me to results published by my
classmates. I also found a public archive of inputs tried by the 2024 cohort and the
scores those entrants received. Their first set of starting inputs and scores matched
ours exactly. Their F2 results prompted me to try `(0.5, 0.5)` myself. The F2 row
above records the score the portal returned for my submission. In a separate
25 November comparison I used 243 published peer rows alongside the 247 official rows
then available. I excluded six reported peer inputs because one coordinate was exactly
1. [Peer data and exclusions](../data/README.md#full-cohort-refresh-on-25-november-2026)
· [Archive provenance](../side-quests/historical-cohort-2024/README.md)

## Preprocessing and uses

The import preserves coordinate order, signs and full numerical precision, and counts
overlapping feedback only once. All 80 query results are present. Every official value
is finite and the inputs are distinct within each function. Some F1 analyses used a
signed-log scale to display very small positive and negative values. The CSV keeps the
original scores. To reproduce this edition, select `source_round <= 10` in each file.

Use the history to replay a decision, fit a model for one function or track its best
observed score. On F5, none of the 20 starter points had a coordinate at either portal
limit (`0` or `0.999999`). All ten of my queries did, so they added evidence about
the boundary and left the interior to the starter points. Combining raw scores across
functions would also be misleading.

## Distribution and maintenance

I maintain the project copy. Decision records and results are available
in this repository. The course supplies the restricted starter arrays and each learner’s
feedback. Public peer repositories have their own reuse terms. Whether those scores
may be reused for assessment remains unresolved in the project’s
[data-use review](capstone-data-policy.md). [Course data access](module-12-intake.md)

Report a suspected error in [repository issues](https://github.com/AnthonyPWatts/imperial-capstone/issues)
with the function, round and observation ID. Dated [round records](../submissions/README.md)
identify the evaluated inputs and source files. The Git history records corrections to
this datasheet so readers can distinguish a corrected value from a new evaluation.
