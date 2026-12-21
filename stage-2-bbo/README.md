# Stage 2: black-box optimisation

**Week 13 submitted on 21 December 2026.** All [eight inputs](submissions/Week_13/submissions.txt)
matched the [final recommendations](submissions/Week_13/README.md).
The [confirmation](submissions/Week_13/submission-confirmation.json) records the last query
for each function. No queries remain and the final scores are pending.

**Round 12 evaluated on 14 December 2026.** All eight inputs matched the reviewed
batch. F4, F6 and F7 set new bests, bringing the total to 271 official observations.
[Official results](notebooks/round_12_observations.ipynb) ·
[Forecasts](notebooks/round_12_forecast_review.ipynb) ·
[Cohort comparison](notebooks/round_12_cohort_comparison.ipynb)

**Round 11 evaluated on 4 December 2026.** There are **263 official observations**
and two queries left per function. F1, F2 and F7 set new personal bests.
The portal evaluated the earlier F7 candidate. Hartmann-6 predicted its score
of 3.322356465 to the precision returned.
[Observations](notebooks/round_11_observations.ipynb) ·
[Forecast review](notebooks/round_11_forecast_review.ipynb) ·
[Cohort comparison](notebooks/round_11_cohort_comparison.ipynb) ·
[Confirmed inputs and results](submissions/Week_11/README.md)

**Round 10 evaluated on 30 November 2026.** Functions 1, 2, 6, 7 and 8 set new
bests. There are **255 official observations** and three queries left per function.
[Observation notebook](notebooks/round_10_observations.ipynb) ·
[Forecast review notebook](notebooks/round_10_forecast_review.ipynb) ·
[Round 10 results](submissions/round-10-results.json) ·
[Week 10 review](results/week-10-review.md) ·
[Week 10 submitted inputs and decision record](submissions/Week_10/README.md)

**Week 8 evaluated on 23 November 2026.** All eight returned inputs match
the submitted batch, bringing the total to **239 official observations**.
Functions 1, 3 and 8 set new bests. Five queries remain per function.
[Round 8 results](submissions/round-08-results.json) ·
[Week 9 review](results/week-09-review.md)

**Week 7 evaluated on 12 November 2026.**
The [round 7 results](submissions/round-07-results.json) match all eight
submitted inputs and bring the official total to **231 observations**.
Functions 1, 4, 6 and 8 set new bests. The sixteen observation and model
notebooks are linked in the [Week 8 review](results/week-08-review.md).

The Module 14 overview below retains its historical reporting cutoff.

**Reporting cutoff: Module 14 / Week 3 submission.** This overview uses only
the starting data and feedback through round 2: **191 observations**. The third
queries are submitted. Their early return and subsequent Week 4 work belong
to the next iteration and are excluded from the decisions and progress below.
The underlying records retain that later history separately.

Imagine trying to improve a recipe when you can try only one new combination
each week. You have a few earlier results, but no recipe book explaining how
the ingredients interact. Should the next attempt be close to something that
worked, or somewhere unfamiliar that might teach you more?

That is the decision at the heart of this black-box optimisation project. The
course gives me **eight unknown functions**: I supply a set of numbers, and each
function returns a score. I cannot inspect the calculation inside. My task is
to find inputs that produce higher scores, with just **one new experiment per
function per week, for 13 rounds**.

As a software developer, I am using this project to develop judgement about
applying machine learning: when a model has earned some trust, when more data
would help, and how to explain a decision that might still turn out badly.

This page describes the Module 14 position. The linked guides contain the
calculations, dated results and instructions for running the work. Some working
guides include later records beyond this reporting cutoff. You can also browse the
[Stage 2 web workspace](https://anthonypwatts.github.io/imperial-capstone/stage-2-bbo/)
or return to the [Capstone Hub](https://anthonypwatts.github.io/imperial-capstone/).

Use the shared Capstone environment described in the
[repository setup guide](../README.md#local-setup). From this stage directory,
`..\run-python.ps1` runs the correct Python even if another environment is active.

## What does one experiment look like?

Think of each input number as a setting on a dial. Function 1 has two dials;
Function 8 has eight. Each dial can be set from zero up to, but not including,
one. Together, their settings describe one point to test.

![A weekly cycle: review earlier results, choose one input, submit it and receive a score, then add the result to the next review.](docs/figures/experiment-cycle.png)

*Each function has its own history and its own weekly experiment. Choosing an
input does not reveal its score; the course portal supplies that answer later.*

The aim is always to **maximise** the returned score. A negative score can still
be an improvement: moving from `-4` to `-1` is progress. The eight functions use
different scales, so their scores are compared within each function.

The course supplied 175 earlier observations across the eight functions. These
give me a starting point, but leave many combinations untested. Thirteen more
attempts per function is a small budget, especially with eight dials to set.
That makes the choice of the next experiment the main piece of work.

## How do I choose where to try next?

There are two useful reasons to spend an experiment. I might learn about an
area I know little about, or try to improve a result in an area that already
looks promising. These are usually called **exploration** and **exploitation**.
Both can be sensible; the difficulty is deciding which is more useful now.

![Two illustrative maps with the same earlier observations: exploration tests an empty area, while exploitation tests near the best score already seen.](docs/figures/explore-and-refine.png)

*This is a sketch of the decision, using invented two-dimensional points.
Neither marker is a known optimum. In the actual project, the next choice also
depends on model evidence, uncertainty and how many experiments remain.*

My working strategy is a **taper**: start by reducing important gaps in my
understanding, then increasingly refine promising regions as evidence builds.
The balance can differ between functions, and a surprising result can send me
back to exploration.

For Weeks 2 and 3, this has led to two practical approaches:

- **Functions 1–3: fill sampling gaps.** I planned small groups of points that
  spread the observations more evenly through the input space. Week 2 tested
  the first point in each group; Week 3 uses the next shortlisted point. These
  choices use the geometry of where I have looked, rather than a prediction
  that the score will be high.
- **Functions 4–8: use a model to guide the choice.** I compared several ways
  of predicting scores, including a simple baseline. A Gaussian process gave
  the lowest prediction error among the models tested for each of these
  functions in Week 2. It supplies both a predicted score and an estimate of
  uncertainty, which I use together to choose a point worth testing.

This is where **Bayesian optimisation** enters the project: a model of the
unknown function, including uncertainty about its predictions, helps choose
the next experiment. The real answer then helps update that model. The model
is a working explanation, and its uncertainty
depends on assumptions that need checking. The coverage choices above are a
separate exploration route.

The [methodology guide](docs/methodology.md) explains those checks, the
exploration batches, the model selection rule and how the approach evolved
from the first round.

For Week 3 I retained an exploration weight of **1.96** in the GP upper
confidence bound: predicted mean plus 1.96 times posterior standard deviation.
Kernel parameters were fitted from the observations; the exploration weight
remained a heuristic, checked alongside alternative weights and noise assumptions.
The updated evidence supported continuing the plan without another change of method.

I considered an SVM classifier for high/low-performing regions, with a soft
margin to tolerate classification errors and an RBF kernel for non-linear
decision boundaries. I did not implement it. Thresholding the outputs would
discard information about their magnitudes, and the sparse data offered no
clear reason to use that classification ahead of the GP for the next query.

## What has happened so far?

**At the Module 14 cutoff, the third queries are submitted and the analysis
uses two confirmed rounds of feedback.** Submission confirmation was recorded
on **12 October 2026**; the exact portal submission timestamp was not supplied.
“Week” labels the submitted batch; “round” labels its returned evaluation.

| Point in the project | What is recorded |
| --- | --- |
| Starting data | 175 supplied observations across eight functions |
| Week 1 / round 1 | Eight returned scores; new bests for Functions 4, 5, 6 and 7 |
| Week 2 / round 2 | Eight more returned scores; new bests for Functions 4, 5 and 7; 191 observations in total |
| Week 3 submission | Eight queries selected from the 191-observation snapshot and submitted; their return is outside this reporting cutoff |

Function 5 is the clearest improvement so far: its best observed score rose
from about **1,089** in the starting data to **3,933** after round 1 and
**8,662** after round 2. Function 4 also improved despite its scores remaining
negative. Function 7's best reached **2.075222** after round 2.
Functions 1, 2, 3 and 8 had not beaten their starting bests at this cutoff.

An experiment that does not produce a new best can still help me understand a
function. Function 1's first result, for example, improved coverage while
returning its lowest score so far. That distinction matters: learning more and
finding a better score are different outcomes, and I record both. A coverage
improvement alone does not show that I am closer to the maximum.

The [results index](results/README.md#module-14-reporting-cutoff) identifies the
round 2 evidence used here. The [rolling results guide](results/progress.md)
also retains later returns, which are excluded from this snapshot. The
[submission log](submissions/README.md) records the exact submitted strings
and their status.

## Module 14 deliverables

The third queries are submitted, and the first GitHub README draft is posted
on Canvas. The strategy reflection has been drafted against all five rubric
criteria, using only the Week 3 work. Reflection submission and the requested
peer comments are not yet confirmed in the project record.

## What can this work tell us?

It is still early. I do not know the true highest score for any function, so
“best observed” means the best answer seen so far. It does not establish a
global maximum. A good prediction error on this small dataset also does not
guarantee that a model will be reliable in an unexplored area.

The practical lesson I am looking for is how to make a defensible next decision
with limited evidence. The same tension appears when tuning a model, adjusting
a process or planning a product experiment: each test costs something, and
waiting for its answer limits how quickly you can adapt.

## Later work: Weeks 5–8

Later work is recorded separately from the Module 14 snapshot above. All eight
Week 5 queries were submitted, with confirmation recorded on 29 October 2026.
Their results arrived on **30 October at 14:57 GMT**, matching all eight
submitted inputs and raising the official total to **215 observations**.
Function 4 is the only new incumbent, at `0.6501304054949952`. The
[Week 6 observation and exploration reviews](notebooks/README.md#current-work-week-6-observation-and-exploration-reviews)
have saved executions and figures for all eight functions. The separate
[Week 6 prediction notebooks](results/week-06-model-review.md) now include neural
comparisons and offline GP/neural explorers. The [final Week 6 inputs](submissions/Week_06/README.md)
were submitted, confirmed by the project owner on **31 October 2026**. Results
arrived on **2 November at 07:28 GMT**; seven queries remain per function.
Function 1 follows the
central-region hunch using the signed-mean candidate, Function 5 makes one
exploration query, and Function 6 makes one focused neural-led test. The
original model proposals remain pre-submission evidence. The [Week 5 discussion
draft](docs/week-05-discussion-draft.md) was also posted, confirmed on the same
date. Its [surrogate comparisons](results/week-05-surrogate-comparison.md) use
207 official observations through round 4 and were run after query submission.
The reflection treats F5's suspected maximum as a hypothesis and explains why
the current F3 classifier should not guide queries.

The [round 6 record](submissions/round-06-results.json) raises the official
total to **223 observations**. The [Week 7 review](results/week-07-review.md)
links sixteen updated observation/model notebooks, per-function reports and
offline GP/neural explorers. The selection review records the agreed inputs
and forecasts at the prepared points.
[Week 7 selection](submissions/Week_07/README.md)

The round 7 return evaluates those eight selections. The
[Week 8 review](results/week-08-review.md) compares each return with the
recorded forecasts and links the models refitted on the updated data.

## Where to go next

| If you want to… | Read… |
| --- | --- |
| Understand why particular experiments were chosen | [Methodology](docs/methodology.md) — coverage, models, uncertainty and limitations |
| Trace a query from saved predictions to the portal return | [Function 6 worked example](docs/methodology.md#worked-example-for-function-6-in-round-6) · [decision record](submissions/Week_06/README.md#function-6-one-focused-neural-candidate-with-a-gp-cross-check) · [executed notebook](notebooks/Function_6/Week_06/model_predictions.ipynb) · [reproduction](docs/reproducing-the-analyses.md#week-6-model-predictions) |
| See the F5 replay and offline benchmark | [Module 17.2 technical checks](results/module-17-technical-checks.md) |
| See the results available for Module 14 | [Results index](results/README.md#module-14-reporting-cutoff) — round 1 and 2 evidence; later returns labelled separately |
| Inspect an individual function's analysis | [Notebook guide](notebooks/README.md#module-14-reporting-cutoff) — Week 3 evidence and the later workspace |
| Run the notebooks or rebuild a reading copy | [Reproducing the analyses](docs/reproducing-the-analyses.md) — setup, data snapshots and commands |
| Check the official task and submission rules | [Module 12 intake notes](docs/module-12-intake.md) — dated course requirements and sources |

The [documentation index](docs/README.md) also identifies the templates for the
final capstone deliverables. Those remain unfinished while the experiment is
in progress.
