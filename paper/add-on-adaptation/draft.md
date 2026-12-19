<!-- Written by build.py from draft.src.md and the results files. Edit draft.src.md, then run build.py. -->

# When does a feedback correction add to a model that is already strong?

> [!WARNING]
> **Working draft. Not ready for submission.** It does not meet three of the ten gates in
> [`docs/standards-and-gaps.md`](../../docs/standards-and-gaps.md#3-raised-scientific--engineering-standards-mandatory-going-forward)
> and only partly meets five more. [Section 7](#7-limits) lists each one. The follow-ups narrow the claims to
> specific models and datasets. The strongest cost result covers one grid.

*Repository:* `aviadr1/residual-memory-adapter`. *Studies, protocols and saved results:*
[`benchmarks/add-on/`](../../benchmarks/add-on/README.md). *Library:*
[`forecast.py`](../../src/residual_memory_adapter/forecast.py),
[`delivery.py`](../../src/residual_memory_adapter/delivery.py).
Every number below is filled in from a saved results file by [`build.py`](build.py).
The [appendix](#appendix-where-each-number-comes-from) gives the file and key for each one.
For deployment choices and research priorities, see [When to use residual memory](../../docs/when-to-use-rma.md).

## Abstract

Adapters that learn from deployment feedback are usually reported against a frozen
model. We ask a harder question. When the base model is already strong and kept up to
date, such as gradient-boosted trees refitted every month, a pretrained forecasting
model or a modern encoder with a trained head, does a correction fitted from feedback
still add accuracy, and what does it cost? We report thirteen studies across forecasting,
search, text, image and tabular tasks. Each is scored against the reference named in
its protocol, and where another arm scored higher we report that arm beside it. Null
and negative results get the same space as positive ones.

In the original forecasting and tabular studies the package's default adapter, a bank of kernel
memories mixed online (RMA), did not improve a strong base. It had lower error than a matched global mixer on
4 of 8 forecasting series, with a median RMSE change of −0.29%. It
had higher RMSE than the bare tree on both TabReD tasks, made no measurable difference
to a tree correction of NYISO load forecasts, and lost to refitting on two
classification tasks. Fresh labels of the kind the base model was trained on were
better spent refitting it.

Corrections helped where the feedback held something the base model had not been
given or could not use. On 65,327 Olist orders, counting the orders still in transit lowered the
RMSE of monthly refitted LightGBM by 4.91% (95% interval 0.30 to 8.70). The
same orders with CatBoost gave 4.85%, which checks the base model and is not a
second dataset. On 12 US grid regions, a one-weight blend of Chronos-3 with a separately
corrected operator forecast lowered median RMSE by 2.14% (1.27 to 3.28)
against Chronos-3 given the same operator forecast as input. We chose that comparison
after seeing the scores. On a second panel the blend missed its replication target
(0.357%, −0.035 to 0.790, 8 wins in 12 regions).
In scientific search, a local memory
of judged query and document pairs raised nDCG@10 over a trained logistic head by
0.0291 on NFCorpus and 0.0589
on SciFact. A split made after scoring showed that the SciFact gain came only from
queries whose relevant documents had been judged before, and that the correction
lowered the score on the rest.

Where a gain appeared, a much smaller correction usually recovered most of it at a
fraction of the default adapter's cost. SciFact is the exception: the full pair memory
beat every cheaper lookup we tried. Measured against the strong base itself, the cost
evidence is weaker. A 13-weight correction of NYISO's forecast used 20.5%
of the CPU time of monthly tree refits, the interval on the accuracy difference
includes zero, and a frozen tree was cheaper still.

A separate test on three previously unscored NYISO years identified a useful
cost tradeoff. A yearly tree with thirteen residual weights used 71.0%
less model CPU time than monthly refits and met a half-percent accuracy margin.
This was a prespecified secondary candidate on one grid. Against the most
accurate monthly model it used 87.4% less CPU and had
0.87% higher error. We chose that comparison after scoring.

No study was registered outside this repository. We state the pattern as a hypothesis,
made after the results, and distinguish completed follow-ups from open tests.

## 1. The question

A deployed model keeps receiving feedback after it is trained: outcomes of its own
predictions, the judgments of users, the forecasts of other systems. An adapter is a
small component that uses this feedback to adjust the model's output and leaves the
model itself alone. It can be switched off, and the original prediction is always
kept.

Earlier drafts in this repository compared adapters with a frozen model. An
[audit](../../docs/standards-and-gaps.md) found that most of the reported gain over a
frozen classifier came from two-parameter recalibration, and that several held-out
tests were null. A frozen model is a weak reference, because in practice a team can
recalibrate it or train it again.

This draft changes the reference. In each study the base model is already strong for
its task, and wherever we could it is also refreshed on the same feedback the adapter
sees. We ask three things:

1. Does the default adapter add accuracy on top of such a base?
2. If it does not, does any correction add accuracy, and what distinguishes the cases
   where one does?
3. What does the correction cost next to the alternatives: refitting the base, or a
   simpler correction?

## 2. What was compared

### Base models and references

| Study | Task | Strong reference |
| :--- | :--- | :--- |
| [Eight series](../../benchmarks/add-on/eight-series/README.md) | One-block-ahead forecasts on eight univariate series | LightGBM refitted every ten batches, with the adapter's global mixer and no local memory |
| [Checkout delivery](../../benchmarks/add-on/delivery-olist/README.md) and [orders in transit](../../benchmarks/add-on/delivery-pending-orders/README.md) | Days from checkout to receipt, Olist | LightGBM or CatBoost refitted every month on mature orders |
| [NYISO](../../benchmarks/add-on/grid-load-nyiso/README.md) | Day-ahead hourly load in 11 zones | The operator's archived forecast, then a tree correction of it, frozen or refitted monthly |
| [Chronos-3 and EIA](../../benchmarks/add-on/grid-load-chronos/README.md) | Next 24 hours of demand in 12 balancing authorities | Frozen Chronos-3 Base, with and without the operator forecast as a covariate |
| [TabReD](../../benchmarks/add-on/order-duration-tabred/README.md) | Cooking time and delivery time | CatBoost, checked against published five-model ensembles |
| [Scientific search](../../benchmarks/add-on/search-reranking/README.md) | Reranking the top 30 dense candidates, NFCorpus and SciFact | A logistic head on BGE and BM25 scores trained on the same judgments, and a MiniLM cross-encoder |
| [Request routing](../../benchmarks/add-on/intent-routing/README.md) | Intent classification from ten examples per class, BANKING77 and CLINC150 | Calibrated kernel ridge and logistic regression on frozen Qwen3 and BGE embeddings |
| [Aerial imagery](../../benchmarks/add-on/aerial-imagery/README.md) | Scene classification across two image collections | Logistic heads on frozen SigLIP 2 embeddings |
| [Retail and insurance](../../benchmarks/add-on/retail-insurance/README.md) | Offer acceptance and quote conversion | Tuned LightGBM, refitted with the new labels |

### Corrections

**The default adapter (RMA).** `ResidualMemoryAdapter` for trees and
`RepresentationAdapter` for embeddings store recent examples with the base model's
error on each. Several experts each estimate a correction from stored neighbours at a
different scale, and an online mixer weights them against the uncorrected prediction
by past loss. In search the stored examples are query and document pairs.

**`ForecastAdapter`.** For point forecasts whose labels arrive one block at a time.
It has no memory of neighbours. It fits one ridge regression of past errors on the
shape of the current forecast, lagged errors and per-lead error averages, and shrinks
the result by how well its earlier corrections did.

**Four small corrections.** Each was written for one study after a more general
adapter had been scored there.

* *Pending orders.* [`PendingOrderAdapter`](../../src/residual_memory_adapter/delivery.py)
  compares the number of deliveries observed each day with the number expected from
  the age of every order still in transit, and turns the ratio into a change in
  predicted duration. It uses one global rate and one per destination region.
* *Thirteen weights.* A linear correction of the operator's forecast from means and
  medians of its recent errors, by zone and by zone and hour, over 7, 28 and 91 days,
  plus the change from the previous forecast vintage. The weights are fitted once on
  the previous year.
* *One blend weight.* [`ForecastBlend`](../../src/residual_memory_adapter/forecast.py)
  learns a single weight in [0, 1] between two forecasts from their past errors.
* *Local residual.* For classifiers with few labels: store each training example's
  out-of-fold error, and add a similarity-weighted average of those errors to the
  calibrated logits.

### Scoring

Every forecasting study is a replay in time order. A correction may use only labels
and forecasts that were available before each prediction was issued. The Olist
studies carry tests that perturb future receipts and immature labels to confirm it.
Classification and search studies use fixed train and test splits, and no test
label enters fitting or selection.

Differences are paired. Intervals are 95% bootstrap intervals that resample the unit
the errors depend on: blocks of days for forecasts, whole test dates for the tabular
classifiers, queries for search, intents or classes for the classifiers. The Olist,
eight-series, TabReD and retail studies use three seeds, and the intent study five
support draws. The search, aerial, NYISO
and Chronos studies are single runs, and their intervals describe the test sample and
not the variation between fits.

Each study carries one of three status words. **Local protocol** means the rules were
written in the repository before scoring and registered nowhere else. **Exploratory**
means the data had been examined before the comparison was chosen. **Post-hoc** means
the comparison was added after the scores were seen.

## 3. Results

Throughout, a positive difference favours the add-on and a negative one is a loss.
For forecasts the difference is the percentage reduction in error, so a negative
percentage is an increase in error. For search it is nDCG@10, for classifiers accuracy
points, and for the tabular classifiers ROC AUC. Brackets hold 95% intervals.

| Study | Reference | Add-on | Difference | 95% interval | Status |
| :--- | :--- | :--- | ---: | :--- | :--- |
| Eight series | Refit trees with global mixer | Default local experts | median −0.29%, 4 of 8 lower | sign test p = 1.00 | Local protocol |
| TabReD, cooking time | Compact CatBoost | Default RMA | −1.06% | −2.96 to 0.57 | Local protocol |
| TabReD, delivery time | Compact CatBoost | Default RMA | −1.13% | −1.41 to −0.75 | Local protocol |
| Olist | Monthly LightGBM | Default RMA between refits | −2.11% | −4.85 to 0.79 | Local protocol |
| NYISO, 2025 | Frozen tree correction | Default RMA | −0.11% | −2.88 to 2.43 | Local protocol |
| Chronos-3, January to June | Chronos-3 | `ForecastAdapter` on its own errors | median −0.08% | −0.29 to 0.04 | Local protocol |
| Retail offers | Refitted LightGBM | Default RMA instead of refitting | −0.0134 | −0.0196 to −0.0082 | Local protocol |
| Insurance quotes | Refitted LightGBM | Default RMA instead of refitting | −0.0020 | −0.0026 to −0.0014 | Local protocol |
| Aerial imagery | Additive logistic head | Default adapter | 0.41 | −1.58 to 2.73 | Local protocol |
| Olist | Monthly LightGBM | Pending orders by region | 4.91% | 0.30 to 8.70 | Exploratory |
| Olist, same orders | Monthly CatBoost | Pending orders by region | 4.85% | 0.12 to 8.74 | Exploratory, protocol written before this run |
| Chronos-3, July to November | Chronos-3 with operator input | One blend weight with corrected operator | median 2.14% | 1.27 to 3.28 | Post-hoc |
| NYISO, 2026 | Monthly refitted tree correction | Thirteen weights instead of the tree | 0.91% | −0.59 to 2.47 | Second protocol, written after the 2025 scores |
| NFCorpus | Logistic head | Pair memory (RMA) | 0.0291 | 0.0187 to 0.0398 | Local protocol |
| SciFact | Logistic head | Pair memory (RMA) | 0.0589 | 0.0373 to 0.0819 | Local protocol |
| BANKING77, Qwen3 | Calibrated kernel ridge | Default RMA | 0.64 | 0.27 to 1.03 | Exploratory |
| BANKING77, BGE | Calibrated kernel ridge | Default RMA | 0.50 | 0.20 to 0.82 | Exploratory |
| CLINC150, Qwen3 | Calibrated kernel ridge | Local residual | 0.28 | 0.08 to 0.53 | Protocol written before this dataset was scored |
| CLINC150, BGE | Calibrated kernel ridge | Local residual | 0.32 | 0.12 to 0.55 | Protocol written before this dataset was scored |

The two Olist rows with pending orders share every order, so they are one result with
a check on the base model. The rows are not independent trials, and we do not count
wins across them.

### Corrections from the base model's own errors

**Eight series.** The protocol asked for a median RMSE reduction of at least 3%, five
series with a positive interval and a sign test significant at the 5% level. The result
was 4 of 8, a median of −0.29%, 2 positive intervals
and p = 1.00. One series, Zurich, improved by 11.48%
(2.67 to 20.74) and carries most of the mean. The test missed all three targets.
Against the best control without local experts, chosen in hindsight for each series,
the adapter won on Zurich alone.

**TabReD.** A single 400-tree CatBoost came within 0.49% and
0.29% of the published ensemble scores on the two tasks. Adding the default
adapter raised RMSE from 0.4830 to 0.4881 and from 0.5477
to 0.5539. The trees saw only training rows. The adapter also saw the last
8,192 validation labels, and still did worse. Against the adapter's own global mixer,
the local experts scored −1.09% (−1.56 to −0.63) and
−0.53% (−0.69 to −0.34). With delayed labels arriving during
the test week the difference from the bare tree was −0.40% (−1.77 to 0.79) and 0.24%
(−0.20 to 0.69).

**Olist.** Receipt-driven RMA added between monthly refits changed RMSE by
−2.11% (−4.85 to 0.79). Replacing the refits with a frozen tree plus RMA
changed it by −3.61% (−5.94 to −0.87), a loss. The adapter lowered mean
absolute error from 5.137 to 4.936 days and moved bias
from −0.88 to −2.32 days: fast deliveries report
first, so learning from receipts alone pulls every forecast early.

**NYISO, 2025.** A frozen tree correction took the operator's mean absolute error
from 57.634 to 48.432 MW. Adding the default adapter gave
48.487 MW, a change of −0.11% (−2.88 to 2.43). Monthly
refits gave 47.061 MW, and the adapter was −3.03%
(−5.46 to −0.85) against them.

**Chronos-3 on its own errors.** Correcting Chronos-3 from its past errors lowered
RMSE in 4 of 12 regions in January to June (median −0.08%,
−0.29 to 0.04) and in 1 of 12 in July to November (median
−0.06%, −0.18 to 0.01). The same adapter on the operators' own forecasts
lowered median RMSE by 43.95% and 47.62%. Much of that is a
persistent hourly offset: against subtracting last week's mean error for each hour,
the gain was 9.90% (8.19 to 13.92) and 8.30%
(7.83 to 11.87). A strong pretrained
model left little for its own errors to correct, and a weak published forecast left a
great deal.

**Retail and insurance.** RMA raised AUC over the frozen classifier, from
0.5681 to 0.6064 on offers and from 0.9586 to
0.9594 on quotes. Refitting the trees with the same labels reached
0.6198 and 0.9614. The difference between RMA and the refit was
−0.0134 (−0.0196 to −0.0082) and −0.0020
(−0.0026 to −0.0014). Eighty extra shallow trees fitted with the frozen
model's log odds as an offset, an exploratory control, reached 0.6266 and 0.9606.

**Aerial imagery.** The default adapter raised frozen SigLIP 2 accuracy from
79.58% to 86.69%. A plain logistic head reached
87.29%, and the difference between the adapter and the additive
logistic head was 0.41 points (−1.58 to 2.73). The adapter had
the lowest log loss, 0.386 against 0.440 for the additive
head and 1.021 for the plain one. Its accuracy result is inconclusive.

### Feedback that tells the base model something new

**Orders still in transit.** A tree refitted on delivered orders knows nothing about
the orders that have not arrived. Their ages say how fast the network is moving now.
The pending-order correction lowered monthly LightGBM RMSE from 6.831
to 6.496 days, 4.91% (0.30 to 8.70), with lower RMSE in
8 of 10 months and bias moving from −0.88 to
−0.03 days. The gain in mean absolute error was 3.08%
(−1.28 to 7.63), which includes zero. The regional rate added 1.26%
(0.60 to 1.89) over the global rate alone. On 6,512 later orders
the RMSE gain was 5.00%, from a single month.

With monthly CatBoost on the same orders the gain was 4.85% (0.12 to 8.74),
in 7 of 10 months. A rolling seven-day bias correction, the simple online
control, raised CatBoost RMSE from 6.800 to 6.843, and the
pending-order correction beat it by 5.43% (1.29 to 10.04).

Both lower bounds are close to zero. The intervals rest on about ten 30-day blocks
from one marketplace and take no account of the approaches we tried first.

**A second forecaster.** Chronos-3 can take the operator's forecast as a covariate.
Correcting that model from its own errors lowered RMSE in 6 of
12 regions (median 0.07%, −0.04 to 0.20). A regression on the
disagreement between the two forecasts, the method the second protocol named,
lowered it in 10 of 12 (median 1.24%, 0.53 to 2.52).
A single learned weight between Chronos-3 and the separately corrected operator
forecast did better than both: lower RMSE in 12 of 12 regions, median
2.14% (1.27 to 3.28) over 43,504 hours, and
8.32% (5.46 to 10.96) against the corrected
operator alone. The disagreement regression against the blend was
−0.23% (−1.06 to −0.05). The blend was computed after the disagreement regression had been
scored. [Section 5](#5-follow-up-tests) reports the unsuccessful replication.

**Recent errors of an outside forecast.** In 2026 the thirteen-weight correction
lowered NYISO's mean absolute error from 60.241 to 49.561
MW over 88,176 zone-hours. That is 17.73%
(14.61 to 21.08) against the raw operator forecast and 6.40%
(5.05 to 7.79) against a seven-day zone bias correction. Against the tree
corrections it was 1.30% (−0.28 to 2.93) for the frozen tree
and 0.91% (−0.59 to 2.47) for monthly refits. It matched the
trees and did not beat them. This is a correction in place of the tree and was not
tested on top of it.

**Documents judged before.** In search the adapter stores query and document pairs
with their relevance labels. It raised nDCG@10 over the logistic head from
0.3795 to 0.4086 on NFCorpus and from
0.7608 to 0.8197 on SciFact. After scoring we split the
SciFact queries by whether any relevant document had also been relevant to a training
query.

| SciFact queries | Count | Logistic head | Logistic + kNN | Logistic + RMA |
| :--- | ---: | ---: | ---: | ---: |
| A relevant document was judged in training | 165 | 0.7443 | 0.8290 | 0.8684 |
| None was | 135 | 0.7810 | 0.7505 | 0.7601 |

The whole gain came from the first group. In the second the correction lowered the
score. All 323 NFCorpus test queries fall in the first group. The
adapter is recalling judged documents. It is not learning relevance that carries over
to new documents. A simpler use of the same memory, a weighted vote of neighbouring
labels, matched it on NFCorpus (RMA minus vote −0.0013,
−0.0063 to 0.0034) and trailed it on SciFact
(0.0260, 0.0124 to 0.0403). The logistic head
reads scores and ranks, so it cannot recall a document. We did not try a trained head
on the pair embeddings, which could.

The MiniLM cross-encoder scored 0.3616 and
0.7040, below the logistic head on both. It is a small, older
reranker and was not trained on these judgments. These scores say nothing about a
current reranker. Section 5 tests a calibrated BGE cross-encoder separately.

**A few labelled examples.** On BANKING77 the default adapter added
1.45 and 1.06 accuracy points to class-mean
classifiers, and 0.64 (0.27 to 1.03) and 0.50
(0.20 to 0.82) to calibrated kernel ridge. With BGE, plain logistic
regression at 87.01% was still above kernel ridge with the adapter at
86.58%. The local residual was written after those scores and then
tested on CLINC150 under a protocol fixed before that dataset was scored. It added
0.28 (0.08 to 0.53) and 0.32 (0.12 to 0.55)
points. The gains are small. The same residual on logistic heads, an
exploratory follow-up, gave 0.79 (0.34 to 1.30), 0.38
(−0.01 to 0.78) and, on the aerial images, 0.49
(−0.04 to 1.39).

### Cost

All times are from one shared desktop machine under other load. They indicate the
order of magnitude and are not benchmarks of latency.

**A small correction against the default adapter.**

| Study | Default adapter | Small correction | Accuracy difference, small minus default |
| :--- | ---: | ---: | :--- |
| BANKING77, Qwen3: inference seconds | 11.19 | 0.167 | 0.17 points (0.02 to 0.34) |
| BANKING77, BGE: inference seconds | 10.28 | 0.084 | −0.01 points (−0.16 to 0.12) |
| NFCorpus: correction seconds, document lookup | 8.63 | 0.019 | 0.4061 against 0.4086 nDCG@10 |
| SciFact: correction seconds, document lookup | 2.10 | 0.003 | 0.8019 against 0.8197 nDCG@10 |

The local residual was 67 and 122 times
faster at inference than the default adapter for the same or slightly better accuracy.
This compares two of our own methods and says nothing about cost against a strong
outside baseline. In search, looking up a document's past errors weighted by query
similarity came within 0.0026
(−0.0051 to 0.0102) of the pair memory on NFCorpus. On SciFact the
pair memory beat the best lookup by 0.0178
(0.0065 to 0.0295). The lookup timer covers three controls scored
together, and the lookups were added after the document-reuse result was seen.

**A correction against refitting the base.**

| Study | Arm | CPU seconds | RMSE or MAE |
| :--- | :--- | ---: | ---: |
| Olist, per seed | Frozen tree | 0.52 | 6.941 |
| | Frozen tree + pending orders | 1.14 | 6.560 |
| | Monthly refit | 4.20 | 6.831 |
| | Monthly refit + pending orders | 7.83 | 6.496 |
| NYISO 2026 | Frozen tree | 1.50 | 50.212 |
| | Thirteen weights | 3.27 | 49.561 |
| | Monthly refit | 15.91 | 50.015 |

On Olist, a frozen tree with the pending-order correction used
27% of the CPU time of monthly refits. Its RMSE difference from
the monthly refit was 3.96% (−1.34 to 8.15), which includes
zero, and in the extra month the correction did not help the frozen tree at all
(4.945 against 4.948). The most accurate arm, refit plus
correction, cost 1.87 times the refit alone. On NYISO the thirteen
weights used 20.5% of the monthly refit's CPU time with a difference of
0.91% (−0.59 to 2.47), but the frozen tree used less than half
the CPU time of the weights and its interval against them also includes zero. Neither
study shows that a cheap correction beats a refit. Both show that it was not
measurably worse at a fraction of the cost, over one test period each.

**Where the adapter cost more.** On retail offers, RMA used 210.1 CPU
seconds in total across three seeds and the parameter search, against
49.3 for the refit, which was also more accurate. On insurance quotes the two cost 676.1 and
648.1. On the aerial images the adapter took 1,409 ms to
predict against 6.2 ms for the logistic head. In search, the pair
memory's correction took 3.61 s on SciFact and
13.45 s on NFCorpus on CPU. MiniLM on a GPU took
8.62 s and 12.38 s, so the memory
was faster on one dataset and slower on the other. The logistic head alone scored
the NFCorpus test set in 0.0019 s. On TabReD the compact tree
was 3.6 and 3.8 times faster in total than the
1,600-tree model at nearly the same error. That saving belongs to the tree. The
adapter made it worse.

The corrections are cheap next to the pretrained models they sit on. The Chronos-3
calls took 42.47 s on a GPU in the first period and
71.80 s in the second, and the corrections 0.48 s
and 1.04 s on CPU. The blend weight itself was outside these
timers.

## 4. A hypothesis, made after the results

We did not predict the pattern above. We offer it as a hypothesis for the tests in
[Section 5](#5-follow-up-tests).

> A feedback correction adds to a strong base model when the feedback contains
> something the model was not given or cannot represent. Fresh labels of the kind the
> model was trained on are better spent refitting it.

In each study where a correction helped, we can name what the base model lacked:

| Study | What the base model lacked |
| :--- | :--- |
| Olist | Not given: the ages of orders still in transit. The tree trains on delivered orders. |
| Chronos-3 blend | Not given: the operator's forecast with its recent bias removed. Being frozen, the model also cannot learn which of the two has been more accurate lately in a region. |
| NYISO | Not given: the operator's own recent errors. The tree corrections are given its mean error by zone over the last seven days, and against the trees the gain stopped. |
| Search | Cannot represent: which documents were judged relevant before. The logistic head reads only scores and ranks. |
| Request routing | Unclear. The classifier was trained on the same examples whose errors the correction stores. |

Where the default adapter failed, it was given fresh labels of the kind the base
model was trained on. Where we also refitted the base on those labels, the refit did
better: Olist, retail and NYISO in 2025. On TabReD and on NYISO in 2025 the adapter had
labels the base model had not seen and still did not improve it. Chronos-3's own
errors held little that a rolling offset would not find.

The hypothesis is weak in four ways. It was formed after the results, so the table
above cannot test it. "Something the model was not given or cannot represent" is easy
to name afterwards and is not yet defined well enough to apply beforehand. The search
row may only show that the head we chose was too small, and the routing row does not
fit. And each row is one dataset or one system.

We named a second panel of grid regions as a potential refutation. The blend
missed its target there. We therefore use the hypothesis only to suggest which
signals to test. A signal missing from the base is insufficient by itself to
predict a reliable improvement.

## 5. Follow-up tests

**Chronos-3 blend.** The second panel used 12 different EIA balancing authorities
from January through November 2026. These regions share a reporting system and
calendar with the first panel. New York also appears in the separate NYISO study.
The comparison tests transfer to other regions, with no claim about which regions
the pretrained model had seen. The interval resamples seven-day blocks jointly
across regions.

| Against Chronos-3 with the operator input | Regions won | Median RMSE reduction | 95% interval |
| :--- | ---: | ---: | :--- |
| Blend, January through November | 8/12 | 0.357% | −0.035 to 0.790 |
| Blend, January through June only | 6/12 | 0.040% | −0.108 to 0.617 |
| Chronos-3 corrected from its own errors | 2/12 | −0.069% | −0.147 to −0.007 |
| Corrected operator forecast alone | 1/12 | −12.077% | −38.014 to −9.695 |

The primary rule required at least nine wins and a positive lower bound. Both
conditions failed. January through June, which avoids the dates of the original
post-hoc comparison, also missed both. The data remain compatible with a small
gain. They do not justify recommending the blend or replacing Chronos-3 with the
cheaper corrected operator forecast.

**Selective routing.** An exploratory follow-up reused the CLINC150 requests.
The optional gate assigned lower weights to out-of-scope requests on average.
But a separate leave-one-out test required the estimated gain to exceed one
standard error. It set the overall correction strength to zero on all five
draws with each encoder. Accuracy changed by 0.00 points for Qwen and
0.00 for BGE. The gated rule gave up the original gains. A useful
replacement must preserve in-scope gains while limiting changes on unfamiliar
requests.

### Three follow-ups to the original studies

**Matching monthly refits on less CPU.** The [NYISO replication](../../benchmarks/add-on/grid-load-nyiso-replication/README.md)
uses 2022–2024 for decisions and keeps previously examined 2025–2026 separate.
The target was to spend at most half the model CPU time and rule out a loss of
more than half a percent in MAE against the monthly tree, while improving on the
yearly tree. The study also required consistency across years.

| NYISO correction | MAE (MW) | CPU seconds |
| --- | ---: | ---: |
| Plain monthly tree | 42.072 | 42.48 |
| Yearly tree plus thirteen weights | 41.973 | 12.33 |
| Monthly tree trained with the memory features | 41.610 | 97.88 |

The primary standalone correction gained 0.10% (95% interval
−0.67 to 0.87), missing the margin. The secondary yearly hybrid gained
0.24% (−0.27 to 0.74). It passed the
efficiency rule, with no adjustment for testing two candidates. The interval still
allows a small accuracy loss. The independent implementation verified accuracy.
Timing came from the main run alone and excludes shared data preparation.
The post-hoc comparison with the best monthly tree puts the hybrid's excess
MAE at 0.87% (0.28 to 1.49). It cannot claim the same accuracy
tolerance against that model.

Adding the correction to monthly refits gained 0.85%
(0.42 to 1.29) overall, but lost slightly in 2023 and
missed the requirement to improve every year.

**Giving trees the backlog.** We added six waiting counts to monthly LightGBM
and compared the same model with and without the regional correction.
Positive values mean lower RMSE with the correction.

| Stream | RMSE reduction (%) | 95% interval |
| --- | ---: | ---: |
| [Olist, exploratory](../../benchmarks/add-on/delivery-pending-orders/README.md) | 3.24 | 0.53 to 5.48 |
| Chicago sanitation | 0.89 | 0.27 to 1.56 |
| NYC environmental protection | 0.53 | −0.74 to 2.15 |
| NYC housing | −0.70 | −1.32 to −0.10 |

Only Chicago passed both stream tests in the [municipal study](../../benchmarks/add-on/service-requests-311/README.md).
The regional adapter over a plain monthly tree averaged 1.00% gain.
Neither cross-stream criterion passed. Counts alone improved on the plain model in
all three streams. In Chicago a simple rolling bias correction on the plain tree
came close to the regional method. Administrative closure differs from delivery,
and the city results do not establish transfer to another retail marketplace.

**A calibrated cross-encoder.** The [reranker study](../../benchmarks/add-on/search-reranking-sota/README.md)
kept the same thirty candidates per query. Fast document memory improved
BGE-reranker-v2-m3 by 0.0321 nDCG@10 on NFCorpus
(0.0200 to 0.0442) and 0.0475 on SciFact (0.0305 to 0.0666).
Both test sets had been inspected before. All NFCorpus queries shared a relevant
document with training. On SciFact the gain was 0.0863 on the 165 such
queries and zero on the other 135. The hybrid changed that latter score by
−0.0092 (−0.0203 to −0.0005). The fast method did not clearly beat
kNN on either collection. Validation switched it off for FiQA, the fresh collection.
Mixed cache timing conventions prevent a pipeline speed claim.

## 6. Two practical aims

The project set out to do two things. The evidence for each is uneven.

**Adding to a strong model.** The most promising cases are pending orders on
Olist and Chicago, and repeat-document memory on a calibrated cross-encoder. Neither establishes a general improvement over current best methods.
The original Chronos-3 blend gain failed its replication criterion. The local
residual on CLINC150 followed a rule fixed before that dataset was scored and added
about a third of an accuracy point, with both intervals above zero. In the
forecasting and tabular studies, the default adapter did not beat the strong
refit or recalibration controls. On frozen embeddings, a single local expert
improved search ranking and the default adapter added about half an accuracy
point to the kernel classifiers on BANKING77.

**Matching a strong model with less computation.** An interval that spans zero
cannot by itself establish comparable performance. Choose an acceptable loss
before scoring and require the interval to rule out worse losses. Count the
whole prediction and update path. Two candidates are the frozen tree with pending orders
on Olist and the thirteen weights on NYISO, at 27% and
20.5% of the refit's CPU time, each with an accuracy interval that
includes zero. Neither original comparison established a prespecified accuracy margin.
The yearly hybrid in Section 5 subsequently cleared that bar against plain monthly refits.
The large speedups in routing measure only the correction step against our
own default adapter.

## 7. Limits

* **Limited replication.** Olist is one marketplace over ten months.
  The NYISO years share one grid and operator. NFCorpus and SciFact are
  two small collections.
* **Comparisons chosen late.** The pending-order correction, the blend, the lookups
  and the local residual were all written after the default adapter had been scored on
  the same data. The intervals do not account for this.
* **Short blocks.** The Olist intervals use about ten blocks. TabReD has one test
  week. The retail offers test has six days.
* **Single fits.** Aerial and Chronos results use single runs. Search reuses cached GPU scores. NYISO CPU timing was measured once per delay.
* **Release times are approximate.** The NYISO and EIA archives do not record what was
  visible at the time a forecast was issued. We assumed it.
* **One anomalous region.** TVA's base RMSE is 1,101 in January to June and
  42,930 in July to November in the saved results, which points to a few bad
  readings. We report medians across regions, which one region cannot move far, and
  have not audited the readings.
* **Search generalization.** The modern reranker uses two previously examined
  collections and one fresh collection where the correction stayed off.
* **Costs are indicative.** One machine, shared, with some timers covering different
  work in different arms.

Against the ten gates:

| Gate | Standing | Why |
| :--- | :--- | :--- |
| 1. Competitive reference | Partly | Forecast and tabular studies use refitted or corrected bases with a recalibration or bias control, but the rolling-bias control on Olist was run only with CatBoost. The search, routing and aerial studies have no online ridge residual anchored on the frozen model, which the gate asks for, and the new cross-encoder comparison reuses two collections. |
| 2. Equal features | Partly | Arms in a study read the same features or embeddings, except in search, where the head reads scores and ranks and the memory reads pair embeddings. The kNN control reads the same memory. |
| 3. Causal and oracle tuning | Partly | Settings are chosen on training or validation data. No oracle sweeps of the comparators were run. |
| 4. Real shift | Met | No shift is injected. Forecast and tabular data follow real timestamps. The search and routing studies have no shift and test feedback from few labels. |
| 5. Uncertainty and non-duplication | Not met | Four studies are single runs. Search intervals resample queries and not blocks. Only the eight series have a test across streams. LightGBM and CatBoost on Olist are reported as one result. |
| 6. Script to table | Partly | Every number is read from a saved file by `build.py`, and seven studies recompute their results in CI. Three keep only a summary file, and the GPU runs cannot be repeated in CI. |
| 7. Abstract matches tables | Met | The abstract's numbers are filled from the same files as the tables, and `check.py` asserts the direction of each interval the text describes. Which studies a sentence covers is checked by reading and not by the script. |
| 8. Pruning | Not met | No added mechanism has been ablated on data it was not developed on. |
| 9. Terminology | Partly | The corrections are described by what they compute. The mixer and its guarantees are not restated here and no proof is claimed for any correction in this draft. |
| 10. Hypotheses in advance, negative results shown | Not met | Negative results have equal space. The hypothesis was made after the results and is labelled so. Nothing was registered outside the repository. |

## 8. Related work

This section is incomplete. It lists only work already cited in the repository, and a
submission would need a proper survey.

Online recalibration is the closest simple competitor to any feedback correction
(Gupta and Ramdas, *Online Platt Scaling with Calibeating*, ICML 2023). Memory-based
learners for drifting streams go back to self-adjusting kNN (Losing, Hammer and
Wersing, ICDM 2016), and the mixing of experts by past loss to Fixed-Share (Herbster
and Warmuth, 1998). For vision-language models, training-free caches of test-time
features are the nearest relative of the embedding adapter (Karmanov et al., CVPR
2024).

On delayed outcomes, [Chapelle](https://wnzhang.net/share/rtb-papers/delayed-feedback.pdf)
separates a conversion that has not happened yet from one that never will, and
[Schlisselberg et al.](https://arxiv.org/abs/2408.15158) study bandits where the
delay is itself the payoff. The pending-order correction scores the restricted mean
duration, as in [Tian, Zhao and Wei](https://doi.org/10.1093/biostatistics/kxt050),
and is an online adjustment to a point forecast where
[Barnwal, Cho and Hocking](https://arxiv.org/pdf/2006.04920) fit censored outcomes
inside the tree. [Davis et al.](https://pubmed.ncbi.nlm.nih.gov/32308897/) compare
keeping a clinical model fixed, refitting it and recalibrating it.

For tabular data under temporal shift, [TabReD](https://github.com/yandex-research/tabred)
(Rubachev et al., ICLR 2025) supplies the two order-duration tasks and their
published scores, and [TabM](https://arxiv.org/pdf/2410.24210) reports a matching
CatBoost score. The repository also lists
[Lee et al.](https://proceedings.mlr.press/v267/lee25ag.html) and
[EPOC](https://arxiv.org/abs/2609.30929) as related work on lightweight adaptation and
online correction of forecasting models. We have not compared against either.

## 9. Reproducing the numbers

```sh
python -m pip install -e ".[dev]"
python paper/add-on-adaptation/check.py
for check in benchmarks/add-on/*/check.py; do python "$check"; done
```

`check.py` here rebuilds this file from [`draft.src.md`](draft.src.md) and the saved
results and fails if the two differ. It also fails if the source contains a number
with a decimal point, so every such number comes from a results file. Counts of
months, regions and series are typed by hand. The checks under `benchmarks/add-on/`
recompute seven studies' original results from their saved per-row or per-day losses.
For the two follow-ups in Section 5, this draft includes only aggregate snapshots.
The paper checks their verdicts and values. Replaying the underlying losses
requires the separate study code and data described in the [source notes](README.md#follow-up-sources).
Rerunning a study from raw data needs the downloads and, for some studies, a GPU. Each
study's README gives the commands.

To change the text, edit `draft.src.md` and run `python paper/add-on-adaptation/build.py`.

## Appendix: where each number comes from

Names are the placeholders used in `draft.src.md`, in order of first use. Keys are
paths into the JSON file. [`claims.py`](claims.py) holds the full list.

| Name | Printed | Results file | Key |
| :--- | ---: | :--- | :--- |
| `ei.wins` | 4 | [eight-series/results.json](../../benchmarks/add-on/eight-series/results/results.json) | `overall.wins` |
| `ei.median` | −0.29 | [eight-series/results.json](../../benchmarks/add-on/eight-series/results/results.json) | `overall.median_gain_pct` |
| `om.orders` | 65,327 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.orders` |
| `om.gain` | 4.91 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.contrasts.omhc_monthly_vs_monthly.rmse_gain_pct` |
| `om.gain.ci` | 0.30 to 8.70 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.contrasts.omhc_monthly_vs_monthly.rmse_ci95_pct` |
| `cb.gain` | 4.85 | [delivery-pending-orders/catboost-results.json](../../benchmarks/add-on/delivery-pending-orders/results/catboost-results.json) | `original.contrasts.regional_vs_bare.gain_pct` |
| `ch2.blend` | 2.14 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.blend_analysis.vs.base.median_gain_pct` |
| `ch2.blend.ci` | 1.27 to 3.28 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.blend_analysis.vs.base.ci95_pct` |
| `rep.blend` | 0.357 | [grid-load-chronos/chronos-replication-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-replication-results.json) | `scores.vs_chronos_cov.blend_with_adapted_operator.median_gain_pct` |
| `rep.blend.ci` | −0.035 to 0.790 | [grid-load-chronos/chronos-replication-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-replication-results.json) | `scores.vs_chronos_cov.blend_with_adapted_operator.ci95_pct` |
| `rep.blend.wins` | 8 | [grid-load-chronos/chronos-replication-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-replication-results.json) | `scores.vs_chronos_cov.blend_with_adapted_operator.wins` |
| `se.nfcorpus.rma_minus_logistic` | 0.0291 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `nfcorpus.rma_minus.logistic.mean` |
| `se.scifact.rma_minus_logistic` | 0.0589 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `scifact.rma_minus.logistic.mean` |
| `ny26.cpu.share` | 20.5 | [grid-load-nyiso/nyiso-2026-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-2026-results.json) | `cpu_seconds.memory` as a percentage of `cpu_seconds.monthly` |
| `multi.saving` | 71.0 | [grid-load-nyiso-replication/stronger-comparison.json](../../benchmarks/add-on/grid-load-nyiso-replication/results/stronger-comparison.json) | `saving_vs_monthly_pct` |
| `multi.best_saving` | 87.4 | [grid-load-nyiso-replication/stronger-comparison.json](../../benchmarks/add-on/grid-load-nyiso-replication/results/stronger-comparison.json) | `cpu_saving_pct` |
| `multi.cost` | 0.87 | [grid-load-nyiso-replication/stronger-comparison.json](../../benchmarks/add-on/grid-load-nyiso-replication/results/stronger-comparison.json) | `main.excess_mae_pct` |
| `ei.sign_p` | 1.00 | [eight-series/results.json](../../benchmarks/add-on/eight-series/results/results.json) | `overall.sign_p` |
| `tr.cook.vs_bare` | −1.06 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `cooking-time.compact.contrasts.static_full_vs_bare.gain_pct` |
| `tr.cook.vs_bare.ci` | −2.96 to 0.57 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `cooking-time.compact.contrasts.static_full_vs_bare.ci95_pct` |
| `tr.eta.vs_bare` | −1.13 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `delivery-eta.compact.contrasts.static_full_vs_bare.gain_pct` |
| `tr.eta.vs_bare.ci` | −1.41 to −0.75 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `delivery-eta.compact.contrasts.static_full_vs_bare.ci95_pct` |
| `ol.addon` | −2.11 | [delivery-olist/olist-results.json](../../benchmarks/add-on/delivery-olist/results/olist-results.json) | `contrasts.receipt_refit_full_vs_monthly.gain_pct` |
| `ol.addon.ci` | −4.85 to 0.79 | [delivery-olist/olist-results.json](../../benchmarks/add-on/delivery-olist/results/olist-results.json) | `contrasts.receipt_refit_full_vs_monthly.ci95_pct` |
| `ny25.vs_frozen` | −0.11 | [grid-load-nyiso/nyiso-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-results.json) | `full_vs.frozen.gain_pct` |
| `ny25.vs_frozen.ci` | −2.88 to 2.43 | [grid-load-nyiso/nyiso-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-results.json) | `full_vs.frozen.ci95_pct` |
| `ch1.own` | −0.08 | [grid-load-chronos/chronos-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-results.json) | `scores.chronos.vs.base.median_gain_pct` |
| `ch1.own.ci` | −0.29 to 0.04 | [grid-load-chronos/chronos-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-results.json) | `scores.chronos.vs.base.ci95_pct` |
| `re.ecom.vs_refit` | −0.0134 | [retail-insurance/results.json](../../benchmarks/add-on/retail-insurance/results/results.json) | `ecom-offers.rma_gains.refit.auc.mean` |
| `re.ecom.vs_refit.ci` | −0.0196 to −0.0082 | [retail-insurance/results.json](../../benchmarks/add-on/retail-insurance/results/results.json) | `ecom-offers.rma_gains.refit.auc.lo`, `ecom-offers.rma_gains.refit.auc.hi` |
| `re.home.vs_refit` | −0.0020 | [retail-insurance/results.json](../../benchmarks/add-on/retail-insurance/results/results.json) | `homesite-insurance.rma_gains.refit.auc.mean` |
| `re.home.vs_refit.ci` | −0.0026 to −0.0014 | [retail-insurance/results.json](../../benchmarks/add-on/retail-insurance/results/results.json) | `homesite-insurance.rma_gains.refit.auc.lo`, `homesite-insurance.rma_gains.refit.auc.hi` |
| `ae.vs_additive` | 0.41 | [aerial-imagery/results.json](../../benchmarks/add-on/aerial-imagery/results/results.json) | `results.additive.adapter_minus_accuracy_pct.estimate` |
| `ae.vs_additive.ci` | −1.58 to 2.73 | [aerial-imagery/results.json](../../benchmarks/add-on/aerial-imagery/results/results.json) | `results.additive.adapter_minus_accuracy_pct.ci95` |
| `cb.gain.ci` | 0.12 to 8.74 | [delivery-pending-orders/catboost-results.json](../../benchmarks/add-on/delivery-pending-orders/results/catboost-results.json) | `original.contrasts.regional_vs_bare.ci95_pct` |
| `ny26.vs_monthly` | 0.91 | [grid-load-nyiso/nyiso-2026-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-2026-results.json) | `memory_vs.monthly.gain_pct` |
| `ny26.vs_monthly.ci` | −0.59 to 2.47 | [grid-load-nyiso/nyiso-2026-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-2026-results.json) | `memory_vs.monthly.ci95_pct` |
| `se.nfcorpus.rma_minus_logistic.ci` | 0.0187 to 0.0398 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `nfcorpus.rma_minus.logistic.lo`, `nfcorpus.rma_minus.logistic.hi` |
| `se.scifact.rma_minus_logistic.ci` | 0.0373 to 0.0819 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `scifact.rma_minus.logistic.lo`, `scifact.rma_minus.logistic.hi` |
| `in.qwen.rma_gain` | 0.64 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `qwen.comparisons.kernel_rma_vs_calibrated.gain_pp` |
| `in.qwen.rma_gain.ci` | 0.27 to 1.03 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `qwen.comparisons.kernel_rma_vs_calibrated.gain_pp_ci95` |
| `in.bge.rma_gain` | 0.50 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `bge.comparisons.kernel_rma_vs_calibrated.gain_pp` |
| `in.bge.rma_gain.ci` | 0.20 to 0.82 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `bge.comparisons.kernel_rma_vs_calibrated.gain_pp_ci95` |
| `in.qwen.clinc` | 0.28 | [intent-routing/transfer-results.json](../../benchmarks/add-on/intent-routing/results/transfer-results.json) | `qwen.local_vs.base.gain_pp` |
| `in.qwen.clinc.ci` | 0.08 to 0.53 | [intent-routing/transfer-results.json](../../benchmarks/add-on/intent-routing/results/transfer-results.json) | `qwen.local_vs.base.ci95_pp` |
| `in.bge.clinc` | 0.32 | [intent-routing/transfer-results.json](../../benchmarks/add-on/intent-routing/results/transfer-results.json) | `bge.local_vs.base.gain_pp` |
| `in.bge.clinc.ci` | 0.12 to 0.55 | [intent-routing/transfer-results.json](../../benchmarks/add-on/intent-routing/results/transfer-results.json) | `bge.local_vs.base.ci95_pp` |
| `ei.positive` | 2 | [eight-series/results.json](../../benchmarks/add-on/eight-series/results/results.json) | `overall.positive_intervals` |
| `ei.zurich` | 11.48 | [eight-series/results.json](../../benchmarks/add-on/eight-series/results/results.json) | `streams.zurich.gain_pct` |
| `ei.zurich.ci` | 2.67 to 20.74 | [eight-series/results.json](../../benchmarks/add-on/eight-series/results/results.json) | `streams.zurich.ci95_pct` |
| `tr.cook.gap` | 0.49 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `cooking-time.compact_screen.bare.gap_to_reference_pct` |
| `tr.eta.gap` | 0.29 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `delivery-eta.compact_screen.bare.gap_to_reference_pct` |
| `tr.cook.bare` | 0.4830 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `cooking-time.compact.rmse.bare` |
| `tr.cook.rma` | 0.4881 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `cooking-time.compact.rmse.static_full` |
| `tr.eta.bare` | 0.5477 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `delivery-eta.compact.rmse.bare` |
| `tr.eta.rma` | 0.5539 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `delivery-eta.compact.rmse.static_full` |
| `tr.cook.vs_global` | −1.09 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `cooking-time.compact.contrasts.static_full_vs_static_global.gain_pct` |
| `tr.cook.vs_global.ci` | −1.56 to −0.63 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `cooking-time.compact.contrasts.static_full_vs_static_global.ci95_pct` |
| `tr.eta.vs_global` | −0.53 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `delivery-eta.compact.contrasts.static_full_vs_static_global.gain_pct` |
| `tr.eta.vs_global.ci` | −0.69 to −0.34 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `delivery-eta.compact.contrasts.static_full_vs_static_global.ci95_pct` |
| `tr.cook.delayed` | −0.40 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `cooking-time.compact.contrasts.delayed_full_vs_bare.gain_pct` |
| `tr.cook.delayed.ci` | −1.77 to 0.79 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `cooking-time.compact.contrasts.delayed_full_vs_bare.ci95_pct` |
| `tr.eta.delayed` | 0.24 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `delivery-eta.compact.contrasts.delayed_full_vs_bare.gain_pct` |
| `tr.eta.delayed.ci` | −0.20 to 0.69 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `delivery-eta.compact.contrasts.delayed_full_vs_bare.ci95_pct` |
| `ol.frozen` | −3.61 | [delivery-olist/olist-results.json](../../benchmarks/add-on/delivery-olist/results/olist-results.json) | `contrasts.receipt_full_vs_monthly.gain_pct` |
| `ol.frozen.ci` | −5.94 to −0.87 | [delivery-olist/olist-results.json](../../benchmarks/add-on/delivery-olist/results/olist-results.json) | `contrasts.receipt_full_vs_monthly.ci95_pct` |
| `om.mae.monthly` | 5.137 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.metrics.monthly.mae` |
| `om.mae.monthly_rma` | 4.936 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.metrics.receipt_refit_full.mae` |
| `om.bias.monthly` | −0.88 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.metrics.monthly.bias` |
| `om.bias.monthly_rma` | −2.32 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.metrics.receipt_refit_full.bias` |
| `ny25.mae.operator` | 57.634 | [grid-load-nyiso/nyiso-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-results.json) | `mae_mw.operator` |
| `ny25.mae.frozen` | 48.432 | [grid-load-nyiso/nyiso-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-results.json) | `mae_mw.frozen` |
| `ny25.mae.full` | 48.487 | [grid-load-nyiso/nyiso-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-results.json) | `mae_mw.full` |
| `ny25.mae.monthly` | 47.061 | [grid-load-nyiso/nyiso-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-results.json) | `mae_mw.monthly` |
| `ny25.vs_monthly` | −3.03 | [grid-load-nyiso/nyiso-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-results.json) | `full_vs.monthly.gain_pct` |
| `ny25.vs_monthly.ci` | −5.46 to −0.85 | [grid-load-nyiso/nyiso-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-results.json) | `full_vs.monthly.ci95_pct` |
| `ch1.own.wins` | 4 | [grid-load-chronos/chronos-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-results.json) | `scores.chronos.vs.base.wins` |
| `ch2.own.wins` | 1 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.chronos.vs.base.wins` |
| `ch2.own` | −0.06 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.chronos.vs.base.median_gain_pct` |
| `ch2.own.ci` | −0.18 to 0.01 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.chronos.vs.base.ci95_pct` |
| `ch1.operator` | 43.95 | [grid-load-chronos/chronos-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-results.json) | `scores.operator.vs.base.median_gain_pct` |
| `ch2.operator` | 47.62 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.operator.vs.base.median_gain_pct` |
| `ch1.profile` | 9.90 | [grid-load-chronos/chronos-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-results.json) | `scores.operator.vs.profile.median_gain_pct` |
| `ch1.profile.ci` | 8.19 to 13.92 | [grid-load-chronos/chronos-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-results.json) | `scores.operator.vs.profile.ci95_pct` |
| `ch2.profile` | 8.30 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.operator.vs.profile.median_gain_pct` |
| `ch2.profile.ci` | 7.83 to 11.87 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.operator.vs.profile.ci95_pct` |
| `re.ecom.frozen` | 0.5681 | [retail-insurance/results.json](../../benchmarks/add-on/retail-insurance/results/results.json) | `ecom-offers.mean.base.auc` |
| `re.ecom.rma` | 0.6064 | [retail-insurance/results.json](../../benchmarks/add-on/retail-insurance/results/results.json) | `ecom-offers.mean.rma.auc` |
| `re.home.frozen` | 0.9586 | [retail-insurance/results.json](../../benchmarks/add-on/retail-insurance/results/results.json) | `homesite-insurance.mean.base.auc` |
| `re.home.rma` | 0.9594 | [retail-insurance/results.json](../../benchmarks/add-on/retail-insurance/results/results.json) | `homesite-insurance.mean.rma.auc` |
| `re.ecom.refit` | 0.6198 | [retail-insurance/results.json](../../benchmarks/add-on/retail-insurance/results/results.json) | `ecom-offers.mean.refit.auc` |
| `re.home.refit` | 0.9614 | [retail-insurance/results.json](../../benchmarks/add-on/retail-insurance/results/results.json) | `homesite-insurance.mean.refit.auc` |
| `re.ecom.trees` | 0.6266 | [retail-insurance/results.json](../../benchmarks/add-on/retail-insurance/results/results.json) | `ecom-offers.mean.correction.auc` |
| `re.home.trees` | 0.9606 | [retail-insurance/results.json](../../benchmarks/add-on/retail-insurance/results/results.json) | `homesite-insurance.mean.correction.auc` |
| `ae.acc.bare` | 79.58 | [aerial-imagery/results.json](../../benchmarks/add-on/aerial-imagery/results/results.json) | `results.bare.accuracy_pct` |
| `ae.acc.adapter` | 86.69 | [aerial-imagery/results.json](../../benchmarks/add-on/aerial-imagery/results/results.json) | `results.adapter.accuracy_pct` |
| `ae.acc.logistic` | 87.29 | [aerial-imagery/results.json](../../benchmarks/add-on/aerial-imagery/results/results.json) | `results.logistic.accuracy_pct` |
| `ae.nll.adapter` | 0.386 | [aerial-imagery/results.json](../../benchmarks/add-on/aerial-imagery/results/results.json) | `results.adapter.nll` |
| `ae.nll.additive` | 0.440 | [aerial-imagery/results.json](../../benchmarks/add-on/aerial-imagery/results/results.json) | `results.additive.nll` |
| `ae.nll.logistic` | 1.021 | [aerial-imagery/results.json](../../benchmarks/add-on/aerial-imagery/results/results.json) | `results.logistic.nll` |
| `om.rmse.monthly` | 6.831 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.metrics.monthly.rmse` |
| `om.rmse.monthly_plus` | 6.496 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.metrics.omhc_monthly.rmse` |
| `om.months` | 8 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.contrasts.omhc_monthly_vs_monthly.months_lower_rmse` |
| `om.bias.monthly_plus` | −0.03 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.metrics.omhc_monthly.bias` |
| `om.mae_gain` | 3.08 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.contrasts.omhc_monthly_vs_monthly.mae_gain_pct` |
| `om.mae_gain.ci` | −1.28 to 7.63 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.contrasts.omhc_monthly_vs_monthly.mae_ci95_pct` |
| `om.vs_global` | 1.26 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.contrasts.omhc_monthly_vs_omhc_monthly_global.rmse_gain_pct` |
| `om.vs_global.ci` | 0.60 to 1.89 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.contrasts.omhc_monthly_vs_omhc_monthly_global.rmse_ci95_pct` |
| `om.aug.orders` | 6,512 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `august.orders` |
| `om.aug.gain` | 5.00 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `august.contrasts.omhc_monthly_vs_monthly.rmse_gain_pct` |
| `cb.months` | 7 | [delivery-pending-orders/catboost-results.json](../../benchmarks/add-on/delivery-pending-orders/results/catboost-results.json) | `original.contrasts.regional_vs_bare.months_won` |
| `cb.rmse.bare` | 6.800 | [delivery-pending-orders/catboost-results.json](../../benchmarks/add-on/delivery-pending-orders/results/catboost-results.json) | `original.metrics.bare.rmse` |
| `cb.rmse.bias` | 6.843 | [delivery-pending-orders/catboost-results.json](../../benchmarks/add-on/delivery-pending-orders/results/catboost-results.json) | `original.metrics.bias.rmse` |
| `cb.vs_bias` | 5.43 | [delivery-pending-orders/catboost-results.json](../../benchmarks/add-on/delivery-pending-orders/results/catboost-results.json) | `original.contrasts.regional_vs_bias.gain_pct` |
| `cb.vs_bias.ci` | 1.29 to 10.04 | [delivery-pending-orders/catboost-results.json](../../benchmarks/add-on/delivery-pending-orders/results/catboost-results.json) | `original.contrasts.regional_vs_bias.ci95_pct` |
| `ch2.covariate.wins` | 6 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.covariate.vs.base.wins` |
| `ch2.covariate` | 0.07 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.covariate.vs.base.median_gain_pct` |
| `ch2.covariate.ci` | −0.04 to 0.20 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.covariate.vs.base.ci95_pct` |
| `ch2.paired.wins` | 10 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.paired.vs.base.wins` |
| `ch2.paired` | 1.24 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.paired.vs.base.median_gain_pct` |
| `ch2.paired.ci` | 0.53 to 2.52 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.paired.vs.base.ci95_pct` |
| `ch2.blend.wins` | 12 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.blend_analysis.vs.base.wins` |
| `ch2.blend.hours` | 43,504 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.blend_analysis.hours` |
| `ch2.blend_vs_operator` | 8.32 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.blend_analysis.vs.operator_corrected.median_gain_pct` |
| `ch2.blend_vs_operator.ci` | 5.46 to 10.96 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.blend_analysis.vs.operator_corrected.ci95_pct` |
| `ch2.paired_vs_blend` | −0.23 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.paired.vs.blend.median_gain_pct` |
| `ch2.paired_vs_blend.ci` | −1.06 to −0.05 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.paired.vs.blend.ci95_pct` |
| `ny26.mae.operator` | 60.241 | [grid-load-nyiso/nyiso-2026-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-2026-results.json) | `mae_mw.operator` |
| `ny26.mae.memory` | 49.561 | [grid-load-nyiso/nyiso-2026-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-2026-results.json) | `mae_mw.memory` |
| `ny26.zone_hours` | 88,176 | [grid-load-nyiso/nyiso-2026-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-2026-results.json) | `zone_hours` |
| `ny26.vs_operator` | 17.73 | [grid-load-nyiso/nyiso-2026-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-2026-results.json) | `memory_vs.operator.gain_pct` |
| `ny26.vs_operator.ci` | 14.61 to 21.08 | [grid-load-nyiso/nyiso-2026-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-2026-results.json) | `memory_vs.operator.ci95_pct` |
| `ny26.vs_bias` | 6.40 | [grid-load-nyiso/nyiso-2026-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-2026-results.json) | `memory_vs.bias.gain_pct` |
| `ny26.vs_bias.ci` | 5.05 to 7.79 | [grid-load-nyiso/nyiso-2026-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-2026-results.json) | `memory_vs.bias.ci95_pct` |
| `ny26.vs_frozen` | 1.30 | [grid-load-nyiso/nyiso-2026-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-2026-results.json) | `memory_vs.frozen.gain_pct` |
| `ny26.vs_frozen.ci` | −0.28 to 2.93 | [grid-load-nyiso/nyiso-2026-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-2026-results.json) | `memory_vs.frozen.ci95_pct` |
| `se.nfcorpus.logistic` | 0.3795 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `nfcorpus.ndcg10.logistic` |
| `se.nfcorpus.rma` | 0.4086 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `nfcorpus.ndcg10.rma` |
| `se.scifact.logistic` | 0.7608 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `scifact.ndcg10.logistic` |
| `se.scifact.rma` | 0.8197 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `scifact.ndcg10.rma` |
| `se.scifact.any.queries` | 165 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `scifact.posthoc_relevant_doc_overlap.any.queries` |
| `se.scifact.any.logistic` | 0.7443 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `scifact.posthoc_relevant_doc_overlap.any.ndcg10.logistic` |
| `se.scifact.any.knn` | 0.8290 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `scifact.posthoc_relevant_doc_overlap.any.ndcg10.knn` |
| `se.scifact.any.rma` | 0.8684 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `scifact.posthoc_relevant_doc_overlap.any.ndcg10.rma` |
| `se.scifact.none.queries` | 135 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `scifact.posthoc_relevant_doc_overlap.none.queries` |
| `se.scifact.none.logistic` | 0.7810 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `scifact.posthoc_relevant_doc_overlap.none.ndcg10.logistic` |
| `se.scifact.none.knn` | 0.7505 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `scifact.posthoc_relevant_doc_overlap.none.ndcg10.knn` |
| `se.scifact.none.rma` | 0.7601 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `scifact.posthoc_relevant_doc_overlap.none.ndcg10.rma` |
| `se.nfcorpus.queries` | 323 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `nfcorpus.queries.test` |
| `se.nfcorpus.rma_minus_knn` | −0.0013 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `nfcorpus.rma_minus.knn.mean` |
| `se.nfcorpus.rma_minus_knn.ci` | −0.0063 to 0.0034 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `nfcorpus.rma_minus.knn.lo`, `nfcorpus.rma_minus.knn.hi` |
| `se.scifact.rma_minus_knn` | 0.0260 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `scifact.rma_minus.knn.mean` |
| `se.scifact.rma_minus_knn.ci` | 0.0124 to 0.0403 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `scifact.rma_minus.knn.lo`, `scifact.rma_minus.knn.hi` |
| `se.nfcorpus.cross_encoder` | 0.3616 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `nfcorpus.ndcg10.cross_encoder` |
| `se.scifact.cross_encoder` | 0.7040 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `scifact.ndcg10.cross_encoder` |
| `in.qwen.mean_gain` | 1.45 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `qwen.comparisons.base_rma_vs_base.gain_pp` |
| `in.bge.mean_gain` | 1.06 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `bge.comparisons.base_rma_vs_base.gain_pp` |
| `in.bge.logistic` | 87.01 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `bge.metrics.logistic.accuracy_pct` |
| `in.bge.kernel_rma` | 86.58 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `bge.metrics.kernel_rma.accuracy_pct` |
| `in.qwen.head` | 0.79 | [intent-routing/logistic-results.json](../../benchmarks/add-on/intent-routing/results/logistic-results.json) | `qwen.gain_pp` |
| `in.qwen.head.ci` | 0.34 to 1.30 | [intent-routing/logistic-results.json](../../benchmarks/add-on/intent-routing/results/logistic-results.json) | `qwen.ci95_pp` |
| `in.bge.head` | 0.38 | [intent-routing/logistic-results.json](../../benchmarks/add-on/intent-routing/results/logistic-results.json) | `bge.gain_pp` |
| `in.bge.head.ci` | −0.01 to 0.78 | [intent-routing/logistic-results.json](../../benchmarks/add-on/intent-routing/results/logistic-results.json) | `bge.ci95_pp` |
| `in.siglip.head` | 0.49 | [intent-routing/logistic-results.json](../../benchmarks/add-on/intent-routing/results/logistic-results.json) | `siglip.gain_pp` |
| `in.siglip.head.ci` | −0.04 to 1.39 | [intent-routing/logistic-results.json](../../benchmarks/add-on/intent-routing/results/logistic-results.json) | `siglip.ci95_pp` |
| `in.qwen.seconds.rma` | 11.19 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `qwen.metrics.kernel_rma.inference_seconds` |
| `in.qwen.seconds.local` | 0.167 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `qwen.metrics.local.inference_seconds` |
| `in.qwen.local_vs_rma` | 0.17 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `qwen.comparisons.local_vs_kernel_rma.gain_pp` |
| `in.qwen.local_vs_rma.ci` | 0.02 to 0.34 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `qwen.comparisons.local_vs_kernel_rma.gain_pp_ci95` |
| `in.bge.seconds.rma` | 10.28 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `bge.metrics.kernel_rma.inference_seconds` |
| `in.bge.seconds.local` | 0.084 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `bge.metrics.local.inference_seconds` |
| `in.bge.local_vs_rma` | −0.01 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `bge.comparisons.local_vs_kernel_rma.gain_pp` |
| `in.bge.local_vs_rma.ci` | −0.16 to 0.12 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `bge.comparisons.local_vs_kernel_rma.gain_pp_ci95` |
| `se.nfcorpus.seconds.rma_again` | 8.63 | [search-reranking/history.json](../../benchmarks/add-on/search-reranking/results/history.json) | `nfcorpus.seconds.test_rma` |
| `se.nfcorpus.seconds.lookup` | 0.019 | [search-reranking/history.json](../../benchmarks/add-on/search-reranking/results/history.json) | `nfcorpus.seconds.test_history` |
| `se.nfcorpus.similar` | 0.4061 | [search-reranking/history.json](../../benchmarks/add-on/search-reranking/results/history.json) | `nfcorpus.ndcg10.similar` |
| `se.scifact.seconds.rma_again` | 2.10 | [search-reranking/history.json](../../benchmarks/add-on/search-reranking/results/history.json) | `scifact.seconds.test_rma` |
| `se.scifact.seconds.lookup` | 0.003 | [search-reranking/history.json](../../benchmarks/add-on/search-reranking/results/history.json) | `scifact.seconds.test_history` |
| `se.scifact.document` | 0.8019 | [search-reranking/history.json](../../benchmarks/add-on/search-reranking/results/history.json) | `scifact.ndcg10.document` |
| `in.qwen.seconds.ratio` | 67 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `qwen.metrics.kernel_rma.inference_seconds` divided by `qwen.metrics.local.inference_seconds` |
| `in.bge.seconds.ratio` | 122 | [intent-routing/results.json](../../benchmarks/add-on/intent-routing/results/results.json) | `bge.metrics.kernel_rma.inference_seconds` divided by `bge.metrics.local.inference_seconds` |
| `se.nfcorpus.rma_minus_similar` | 0.0026 | [search-reranking/history.json](../../benchmarks/add-on/search-reranking/results/history.json) | `nfcorpus.rma_minus.similar.mean` |
| `se.nfcorpus.rma_minus_similar.ci` | −0.0051 to 0.0102 | [search-reranking/history.json](../../benchmarks/add-on/search-reranking/results/history.json) | `nfcorpus.rma_minus.similar.lo`, `nfcorpus.rma_minus.similar.hi` |
| `se.scifact.rma_minus_document` | 0.0178 | [search-reranking/history.json](../../benchmarks/add-on/search-reranking/results/history.json) | `scifact.rma_minus.document.mean` |
| `se.scifact.rma_minus_document.ci` | 0.0065 to 0.0295 | [search-reranking/history.json](../../benchmarks/add-on/search-reranking/results/history.json) | `scifact.rma_minus.document.lo`, `scifact.rma_minus.document.hi` |
| `om.cpu.frozen` | 0.52 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | mean of `timings[].cpu_seconds` where `arm` is `frozen` |
| `om.rmse.frozen` | 6.941 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.metrics.frozen.rmse` |
| `om.cpu.frozen_plus` | 1.14 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | mean of `timings[].cpu_seconds` where `arm` is `omhc_frozen` |
| `om.rmse.frozen_plus` | 6.560 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.metrics.omhc_frozen.rmse` |
| `om.cpu.monthly` | 4.20 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | mean of `timings[].cpu_seconds` where `arm` is `monthly` |
| `om.cpu.monthly_plus` | 7.83 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | mean of `timings[].cpu_seconds` where `arm` is `omhc_monthly` |
| `ny26.cpu.frozen` | 1.50 | [grid-load-nyiso/nyiso-2026-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-2026-results.json) | `cpu_seconds.frozen` |
| `ny26.mae.frozen` | 50.212 | [grid-load-nyiso/nyiso-2026-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-2026-results.json) | `mae_mw.frozen` |
| `ny26.cpu.memory` | 3.27 | [grid-load-nyiso/nyiso-2026-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-2026-results.json) | `cpu_seconds.memory` |
| `ny26.cpu.monthly` | 15.91 | [grid-load-nyiso/nyiso-2026-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-2026-results.json) | `cpu_seconds.monthly` |
| `ny26.mae.monthly` | 50.015 | [grid-load-nyiso/nyiso-2026-results.json](../../benchmarks/add-on/grid-load-nyiso/results/nyiso-2026-results.json) | `mae_mw.monthly` |
| `om.cpu.frozen_share` | 27 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | mean CPU seconds of `omhc_frozen` as a percentage of `monthly` |
| `om.frozen_gain` | 3.96 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.contrasts.omhc_frozen_vs_monthly.rmse_gain_pct` |
| `om.frozen_gain.ci` | −1.34 to 8.15 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `original.contrasts.omhc_frozen_vs_monthly.rmse_ci95_pct` |
| `om.aug.frozen` | 4.945 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `august.metrics.frozen.rmse` |
| `om.aug.frozen_plus` | 4.948 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | `august.metrics.omhc_frozen.rmse` |
| `om.cpu.monthly_ratio` | 1.87 | [delivery-pending-orders/omhc-results.json](../../benchmarks/add-on/delivery-pending-orders/results/omhc-results.json) | mean CPU seconds of `omhc_monthly` divided by `monthly` |
| `re.ecom.cpu.rma` | 210.1 | [retail-insurance/results.json](../../benchmarks/add-on/retail-insurance/results/results.json) | `ecom-offers.costs.cpu_s.rma.all_seeds_with_search` |
| `re.ecom.cpu.refit` | 49.3 | [retail-insurance/results.json](../../benchmarks/add-on/retail-insurance/results/results.json) | `ecom-offers.costs.cpu_s.refit.all_seeds_with_search` |
| `re.home.cpu.rma` | 676.1 | [retail-insurance/results.json](../../benchmarks/add-on/retail-insurance/results/results.json) | `homesite-insurance.costs.cpu_s.rma.all_seeds_with_search` |
| `re.home.cpu.refit` | 648.1 | [retail-insurance/results.json](../../benchmarks/add-on/retail-insurance/results/results.json) | `homesite-insurance.costs.cpu_s.refit.all_seeds_with_search` |
| `ae.ms.adapter` | 1,409 | [aerial-imagery/results.json](../../benchmarks/add-on/aerial-imagery/results/results.json) | `results.adapter.predict_ms` |
| `ae.ms.logistic` | 6.2 | [aerial-imagery/results.json](../../benchmarks/add-on/aerial-imagery/results/results.json) | `results.logistic.predict_ms` |
| `se.scifact.seconds.rma` | 3.61 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `scifact.seconds.test_rma` |
| `se.nfcorpus.seconds.rma` | 13.45 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `nfcorpus.seconds.test_rma` |
| `se.scifact.seconds.minilm` | 8.62 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `scifact.seconds.test_cross_encoder` |
| `se.nfcorpus.seconds.minilm` | 12.38 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `nfcorpus.seconds.test_cross_encoder` |
| `se.nfcorpus.seconds.logistic` | 0.0019 | [search-reranking/results.json](../../benchmarks/add-on/search-reranking/results/results.json) | `nfcorpus.seconds.test_logistic` |
| `tr.cook.speedup` | 3.6 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `cooking-time.compact_screen.bare.total_speedup` |
| `tr.eta.speedup` | 3.8 | [order-duration-tabred/tabred-results.json](../../benchmarks/add-on/order-duration-tabred/results/tabred-results.json) | `delivery-eta.compact_screen.bare.total_speedup` |
| `ch1.seconds.model` | 42.47 | [grid-load-chronos/chronos-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-results.json) | `seconds.inference` |
| `ch2.seconds.model` | 71.80 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `seconds.covariate_inference` |
| `ch1.seconds.adapter` | 0.48 | [grid-load-chronos/chronos-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-results.json) | `seconds.chronos` |
| `ch2.seconds.operator` | 1.04 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `seconds.operator` |
| `rep.early.wins` | 6 | [grid-load-chronos/chronos-replication-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-replication-results.json) | `scores.windows.jan_jun_2026.vs_chronos_cov.blend_with_adapted_operator.wins` |
| `rep.early` | 0.040 | [grid-load-chronos/chronos-replication-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-replication-results.json) | `scores.windows.jan_jun_2026.vs_chronos_cov.blend_with_adapted_operator.median_gain_pct` |
| `rep.early.ci` | −0.108 to 0.617 | [grid-load-chronos/chronos-replication-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-replication-results.json) | `scores.windows.jan_jun_2026.vs_chronos_cov.blend_with_adapted_operator.ci95_pct` |
| `rep.self.wins` | 2 | [grid-load-chronos/chronos-replication-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-replication-results.json) | `scores.vs_chronos_cov.chronos_cov_plus_self_adapter.wins` |
| `rep.self` | −0.069 | [grid-load-chronos/chronos-replication-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-replication-results.json) | `scores.vs_chronos_cov.chronos_cov_plus_self_adapter.median_gain_pct` |
| `rep.self.ci` | −0.147 to −0.007 | [grid-load-chronos/chronos-replication-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-replication-results.json) | `scores.vs_chronos_cov.chronos_cov_plus_self_adapter.ci95_pct` |
| `rep.operator.wins` | 1 | [grid-load-chronos/chronos-replication-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-replication-results.json) | `scores.vs_chronos_cov.operator_adapted.wins` |
| `rep.operator` | −12.077 | [grid-load-chronos/chronos-replication-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-replication-results.json) | `scores.vs_chronos_cov.operator_adapted.median_gain_pct` |
| `rep.operator.ci` | −38.014 to −9.695 | [grid-load-chronos/chronos-replication-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-replication-results.json) | `scores.vs_chronos_cov.operator_adapted.ci95_pct` |
| `gate.qwen` | 0.00 | [intent-routing/packaged-results.json](../../benchmarks/add-on/intent-routing/results/packaged-results.json) | `qwen.gated_vs.base.gain_pp` |
| `gate.bge` | 0.00 | [intent-routing/packaged-results.json](../../benchmarks/add-on/intent-routing/results/packaged-results.json) | `bge.gated_vs.base.gain_pp` |
| `multi.mae.monthly_tree` | 42.072 | [grid-load-nyiso-replication/nyiso-multiyear-results.json](../../benchmarks/add-on/grid-load-nyiso-replication/results/nyiso-multiyear-results.json) | `delay_0.pooled_2022_2024.mae_mw.monthly_tree` |
| `multi.cpu.monthly_tree` | 42.48 | [grid-load-nyiso-replication/nyiso-multiyear-results.json](../../benchmarks/add-on/grid-load-nyiso-replication/results/nyiso-multiyear-results.json) | `delay_0.pooled_2022_2024.cpu_seconds.monthly_tree` |
| `multi.mae.frozen_tree_plus_13` | 41.973 | [grid-load-nyiso-replication/nyiso-multiyear-results.json](../../benchmarks/add-on/grid-load-nyiso-replication/results/nyiso-multiyear-results.json) | `delay_0.pooled_2022_2024.mae_mw.frozen_tree_plus_13` |
| `multi.cpu.frozen_tree_plus_13` | 12.33 | [grid-load-nyiso-replication/nyiso-multiyear-results.json](../../benchmarks/add-on/grid-load-nyiso-replication/results/nyiso-multiyear-results.json) | `delay_0.pooled_2022_2024.cpu_seconds.frozen_tree_plus_13` |
| `multi.mae.monthly_tree_with_13_features` | 41.610 | [grid-load-nyiso-replication/nyiso-multiyear-results.json](../../benchmarks/add-on/grid-load-nyiso-replication/results/nyiso-multiyear-results.json) | `delay_0.pooled_2022_2024.mae_mw.monthly_tree_with_13_features` |
| `multi.cpu.monthly_tree_with_13_features` | 97.88 | [grid-load-nyiso-replication/nyiso-multiyear-results.json](../../benchmarks/add-on/grid-load-nyiso-replication/results/nyiso-multiyear-results.json) | `delay_0.pooled_2022_2024.cpu_seconds.monthly_tree_with_13_features` |
| `multi.linear_13` | 0.10 | [grid-load-nyiso-replication/nyiso-multiyear-results.json](../../benchmarks/add-on/grid-load-nyiso-replication/results/nyiso-multiyear-results.json) | `delay_0.pooled_2022_2024.contrasts.linear_13.monthly_tree.gain_pct` |
| `multi.linear_13.ci` | −0.67 to 0.87 | [grid-load-nyiso-replication/nyiso-multiyear-results.json](../../benchmarks/add-on/grid-load-nyiso-replication/results/nyiso-multiyear-results.json) | `delay_0.pooled_2022_2024.contrasts.linear_13.monthly_tree.ci95_pct` |
| `multi.frozen_tree_plus_13` | 0.24 | [grid-load-nyiso-replication/nyiso-multiyear-results.json](../../benchmarks/add-on/grid-load-nyiso-replication/results/nyiso-multiyear-results.json) | `delay_0.pooled_2022_2024.contrasts.frozen_tree_plus_13.monthly_tree.gain_pct` |
| `multi.frozen_tree_plus_13.ci` | −0.27 to 0.74 | [grid-load-nyiso-replication/nyiso-multiyear-results.json](../../benchmarks/add-on/grid-load-nyiso-replication/results/nyiso-multiyear-results.json) | `delay_0.pooled_2022_2024.contrasts.frozen_tree_plus_13.monthly_tree.ci95_pct` |
| `multi.cost.ci` | 0.28 to 1.49 | [grid-load-nyiso-replication/stronger-comparison.json](../../benchmarks/add-on/grid-load-nyiso-replication/results/stronger-comparison.json) | `main.ci95_pct` |
| `multi.monthly_tree_plus_13` | 0.85 | [grid-load-nyiso-replication/nyiso-multiyear-results.json](../../benchmarks/add-on/grid-load-nyiso-replication/results/nyiso-multiyear-results.json) | `delay_0.pooled_2022_2024.contrasts.monthly_tree_plus_13.monthly_tree.gain_pct` |
| `multi.monthly_tree_plus_13.ci` | 0.42 to 1.29 | [grid-load-nyiso-replication/nyiso-multiyear-results.json](../../benchmarks/add-on/grid-load-nyiso-replication/results/nyiso-multiyear-results.json) | `delay_0.pooled_2022_2024.contrasts.monthly_tree_plus_13.monthly_tree.ci95_pct` |
| `pending.olist` | 3.24 | [delivery-pending-orders/olist-strong-base-results.json](../../benchmarks/add-on/delivery-pending-orders/results/olist-strong-base-results.json) | `original.contrasts.arm6_strong_regional_vs_arm5_strong.rmse_gain_pct` |
| `pending.olist.ci` | 0.53 to 5.48 | [delivery-pending-orders/olist-strong-base-results.json](../../benchmarks/add-on/delivery-pending-orders/results/olist-strong-base-results.json) | `original.contrasts.arm6_strong_regional_vs_arm5_strong.rmse_ci95_pct` |
| `pending.chicago_sanitation` | 0.89 | [service-requests-311/civic-results.json](../../benchmarks/add-on/service-requests-311/results/civic-results.json) | `streams.chicago_sanitation.contrasts.arm6_strong_regional_vs_arm5_strong.rmse_gain_pct` |
| `pending.chicago_sanitation.ci` | 0.27 to 1.56 | [service-requests-311/civic-results.json](../../benchmarks/add-on/service-requests-311/results/civic-results.json) | `streams.chicago_sanitation.contrasts.arm6_strong_regional_vs_arm5_strong.rmse_ci95_pct` |
| `pending.nyc_dep` | 0.53 | [service-requests-311/civic-results.json](../../benchmarks/add-on/service-requests-311/results/civic-results.json) | `streams.nyc_dep.contrasts.arm6_strong_regional_vs_arm5_strong.rmse_gain_pct` |
| `pending.nyc_dep.ci` | −0.74 to 2.15 | [service-requests-311/civic-results.json](../../benchmarks/add-on/service-requests-311/results/civic-results.json) | `streams.nyc_dep.contrasts.arm6_strong_regional_vs_arm5_strong.rmse_ci95_pct` |
| `pending.nyc_hpd` | −0.70 | [service-requests-311/civic-results.json](../../benchmarks/add-on/service-requests-311/results/civic-results.json) | `streams.nyc_hpd.contrasts.arm6_strong_regional_vs_arm5_strong.rmse_gain_pct` |
| `pending.nyc_hpd.ci` | −1.32 to −0.10 | [service-requests-311/civic-results.json](../../benchmarks/add-on/service-requests-311/results/civic-results.json) | `streams.nyc_hpd.contrasts.arm6_strong_regional_vs_arm5_strong.rmse_ci95_pct` |
| `pending.mean` | 1.00 | [service-requests-311/civic-results.json](../../benchmarks/add-on/service-requests-311/results/civic-results.json) | `verdict.mean_gain_pct` |
| `rerank.nfcorpus` | 0.0321 | [search-reranking-sota/results.json](../../benchmarks/add-on/search-reranking-sota/results/results.json) | `datasets.nfcorpus.paired.sota_cal_fast__minus__sota_cal.all.mean` |
| `rerank.nfcorpus.ci` | 0.0200 to 0.0442 | [search-reranking-sota/results.json](../../benchmarks/add-on/search-reranking-sota/results/results.json) | `datasets.nfcorpus.paired.sota_cal_fast__minus__sota_cal.all.lo`, `datasets.nfcorpus.paired.sota_cal_fast__minus__sota_cal.all.hi` |
| `rerank.scifact` | 0.0475 | [search-reranking-sota/results.json](../../benchmarks/add-on/search-reranking-sota/results/results.json) | `datasets.scifact.paired.sota_cal_fast__minus__sota_cal.all.mean` |
| `rerank.scifact.ci` | 0.0305 to 0.0666 | [search-reranking-sota/results.json](../../benchmarks/add-on/search-reranking-sota/results/results.json) | `datasets.scifact.paired.sota_cal_fast__minus__sota_cal.all.lo`, `datasets.scifact.paired.sota_cal_fast__minus__sota_cal.all.hi` |
| `rerank.seen` | 0.0863 | [search-reranking-sota/results.json](../../benchmarks/add-on/search-reranking-sota/results/results.json) | `datasets.scifact.paired.sota_cal_fast__minus__sota_cal.seen.mean` |
| `rerank.hybrid` | −0.0092 | [search-reranking-sota/results.json](../../benchmarks/add-on/search-reranking-sota/results/results.json) | `datasets.scifact.paired.sota_cal_hybrid__minus__sota_cal.unseen.mean` |
| `rerank.hybrid.ci` | −0.0203 to −0.0005 | [search-reranking-sota/results.json](../../benchmarks/add-on/search-reranking-sota/results/results.json) | `datasets.scifact.paired.sota_cal_hybrid__minus__sota_cal.unseen.lo`, `datasets.scifact.paired.sota_cal_hybrid__minus__sota_cal.unseen.hi` |
| `ch1.tva` | 1,101 | [grid-load-chronos/chronos-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-results.json) | `scores.chronos.regions.TVA.rmse.base` |
| `ch2.tva` | 42,930 | [grid-load-chronos/chronos-transfer-results.json](../../benchmarks/add-on/grid-load-chronos/results/chronos-transfer-results.json) | `scores.chronos.regions.TVA.rmse.base` |
