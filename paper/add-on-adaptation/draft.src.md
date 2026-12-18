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
{{ei.wins}} of 8 forecasting series, with a median RMSE change of {{ei.median}}%. It
had higher RMSE than the bare tree on both TabReD tasks, made no measurable difference
to a tree correction of NYISO load forecasts, and lost to refitting on two
classification tasks. Fresh labels of the kind the base model was trained on were
better spent refitting it.

Corrections helped where the feedback held something the base model had not been
given or could not use. On {{om.orders}} Olist orders, counting the orders still in transit lowered the
RMSE of monthly refitted LightGBM by {{om.gain}}% (95% interval {{om.gain.ci}}). The
same orders with CatBoost gave {{cb.gain}}%, which checks the base model and is not a
second dataset. On 12 US grid regions, a one-weight blend of Chronos-3 with a separately
corrected operator forecast lowered median RMSE by {{ch2.blend}}% ({{ch2.blend.ci}})
against Chronos-3 given the same operator forecast as input. We chose that comparison
after seeing the scores. On a second panel the blend missed its replication target
({{rep.blend}}%, {{rep.blend.ci}}, {{rep.blend.wins}} wins in 12 regions).
In scientific search, a local memory
of judged query and document pairs raised nDCG@10 over a trained logistic head by
{{se.nfcorpus.rma_minus_logistic}} on NFCorpus and {{se.scifact.rma_minus_logistic}}
on SciFact. A split made after scoring showed that the SciFact gain came only from
queries whose relevant documents had been judged before, and that the correction
lowered the score on the rest.

Where a gain appeared, a much smaller correction usually recovered most of it at a
fraction of the default adapter's cost. SciFact is the exception: the full pair memory
beat every cheaper lookup we tried. Measured against the strong base itself, the cost
evidence is weaker. A 13-weight correction of NYISO's forecast used {{ny26.cpu.share}}%
of the CPU time of monthly tree refits, the interval on the accuracy difference
includes zero, and a frozen tree was cheaper still.

A separate test on three previously unscored NYISO years identified a useful
cost tradeoff. A yearly tree with thirteen residual weights used {{multi.saving}}%
less model CPU time than monthly refits and met a half-percent accuracy margin.
This was a prespecified secondary candidate on one grid. Against the most
accurate monthly model it used {{multi.best_saving}}% less CPU and had
{{multi.cost}}% higher error. We chose that comparison after scoring.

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
| Eight series | Refit trees with global mixer | Default local experts | median {{ei.median}}%, {{ei.wins}} of 8 lower | sign test p = {{ei.sign_p}} | Local protocol |
| TabReD, cooking time | Compact CatBoost | Default RMA | {{tr.cook.vs_bare}}% | {{tr.cook.vs_bare.ci}} | Local protocol |
| TabReD, delivery time | Compact CatBoost | Default RMA | {{tr.eta.vs_bare}}% | {{tr.eta.vs_bare.ci}} | Local protocol |
| Olist | Monthly LightGBM | Default RMA between refits | {{ol.addon}}% | {{ol.addon.ci}} | Local protocol |
| NYISO, 2025 | Frozen tree correction | Default RMA | {{ny25.vs_frozen}}% | {{ny25.vs_frozen.ci}} | Local protocol |
| Chronos-3, January to June | Chronos-3 | `ForecastAdapter` on its own errors | median {{ch1.own}}% | {{ch1.own.ci}} | Local protocol |
| Retail offers | Refitted LightGBM | Default RMA instead of refitting | {{re.ecom.vs_refit}} | {{re.ecom.vs_refit.ci}} | Local protocol |
| Insurance quotes | Refitted LightGBM | Default RMA instead of refitting | {{re.home.vs_refit}} | {{re.home.vs_refit.ci}} | Local protocol |
| Aerial imagery | Additive logistic head | Default adapter | {{ae.vs_additive}} | {{ae.vs_additive.ci}} | Local protocol |
| Olist | Monthly LightGBM | Pending orders by region | {{om.gain}}% | {{om.gain.ci}} | Exploratory |
| Olist, same orders | Monthly CatBoost | Pending orders by region | {{cb.gain}}% | {{cb.gain.ci}} | Exploratory, protocol written before this run |
| Chronos-3, July to November | Chronos-3 with operator input | One blend weight with corrected operator | median {{ch2.blend}}% | {{ch2.blend.ci}} | Post-hoc |
| NYISO, 2026 | Monthly refitted tree correction | Thirteen weights instead of the tree | {{ny26.vs_monthly}}% | {{ny26.vs_monthly.ci}} | Second protocol, written after the 2025 scores |
| NFCorpus | Logistic head | Pair memory (RMA) | {{se.nfcorpus.rma_minus_logistic}} | {{se.nfcorpus.rma_minus_logistic.ci}} | Local protocol |
| SciFact | Logistic head | Pair memory (RMA) | {{se.scifact.rma_minus_logistic}} | {{se.scifact.rma_minus_logistic.ci}} | Local protocol |
| BANKING77, Qwen3 | Calibrated kernel ridge | Default RMA | {{in.qwen.rma_gain}} | {{in.qwen.rma_gain.ci}} | Exploratory |
| BANKING77, BGE | Calibrated kernel ridge | Default RMA | {{in.bge.rma_gain}} | {{in.bge.rma_gain.ci}} | Exploratory |
| CLINC150, Qwen3 | Calibrated kernel ridge | Local residual | {{in.qwen.clinc}} | {{in.qwen.clinc.ci}} | Protocol written before this dataset was scored |
| CLINC150, BGE | Calibrated kernel ridge | Local residual | {{in.bge.clinc}} | {{in.bge.clinc.ci}} | Protocol written before this dataset was scored |

The two Olist rows with pending orders share every order, so they are one result with
a check on the base model. The rows are not independent trials, and we do not count
wins across them.

### Corrections from the base model's own errors

**Eight series.** The protocol asked for a median RMSE reduction of at least 3%, five
series with a positive interval and a sign test significant at the 5% level. The result
was {{ei.wins}} of 8, a median of {{ei.median}}%, {{ei.positive}} positive intervals
and p = {{ei.sign_p}}. One series, Zurich, improved by {{ei.zurich}}%
({{ei.zurich.ci}}) and carries most of the mean. The test missed all three targets.
Against the best control without local experts, chosen in hindsight for each series,
the adapter won on Zurich alone.

**TabReD.** A single 400-tree CatBoost came within {{tr.cook.gap}}% and
{{tr.eta.gap}}% of the published ensemble scores on the two tasks. Adding the default
adapter raised RMSE from {{tr.cook.bare}} to {{tr.cook.rma}} and from {{tr.eta.bare}}
to {{tr.eta.rma}}. The trees saw only training rows. The adapter also saw the last
8,192 validation labels, and still did worse. Against the adapter's own global mixer,
the local experts scored {{tr.cook.vs_global}}% ({{tr.cook.vs_global.ci}}) and
{{tr.eta.vs_global}}% ({{tr.eta.vs_global.ci}}). With delayed labels arriving during
the test week the difference from the bare tree was {{tr.cook.delayed}}% ({{tr.cook.delayed.ci}}) and {{tr.eta.delayed}}%
({{tr.eta.delayed.ci}}).

**Olist.** Receipt-driven RMA added between monthly refits changed RMSE by
{{ol.addon}}% ({{ol.addon.ci}}). Replacing the refits with a frozen tree plus RMA
changed it by {{ol.frozen}}% ({{ol.frozen.ci}}), a loss. The adapter lowered mean
absolute error from {{om.mae.monthly}} to {{om.mae.monthly_rma}} days and moved bias
from {{om.bias.monthly}} to {{om.bias.monthly_rma}} days: fast deliveries report
first, so learning from receipts alone pulls every forecast early.

**NYISO, 2025.** A frozen tree correction took the operator's mean absolute error
from {{ny25.mae.operator}} to {{ny25.mae.frozen}} MW. Adding the default adapter gave
{{ny25.mae.full}} MW, a change of {{ny25.vs_frozen}}% ({{ny25.vs_frozen.ci}}). Monthly
refits gave {{ny25.mae.monthly}} MW, and the adapter was {{ny25.vs_monthly}}%
({{ny25.vs_monthly.ci}}) against them.

**Chronos-3 on its own errors.** Correcting Chronos-3 from its past errors lowered
RMSE in {{ch1.own.wins}} of 12 regions in January to June (median {{ch1.own}}%,
{{ch1.own.ci}}) and in {{ch2.own.wins}} of 12 in July to November (median
{{ch2.own}}%, {{ch2.own.ci}}). The same adapter on the operators' own forecasts
lowered median RMSE by {{ch1.operator}}% and {{ch2.operator}}%. Much of that is a
persistent hourly offset: against subtracting last week's mean error for each hour,
the gain was {{ch1.profile}}% ({{ch1.profile.ci}}) and {{ch2.profile}}%
({{ch2.profile.ci}}). A strong pretrained
model left little for its own errors to correct, and a weak published forecast left a
great deal.

**Retail and insurance.** RMA raised AUC over the frozen classifier, from
{{re.ecom.frozen}} to {{re.ecom.rma}} on offers and from {{re.home.frozen}} to
{{re.home.rma}} on quotes. Refitting the trees with the same labels reached
{{re.ecom.refit}} and {{re.home.refit}}. The difference between RMA and the refit was
{{re.ecom.vs_refit}} ({{re.ecom.vs_refit.ci}}) and {{re.home.vs_refit}}
({{re.home.vs_refit.ci}}). Eighty extra shallow trees fitted with the frozen
model's log odds as an offset, an exploratory control, reached {{re.ecom.trees}} and {{re.home.trees}}.

**Aerial imagery.** The default adapter raised frozen SigLIP 2 accuracy from
{{ae.acc.bare}}% to {{ae.acc.adapter}}%. A plain logistic head reached
{{ae.acc.logistic}}%, and the difference between the adapter and the additive
logistic head was {{ae.vs_additive}} points ({{ae.vs_additive.ci}}). The adapter had
the lowest log loss, {{ae.nll.adapter}} against {{ae.nll.additive}} for the additive
head and {{ae.nll.logistic}} for the plain one. Its accuracy result is inconclusive.

### Feedback that tells the base model something new

**Orders still in transit.** A tree refitted on delivered orders knows nothing about
the orders that have not arrived. Their ages say how fast the network is moving now.
The pending-order correction lowered monthly LightGBM RMSE from {{om.rmse.monthly}}
to {{om.rmse.monthly_plus}} days, {{om.gain}}% ({{om.gain.ci}}), with lower RMSE in
{{om.months}} of 10 months and bias moving from {{om.bias.monthly}} to
{{om.bias.monthly_plus}} days. The gain in mean absolute error was {{om.mae_gain}}%
({{om.mae_gain.ci}}), which includes zero. The regional rate added {{om.vs_global}}%
({{om.vs_global.ci}}) over the global rate alone. On {{om.aug.orders}} later orders
the RMSE gain was {{om.aug.gain}}%, from a single month.

With monthly CatBoost on the same orders the gain was {{cb.gain}}% ({{cb.gain.ci}}),
in {{cb.months}} of 10 months. A rolling seven-day bias correction, the simple online
control, raised CatBoost RMSE from {{cb.rmse.bare}} to {{cb.rmse.bias}}, and the
pending-order correction beat it by {{cb.vs_bias}}% ({{cb.vs_bias.ci}}).

Both lower bounds are close to zero. The intervals rest on about ten 30-day blocks
from one marketplace and take no account of the approaches we tried first.

**A second forecaster.** Chronos-3 can take the operator's forecast as a covariate.
Correcting that model from its own errors lowered RMSE in {{ch2.covariate.wins}} of
12 regions (median {{ch2.covariate}}%, {{ch2.covariate.ci}}). A regression on the
disagreement between the two forecasts, the method the second protocol named,
lowered it in {{ch2.paired.wins}} of 12 (median {{ch2.paired}}%, {{ch2.paired.ci}}).
A single learned weight between Chronos-3 and the separately corrected operator
forecast did better than both: lower RMSE in {{ch2.blend.wins}} of 12 regions, median
{{ch2.blend}}% ({{ch2.blend.ci}}) over {{ch2.blend.hours}} hours, and
{{ch2.blend_vs_operator}}% ({{ch2.blend_vs_operator.ci}}) against the corrected
operator alone. The disagreement regression against the blend was
{{ch2.paired_vs_blend}}% ({{ch2.paired_vs_blend.ci}}). The blend was computed after the disagreement regression had been
scored. [Section 5](#5-follow-up-tests) reports the unsuccessful replication.

**Recent errors of an outside forecast.** In 2026 the thirteen-weight correction
lowered NYISO's mean absolute error from {{ny26.mae.operator}} to {{ny26.mae.memory}}
MW over {{ny26.zone_hours}} zone-hours. That is {{ny26.vs_operator}}%
({{ny26.vs_operator.ci}}) against the raw operator forecast and {{ny26.vs_bias}}%
({{ny26.vs_bias.ci}}) against a seven-day zone bias correction. Against the tree
corrections it was {{ny26.vs_frozen}}% ({{ny26.vs_frozen.ci}}) for the frozen tree
and {{ny26.vs_monthly}}% ({{ny26.vs_monthly.ci}}) for monthly refits. It matched the
trees and did not beat them. This is a correction in place of the tree and was not
tested on top of it.

**Documents judged before.** In search the adapter stores query and document pairs
with their relevance labels. It raised nDCG@10 over the logistic head from
{{se.nfcorpus.logistic}} to {{se.nfcorpus.rma}} on NFCorpus and from
{{se.scifact.logistic}} to {{se.scifact.rma}} on SciFact. After scoring we split the
SciFact queries by whether any relevant document had also been relevant to a training
query.

| SciFact queries | Count | Logistic head | Logistic + kNN | Logistic + RMA |
| :--- | ---: | ---: | ---: | ---: |
| A relevant document was judged in training | {{se.scifact.any.queries}} | {{se.scifact.any.logistic}} | {{se.scifact.any.knn}} | {{se.scifact.any.rma}} |
| None was | {{se.scifact.none.queries}} | {{se.scifact.none.logistic}} | {{se.scifact.none.knn}} | {{se.scifact.none.rma}} |

The whole gain came from the first group. In the second the correction lowered the
score. All {{se.nfcorpus.queries}} NFCorpus test queries fall in the first group. The
adapter is recalling judged documents. It is not learning relevance that carries over
to new documents. A simpler use of the same memory, a weighted vote of neighbouring
labels, matched it on NFCorpus (RMA minus vote {{se.nfcorpus.rma_minus_knn}},
{{se.nfcorpus.rma_minus_knn.ci}}) and trailed it on SciFact
({{se.scifact.rma_minus_knn}}, {{se.scifact.rma_minus_knn.ci}}). The logistic head
reads scores and ranks, so it cannot recall a document. We did not try a trained head
on the pair embeddings, which could.

The MiniLM cross-encoder scored {{se.nfcorpus.cross_encoder}} and
{{se.scifact.cross_encoder}}, below the logistic head on both. It is a small, older
reranker and was not trained on these judgments. These scores say nothing about a
current reranker. Section 5 tests a calibrated BGE cross-encoder separately.

**A few labelled examples.** On BANKING77 the default adapter added
{{in.qwen.mean_gain}} and {{in.bge.mean_gain}} accuracy points to class-mean
classifiers, and {{in.qwen.rma_gain}} ({{in.qwen.rma_gain.ci}}) and {{in.bge.rma_gain}}
({{in.bge.rma_gain.ci}}) to calibrated kernel ridge. With BGE, plain logistic
regression at {{in.bge.logistic}}% was still above kernel ridge with the adapter at
{{in.bge.kernel_rma}}%. The local residual was written after those scores and then
tested on CLINC150 under a protocol fixed before that dataset was scored. It added
{{in.qwen.clinc}} ({{in.qwen.clinc.ci}}) and {{in.bge.clinc}} ({{in.bge.clinc.ci}})
points. The gains are small. The same residual on logistic heads, an
exploratory follow-up, gave {{in.qwen.head}} ({{in.qwen.head.ci}}), {{in.bge.head}}
({{in.bge.head.ci}}) and, on the aerial images, {{in.siglip.head}}
({{in.siglip.head.ci}}).

### Cost

All times are from one shared desktop machine under other load. They indicate the
order of magnitude and are not benchmarks of latency.

**A small correction against the default adapter.**

| Study | Default adapter | Small correction | Accuracy difference, small minus default |
| :--- | ---: | ---: | :--- |
| BANKING77, Qwen3: inference seconds | {{in.qwen.seconds.rma}} | {{in.qwen.seconds.local}} | {{in.qwen.local_vs_rma}} points ({{in.qwen.local_vs_rma.ci}}) |
| BANKING77, BGE: inference seconds | {{in.bge.seconds.rma}} | {{in.bge.seconds.local}} | {{in.bge.local_vs_rma}} points ({{in.bge.local_vs_rma.ci}}) |
| NFCorpus: correction seconds, document lookup | {{se.nfcorpus.seconds.rma_again}} | {{se.nfcorpus.seconds.lookup}} | {{se.nfcorpus.similar}} against {{se.nfcorpus.rma}} nDCG@10 |
| SciFact: correction seconds, document lookup | {{se.scifact.seconds.rma_again}} | {{se.scifact.seconds.lookup}} | {{se.scifact.document}} against {{se.scifact.rma}} nDCG@10 |

The local residual was {{in.qwen.seconds.ratio}} and {{in.bge.seconds.ratio}} times
faster at inference than the default adapter for the same or slightly better accuracy.
This compares two of our own methods and says nothing about cost against a strong
outside baseline. In search, looking up a document's past errors weighted by query
similarity came within {{se.nfcorpus.rma_minus_similar}}
({{se.nfcorpus.rma_minus_similar.ci}}) of the pair memory on NFCorpus. On SciFact the
pair memory beat the best lookup by {{se.scifact.rma_minus_document}}
({{se.scifact.rma_minus_document.ci}}). The lookup timer covers three controls scored
together, and the lookups were added after the document-reuse result was seen.

**A correction against refitting the base.**

| Study | Arm | CPU seconds | RMSE or MAE |
| :--- | :--- | ---: | ---: |
| Olist, per seed | Frozen tree | {{om.cpu.frozen}} | {{om.rmse.frozen}} |
| | Frozen tree + pending orders | {{om.cpu.frozen_plus}} | {{om.rmse.frozen_plus}} |
| | Monthly refit | {{om.cpu.monthly}} | {{om.rmse.monthly}} |
| | Monthly refit + pending orders | {{om.cpu.monthly_plus}} | {{om.rmse.monthly_plus}} |
| NYISO 2026 | Frozen tree | {{ny26.cpu.frozen}} | {{ny26.mae.frozen}} |
| | Thirteen weights | {{ny26.cpu.memory}} | {{ny26.mae.memory}} |
| | Monthly refit | {{ny26.cpu.monthly}} | {{ny26.mae.monthly}} |

On Olist, a frozen tree with the pending-order correction used
{{om.cpu.frozen_share}}% of the CPU time of monthly refits. Its RMSE difference from
the monthly refit was {{om.frozen_gain}}% ({{om.frozen_gain.ci}}), which includes
zero, and in the extra month the correction did not help the frozen tree at all
({{om.aug.frozen}} against {{om.aug.frozen_plus}}). The most accurate arm, refit plus
correction, cost {{om.cpu.monthly_ratio}} times the refit alone. On NYISO the thirteen
weights used {{ny26.cpu.share}}% of the monthly refit's CPU time with a difference of
{{ny26.vs_monthly}}% ({{ny26.vs_monthly.ci}}), but the frozen tree used less than half
the CPU time of the weights and its interval against them also includes zero. Neither
study shows that a cheap correction beats a refit. Both show that it was not
measurably worse at a fraction of the cost, over one test period each.

**Where the adapter cost more.** On retail offers, RMA used {{re.ecom.cpu.rma}} CPU
seconds in total across three seeds and the parameter search, against
{{re.ecom.cpu.refit}} for the refit, which was also more accurate. On insurance quotes the two cost {{re.home.cpu.rma}} and
{{re.home.cpu.refit}}. On the aerial images the adapter took {{ae.ms.adapter}} ms to
predict against {{ae.ms.logistic}} ms for the logistic head. In search, the pair
memory's correction took {{se.scifact.seconds.rma}} s on SciFact and
{{se.nfcorpus.seconds.rma}} s on NFCorpus on CPU. MiniLM on a GPU took
{{se.scifact.seconds.minilm}} s and {{se.nfcorpus.seconds.minilm}} s, so the memory
was faster on one dataset and slower on the other. The logistic head alone scored
the NFCorpus test set in {{se.nfcorpus.seconds.logistic}} s. On TabReD the compact tree
was {{tr.cook.speedup}} and {{tr.eta.speedup}} times faster in total than the
1,600-tree model at nearly the same error. That saving belongs to the tree. The
adapter made it worse.

The corrections are cheap next to the pretrained models they sit on. The Chronos-3
calls took {{ch1.seconds.model}} s on a GPU in the first period and
{{ch2.seconds.model}} s in the second, and the corrections {{ch1.seconds.adapter}} s
and {{ch2.seconds.operator}} s on CPU. The blend weight itself was outside these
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
| Blend, January through November | {{rep.blend.wins}}/12 | {{rep.blend}}% | {{rep.blend.ci}} |
| Blend, January through June only | {{rep.early.wins}}/12 | {{rep.early}}% | {{rep.early.ci}} |
| Chronos-3 corrected from its own errors | {{rep.self.wins}}/12 | {{rep.self}}% | {{rep.self.ci}} |
| Corrected operator forecast alone | {{rep.operator.wins}}/12 | {{rep.operator}}% | {{rep.operator.ci}} |

The primary rule required at least nine wins and a positive lower bound. Both
conditions failed. January through June, which avoids the dates of the original
post-hoc comparison, also missed both. The data remain compatible with a small
gain. They do not justify recommending the blend or replacing Chronos-3 with the
cheaper corrected operator forecast.

**Selective routing.** An exploratory follow-up reused the CLINC150 requests.
The optional gate assigned lower weights to out-of-scope requests on average.
But a separate leave-one-out test required the estimated gain to exceed one
standard error. It set the overall correction strength to zero on all five
draws with each encoder. Accuracy changed by {{gate.qwen}} points for Qwen and
{{gate.bge}} for BGE. The gated rule gave up the original gains. A useful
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
| Plain monthly tree | {{multi.mae.monthly_tree}} | {{multi.cpu.monthly_tree}} |
| Yearly tree plus thirteen weights | {{multi.mae.frozen_tree_plus_13}} | {{multi.cpu.frozen_tree_plus_13}} |
| Monthly tree trained with the memory features | {{multi.mae.monthly_tree_with_13_features}} | {{multi.cpu.monthly_tree_with_13_features}} |

The primary standalone correction gained {{multi.linear_13}}% (95% interval
{{multi.linear_13.ci}}), missing the margin. The secondary yearly hybrid gained
{{multi.frozen_tree_plus_13}}% ({{multi.frozen_tree_plus_13.ci}}). It passed the
efficiency rule, with no adjustment for testing two candidates. The interval still
allows a small accuracy loss. The independent implementation verified accuracy.
Timing came from the main run alone and excludes shared data preparation.
The post-hoc comparison with the best monthly tree puts the hybrid's excess
MAE at {{multi.cost}}% ({{multi.cost.ci}}). It cannot claim the same accuracy
tolerance against that model.

Adding the correction to monthly refits gained {{multi.monthly_tree_plus_13}}%
({{multi.monthly_tree_plus_13.ci}}) overall, but lost slightly in 2023 and
missed the requirement to improve every year.

**Giving trees the backlog.** We added six waiting counts to monthly LightGBM
and compared the same model with and without the regional correction.
Positive values mean lower RMSE with the correction.

| Stream | RMSE reduction (%) | 95% interval |
| --- | ---: | ---: |
| [Olist, exploratory](../../benchmarks/add-on/delivery-pending-orders/README.md) | {{pending.olist}} | {{pending.olist.ci}} |
| Chicago sanitation | {{pending.chicago_sanitation}} | {{pending.chicago_sanitation.ci}} |
| NYC environmental protection | {{pending.nyc_dep}} | {{pending.nyc_dep.ci}} |
| NYC housing | {{pending.nyc_hpd}} | {{pending.nyc_hpd.ci}} |

Only Chicago passed both stream tests in the [municipal study](../../benchmarks/add-on/service-requests-311/README.md).
The regional adapter over a plain monthly tree averaged {{pending.mean}}% gain.
Neither cross-stream criterion passed. Counts alone improved on the plain model in
all three streams. In Chicago a simple rolling bias correction on the plain tree
came close to the regional method. Administrative closure differs from delivery,
and the city results do not establish transfer to another retail marketplace.

**A calibrated cross-encoder.** The [reranker study](../../benchmarks/add-on/search-reranking-sota/README.md)
kept the same thirty candidates per query. Fast document memory improved
BGE-reranker-v2-m3 by {{rerank.nfcorpus}} nDCG@10 on NFCorpus
({{rerank.nfcorpus.ci}}) and {{rerank.scifact}} on SciFact ({{rerank.scifact.ci}}).
Both test sets had been inspected before. All NFCorpus queries shared a relevant
document with training. On SciFact the gain was {{rerank.seen}} on the 165 such
queries and zero on the other 135. The hybrid changed that latter score by
{{rerank.hybrid}} ({{rerank.hybrid.ci}}). The fast method did not clearly beat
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
on Olist and the thirteen weights on NYISO, at {{om.cpu.frozen_share}}% and
{{ny26.cpu.share}}% of the refit's CPU time, each with an accuracy interval that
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
* **One anomalous region.** TVA's base RMSE is {{ch1.tva}} in January to June and
  {{ch2.tva}} in July to November in the saved results, which points to a few bad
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

<!-- sources -->
