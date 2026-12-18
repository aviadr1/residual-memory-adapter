# When to use residual memory

Start with the strongest model you can actually deploy. **What could the
adapter know at prediction time that this model misses?** A useful answer
might be which documents helped similar users, how long today's orders have
already been waiting, or how the model has been wrong since its last update.
If the answer is simply “more labels”, try recalibration and a refit first.

The [working paper](../paper/add-on-adaptation/draft.md) compares specific
models on the same tasks. It does not establish that adding RMA to an
arbitrary state-of-the-art model improves it, or that a cheaper model with
RMA can generally match one. The strongest cases involve different tools.

## Where I would try it

| Situation | First choice | What the evidence supports |
| --- | --- | --- |
| A frozen binary classifier must stay within a cumulative log-loss budget | Wrap the proposed correction in `FrozenAdaptiveMixture` for immediate labels or `BinaryLossBudget` for delayed labels. | With a budget of ln 2 nats, the [delayed replay](../benchmarks/heldout/early-signals/README.md) retained 85.5% of the unguarded gain on airlines and 98.2% on bank marketing. |
| Search over a stable collection with repeated judgments | Compare a per-document lookup with memory of query–document pairs. | On [SciFact](../benchmarks/add-on/search-reranking/README.md), pair memory raised nDCG@10 from 0.7608 to 0.8197 over logistic reranking and beat the lookup at 0.8019. On NFCorpus, a simple neighbor vote matched it. |
| A frozen text encoder and only ten examples per intent | Fit a logistic or kernel classifier, then test the lightweight local correction using out-of-fold errors. | On [CLINC150](../benchmarks/add-on/intent-routing/README.md), it added 0.28 accuracy points with Qwen and 0.32 with BGE over calibrated kernel ridge. On BANKING77, BGE logistic alone beat the full kernel-plus-RMA combination. |
| Delivery estimates drift between refits and open orders are observable | Keep monthly refits. Test `PendingOrderAdapter` against supplying the tree with the same live backlog features. | On [Olist](../benchmarks/add-on/delivery-pending-orders/README.md), RMSE fell 4.91% for LightGBM and 4.85% for CatBoost. Both used the same orders. The result is exploratory. |
| A regression model cannot be updated during a shift | Replay recent residuals against a rolling bias correction, respecting label delays. | The [seven development streams](../review/peer-review-tabular.md) showed median RMSE reductions of 4.9% over frozen recalibration and 3.7% over retrained recalibration. On [eight new forecasting series](../benchmarks/add-on/eight-series/README.md), RMA won four against a matched global mixer and the median was −0.29%. |

The [formal result](../theory/README.md) concerns **cumulative binary log
loss** relative to the frozen predictor under the wrapper's assumptions.
It allows losses on individual predictions. It gives no guarantee about
accuracy, ranking, RMSE or any subgroup. Lean checks the mathematical
bound in exact arithmetic. The observed percentages above are empirical.

## When to choose something else

* **You can retrain on the same labels.** On [retail and insurance](../benchmarks/add-on/retail-insurance/README.md),
  refitting LightGBM and fitting shallow residual trees both gave higher
  AUC at lower total cost. On [two duration tasks](../benchmarks/add-on/order-duration-tabred/README.md),
  compact CatBoost achieved the savings on its own. Static RMA raised RMSE.
* **Most search targets are new.** On the 135 SciFact queries with no
  relevant document previously judged positive, nDCG@10 fell from 0.7810
  to 0.7601. That split requires test judgments. A production system
  cannot use it to decide which queries should receive a correction.
* **Top-1 image accuracy or latency matters most.** On [aerial images](../benchmarks/add-on/aerial-imagery/README.md),
  a logistic head reached 87.29% versus 86.69% for RMA and was much faster.
  RMA had the lowest log loss. Choose the metric before choosing the head.
* **Completed deliveries are your only live signal.** Short trips finish
  first. Updating on receipts alone pushed [Olist estimates](../benchmarks/add-on/delivery-olist/README.md)
  about 2.3 days early even after monthly retraining. Keep the refit.
* **The foundation forecaster already sees the operator forecast.**
  The [Chronos-3 blend](../benchmarks/add-on/grid-load-chronos/README.md)
  looked promising on its first panel. On twelve other regions it won
  eight, short of the required nine, and the interval included zero.
  Keep the original forecast unless a new signal changes the comparison.

## What to improve next

These are research priorities. The [study index](../benchmarks/add-on/README.md)
and [follow-up results](../paper/add-on-adaptation/draft.md#5-follow-up-tests)
separate completed comparisons from open questions.

1. **Find out whether the waiting-time information or the adapter earns
   the gain.** Give the monthly tree the same counts and ages of open jobs
   available at each prediction. Compare it with the adapter on Olist and
   on city service requests. If those features recover the gain, recommend
   them for retrainable models and test the adapter separately for frozen ones.
2. **Spend search time only where memory helps.** Start with a cheap
   document lookup. Test whether query similarity, the number of past
   judgments and their age predict when a full pair search helps. Select
   thresholds on validation data. Compare against a modern cross-encoder
   on identical candidates and report the no-shared-positive subset separately.
3. **Make the routing correction selective without turning it off.**
   The exploratory confidence rule selected zero strength for both encoders
   on every support draw. Test gradual shrinkage against always-on and
   always-off controls on a fresh intent dataset. Require an in-scope
   accuracy gain and check out-of-scope detection and log loss separately.
4. **Measure a cheaper replacement fairly.** The [NYISO correction](../benchmarks/add-on/grid-load-nyiso/README.md)
   used about one fifth of a monthly refit's CPU time, but a frozen tree
   cost less still. Compare all three across years. For each application,
   set the largest acceptable accuracy loss and the minimum cost saving
   before scoring. Require the confidence interval to rule out that loss.
   Count feature collection, encoding, fitting, updates, serving and memory.
   On BANKING77 the lightweight step was 67× to 122× faster than our own
   full correction. Those ratios exclude encoding and the underlying
   classifier. They cannot establish a speedup over an external model.

For any new domain, reserve a fresh dataset or time window before tuning.
Compare the base, the base plus RMA, and the simplest method with the same
information and timing. Keep the results for failures and for cases where
the correction abstains. A method that always falls back can look safe while
delivering none of the intended benefit.
