# Adapt any frozen predictor with `UniversalAdapter`

`UniversalAdapter` wraps a frozen regression, binary, or multiclass predictor
without modifying the base model or writing dataset-specific correction code.
Pass your frozen model's predictions alongside whichever optional context
signals exist in your domain, and the adapter maintains up to six
complementary forms of residual memory:

| Memory channel | Activated when you pass | What it tracks |
| :--- | :--- | :--- |
| **Global** | Always | Fast (7-step) and slow (56-step) recency-weighted residual bias / damped Newton offset, plus optional logit temperature calibration. |
| **Linear residual** | Always (adds projected features when `X=` is passed) | Scale-invariant online discounted / analytical LOO Ridge regression on `[1, z(base_pred)]` (plus up to 32 random-projected features of `X`), capturing multiplicative recalibration and regime-scale drift. |
| **Temporal** | `slot=` (and/or sequential `update`) | Multi-horizon (7, 28, 91 step) periodic slot and hierarchical Empirical-Bayes `(entity_id, slot)` error profiles (shrunk toward `entity + slot - global`) plus fast-minus-slow bias trend. |
| **Entity** | `entity_id=` (plus `X=` for context weighting) | Query-similarity-gated Empirical-Bayes per-entity residual mean and query-similarity-weighted entity residual (`0.0` identically for unseen entities). |
| **Similarity** | `X=` | Auto-calibrated 3-scale (`sharp` prediction-aware, `med`, `broad`) distance-attenuated cosine-kernel residual memory in feature/embedding space (`sim_ref_` anchored so far/OOD queries decay toward zero), with exact consecutive-row deduplication for fast reranking. |
| **Pending outcomes** | `fit_pending(...)` + `update_pending(...)` | Counting-process hazard shift from observed completions vs. expected exposure across all open items at risk. |

A strictly causal, scale-invariant, regularized **non-negative meta-learner**
evaluates every active channel on out-of-sample predictions (pre-update in
streaming mode via a dual-speed Fixed-Share mixture over fast `HL=10`, slow
`HL=60`, and zero-weight `base` regimes; exact leave-one-out in batch `fit`
mode) and learns continuous channel weights $w_m \ge 0$. Unhelpful channels
shrink automatically toward `0.0`, leaving the frozen base prediction
untouched. Calling `disable()` returns exact unmodified base
predictions/logits immediately.

---

## Streaming regression (temporal, entity, and global memory)

```python
from residual_memory_adapter import UniversalAdapter

adapter = UniversalAdapter(task="regression")

for day_base, day_y, country_ids, hours in stream:
    # Predict first using only past residuals and learned channel weights.
    pred, diag = adapter.predict_with_diagnostics(
        day_base, entity_id=country_ids, slot=hours,
    )
    # After labels arrive, update scores pre-update channels first, then ingests.
    adapter.update(
        day_base, day_y, entity_id=country_ids, slot=hours,
        channel_deltas=diag["channel_deltas"],
    )

print(adapter.channel_weights())
```

For delayed-label streams (e.g. a 1-day or 30-day release lag), save
`diag["channel_deltas"]` at issuance and pass it back to `update(...)` when the
corresponding labels mature so the meta-learner always scores the exact
out-of-sample channel predictions that were actually issued.

---

## Delayed duration streams with pending outcomes

```python
adapter = UniversalAdapter(task="regression", clip_bounds=(0.0, 30.0))

# Initialize survival curves on mature historical observations only.
adapter.fit_pending(base_mature, duration_mature, completed_mature, cap=30.0)

# Each midnight, ingest strictly causal exposure over open and newly closed items.
adapter.update_pending(day, started_active, completed_active, base_active, entity_id=districts)

# At a monthly base-model refit, rebuild survival curves while keeping learned meta-weights.
adapter.rebase_pending(new_base_mature, duration_mature, completed_mature, cap=30.0)
```

---

## Offline batch adaptation (search reranking & frozen embeddings)

Pass out-of-fold base logits to `fit(...)` (never in-sample training logits):

```python
# Search reranking over recurring documents (binary logits)
rerank = UniversalAdapter(task="binary").fit(
    oof_logits, y_train, X=query_embeddings, entity_id=doc_ids,
)
scores = rerank.predict_logits(test_logits, X=test_queries, entity_id=test_doc_ids)

# Multiclass classification over frozen text/vision embeddings
clf_adapter = UniversalAdapter(task="multiclass", n_classes=C).fit(
    oof_logits, y_train, X=train_embeddings,
)
proba = clf_adapter.predict_proba(test_logits, X=test_embeddings)

# Instant rollback to exact unmodified base logits
clf_adapter.disable()
```

---

## Known scope and limits

- **Out-of-fold logits required for `fit()`:** Passing in-sample training
  logits makes stored residuals artificially small and biases LOO meta-weights.
- **Hard worst-case log-loss guarantees:** `UniversalAdapter` is an empirical
  self-selecting combiner. When a proved cumulative binary log-loss excess cap
  ($\le \ln 2$) against the frozen model is required, wrap its output in
  `FrozenAdaptiveMixture` (immediate feedback) or `BinaryLossBudget` (delayed
  settlement).
- **Independent multi-domain benchmark:** See
  [`benchmarks/add-on/universal-adapter/README.md`](../benchmarks/add-on/universal-adapter/README.md)
  for the preregistered six-study evaluation (v1 + v2 unseen holdouts) of the frozen default adapter.
