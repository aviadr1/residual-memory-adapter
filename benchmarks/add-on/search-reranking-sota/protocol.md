# Protocol: adaptive-gated fast residual memory on modern rerankers

Written before any test scoring. Fixed for the run; a later change is recorded here as a dated deviation.

- Data: the three archives in `Data and models` below (`nfcorpus`, `scifact`, `fiqa`). Splits by `split_queries`:
  - `normalize_text(text: str) -> str`: `' '.join(text.casefold().split())`.
  - `split_queries(queries: dict[str, str], parts: dict[str, set[str]]) -> dict[str, list[str]]`: if `'dev'` is missing, dev = train qids with `int(sha256(normalize_text(text)).hexdigest(), 16) % 5 == 0`, removed from train. Then in the order test, dev, train keep a qid only if its normalised text does not occur in a split handled earlier; duplicates inside one split all stay, as in the reference `load_data`. Returns sorted lists for `'train'`, `'dev'`, `'test'`. Does not change its inputs.
  - Documents are `title + ' ' + text`, stripped. Every official test query is kept.
- Candidates: exact cosine top 30 over the full corpus with the dense model, query prefix `Represent this sentence for searching relevant passages: `, normalised CLS, 512 tokens, FP16 on GPU, batches of 32 in input order (as the reference). Ties by corpus order. Every arm reorders this list; rerank ties keep dense order. Report recall@30, oracle nDCG@10 and queries with no retrieved positive.
- Labels: binary relevance = grade > 0; unjudged = 0. Memory, heads and all selection use train and dev only. Memory holds train rows only.
- Cross-encoders: (query, document) pairs, 512 tokens, score = `logits[:, 0]`. minilm scores test lists only. sota scores train, dev and test lists.
- Heads: `StandardScaler` then `LogisticRegression(C=1, max_iter=500)` fitted on all train candidate rows. `logistic` uses the reference 6 features. `sota_cal` uses those 6 plus 4 from the sota score: raw, within-list z-score, log of its 1-based rank within the list (ties by dense order), and best-in-list minus own. Margins are `decision_function`. Residuals use in-sample train margins (caveat to report).
- Arms, in this fixed order `ARMS`: `bge`, `minilm`, `sota`, `logistic`, `logistic_ridge`, `logistic_knn`, `logistic_doc_lookup`, `logistic_pair`, `logistic_fast`, `logistic_hybrid`, `sota_cal`, `sota_cal_ridge`, `sota_cal_knn`, `sota_cal_doc_lookup`, `sota_cal_pair`, `sota_cal_fast`, `sota_cal_hybrid`. For a base B in (`logistic`, `sota_cal`) with margin M:
  - `B_fast` (the adaptive-gated fast residual): `M + alpha * DocMemory.correction(ids, qvec, beta, tau)`. `DocMemory(ids, qvec, y, margin, n_docs)` takes train candidates `ids (n, k)` int, unit `qvec (n, d)`, labels `y (n*k,)` in 0/1, margins `(n*k,)`, and keeps `e = y - expit(margin)` and `h = p * (1 - p)` (`p = expit(margin)`). For candidate document d of eval query q, over the train rows i whose document is d: `s_i = clip(q . q_i, -1, 1)`, `w_i = exp(beta * (s_i - 1))` if `s_i >= tau` else 0, and `DocMemory.correction(ids, qvec, beta, tau)` has value `sum(w_i * e_i) / (LAMBDA + sum(w_i * h_i))` as float64 `(m, k)`. A document in no train list, or with every row below tau, gets exactly 0. A row of the result depends only on that eval query and the memory. No label of the eval rows is an input.
  - `B_hybrid`: `B_fast score + gamma * gate[:, None] * pair_residual`, `gate = query_gate(qvec, train_qvec, tau_q)` where `query_gate(qvec, train_qvec, tau) -> bool (m,)` is `(qvec @ train_qvec.T).max(axis=1) >= tau`.
  - `B_pair` (ungated pair memory, the earlier 'RMA' arm): `M + s * pair_residual`. `B_knn`: `M + s * knn_logit`. Both exactly as the reference (`RepresentationAdapter(task='binary', window_size=n_rows, k_neighbors=64, experts=(UniversalExpertSpec('local','local',kappa=20,lam=0.5),))`, one `update(..., t=0, update_meta=False)`, pair vector = query vector concatenated with document vector).
  - `B_doc_lookup` (non-adaptive control): `M + s * DocMemory.correction(ids, qvec, beta=0.0, tau=-1.0)`.
  - `B_ridge` (parametric control): `StandardScaler` then `LogisticRegression(C=c, max_iter=1000)` on `[M, q*d]` (margin plus the 768 elementwise products of the unit query and document vectors), fitted on train rows; score = `decision_function`.
- Grids: `ALPHAS = (0.25, 0.5, 1.0, 2.0)`, `BETAS = (5.0, 10.0, 20.0, 40.0)`, `TAUS = (-1.0, 0.6, 0.7, 0.8, 0.85, 0.9)`, `LAMBDA = 0.5`, `RIDGE_C = (0.001, 0.01, 0.1)`.
- Selection, on dev mean nDCG@10 only:
  - Controls take the plain best, first on ties: `pair` and `knn` s from `ALPHAS`; `doc_lookup` s from `(0.0,) + ALPHAS`; `ridge` c from `RIDGE_C`.
  - `fast`: candidates in the order `for beta in BETAS: for tau in TAUS: for alpha in ALPHAS`; best = highest dev mean, first on ties. Guard: `paired_bootstrap(ndcg_best - ndcg_base, draws=2000, seed=7)`; the arm is active only if its `lo > 0`. Inactive means alpha = 0.0 and the arm equals its base exactly.
  - `hybrid`: built on the selected fast score (the base when fast is inactive); candidates `for tau_q in TAUS: for gamma in ALPHAS`; same guard against the fast score; inactive means gamma = 0.0 and the arm equals `B_fast` exactly.
- Metric: nDCG@10, trec_eval convention (raw grades as gains, `1/log2(rank+1)`, ideal over all judged documents including unretrieved ones), mean over all test queries. Ordered by `argsort(-scores, kind='stable')`, first `min(10, k)` columns; value 0.0 where `ideal == 0`; non-finite scores raise `ValueError`.
- Intervals: paired percentile 95%, 10,000 query resamples, seed 42, unadjusted, for each pair in `COMPARISONS`, on all queries and inside each non-empty subgroup (`idx = np.random.default_rng(seed).integers(n, size=(draws, n))`; `lo, hi = np.percentile(delta[idx].mean(axis=1), [2.5, 97.5])`; returns floats `mean`, `lo`, `hi` and ints `wins` for `delta > 0`, `losses` for `delta < 0`; empty input raises `ValueError`).
- Subgroups, descriptive (they use test labels and are never a routing rule): a test query is `seen` if at least one of its documents with grade > 0 has grade > 0 for at least one retained train query (full train qrels, not only candidates); otherwise `unseen`.
- Win A, per dataset, primary arm `sota_cal_fast` against `sota_cal`; secondary `sota_cal_hybrid` against `sota_cal`:
  - `win_a(delta: dict, seen_delta: dict | None, unseen_delta: dict | None) -> dict`. The three inputs are `paired_bootstrap` dicts of arm minus base on all, seen and unseen test queries (`None` for an empty group). Output keys: `delta`, `lo`, `hi`, `gain_significant` (`lo > 0`), `seen_gain_significant` and `unseen_gain_significant` (group `lo > 0`, `None` for an empty group), `unseen_drop` (`-unseen_delta['mean']`, `None` when empty), `unseen_harm_ok` (`None` when empty, else `unseen_drop <= HARM_TOLERANCE` with `HARM_TOLERANCE = 0.002`), `status`, `scope`, `pass`.
  - `status` is `'harm'` if `hi < 0` or `unseen_harm_ok is False`; else `'win'` if `lo > 0`; else `'no_gain_no_harm'`.
  - `pass = status == 'win'`.
  - `scope` is `None` unless `status == 'win'`; then `'seen_and_unseen'` if both group flags are `True`, `'seen_only'` if seen is `True` and unseen is `False`, `'seen_only_unseen_untested'` if seen is `True` and unseen is `None`, `'unseen_only'` if unseen is `True` and seen is not `True`, else `'mixed'`.
  - A gain that shows only for seen queries still counts and is labelled by `scope`: this is the Lead's reading of the user's answer 'answers 2 or 3 are the ones' to whether such gains count as a signal for the paper; the Lead did not see the options, so it can be questioned.
- Win B, per dataset: does the memory let the cheap CPU ranker stand in for a cross-encoder? `logistic_fast` and, as the control without memory, `logistic` are each compared with `minilm` and with `sota`. Two answers are kept apart: `pipeline_pass` says whether the cheap CPU ranker, with or without memory, meets the speed-and-quality rule; `addon_pass` says whether the memory is what makes it pass (the plain head alone does not pass and the memory's own gain over the head is significant). Lead's reading of a question nobody answered: a result that holds for seen queries but falls behind on unseen ones is recorded as `seen_only`, is reported as a narrower finding, and counts for neither pass flag.
  - `win_b(ndcg: dict, groups: dict, per_query_ms: dict | None, addon_gain: dict) -> dict`. `ndcg` has the all-query means of `logistic`, `logistic_fast`, `minilm`, `sota`; `groups` is `{'seen': same keys or None, 'unseen': same keys or None}`; `addon_gain` is the `paired_bootstrap` dict of `logistic_fast` minus `logistic` on all queries. Output: `{'addon_gain': {'mean', 'lo', 'hi', 'significant' (lo > 0)}, 'vs_minilm': C, 'vs_sota': C, 'pipeline_pass', 'addon_pass'}`. `C = {'head_alone': A, 'with_addon': A, 'status', 'pipeline_pass', 'addon_pass'}` where `A` is computed for `logistic` (head alone) or `logistic_fast` (with add-on): `A = {'quality_all', 'quality_seen', 'quality_unseen', 'speedup_gpu', 'speed_ok', 'general_ok', 'seen_ok'}`.
  - Quality against minilm: `arm - minilm >= 0`. Against sota: `arm >= SOTA_RATIO * sota` (`SOTA_RATIO = 0.99`). Computed on all queries and inside each group (`None` for an empty group).
  - `speedup_gpu = per_query_ms['minilm_gpu' or 'sota_gpu'] / per_query_ms['logistic_cpu' or 'logistic_fast_cpu']`; `speed_ok = speedup_gpu >= MIN_SPEEDUP` (`MIN_SPEEDUP = 50.0`).
  - `general_ok = speed_ok and quality_all and quality_unseen is not False`. `seen_ok = speed_ok and quality_seen is True`.
  - `C['status']`, first match wins: `'head_alone_passes'` if `head_alone.general_ok`; `'addon_needed'` if `with_addon.general_ok` and `addon_gain.significant`; `'not_attributable'` if `with_addon.general_ok`; `'seen_only'` if `with_addon.seen_ok`; else `'fails'`.
  - `C['pipeline_pass'] = head_alone.general_ok or with_addon.general_ok`. `C['addon_pass'] = status == 'addon_needed'`. The top-level `pipeline_pass` and `addon_pass` are each the `or` of the two comparators. There is no key named `pass` in `win_b`.
  - With `per_query_ms=None` the speed fields, `general_ok`, `seen_ok`, every `status`, `pipeline_pass` and `addon_pass` are `None`; the quality fields are still filled.
- Signals (post-hoc and descriptive: they use test labels, change no verdict and are labelled so): what the memory adds that the reranker misses.
  - `signals(base_scores, corrections, gains, ideal, in_memory, nn_sim, sota_scores=None) -> dict`, post-hoc and label-using, for one fast arm on test: `promote_only` and `demote_only` (mean nDCG@10 of `base + maximum(c, 0)` and `base + minimum(c, 0)`); `corrections` `{'positive', 'negative', 'zero'}` each `{'candidates': int, 'relevant_rate': float or None}`; `rescued` and `lost` (test queries with more, respectively fewer, relevant documents in the top 10 than under the base); `by_similarity`: four bins from `np.array_split(np.argsort(nn_sim, kind='stable'), 4)`, each `{'queries', 'nn_sim_min', 'nn_sim_max', 'base', 'arm', 'delta'}`; and, when `sota_scores` is given, `beyond_cross_encoder` ``{'documents': relevant documents outside the top 10 of the zero-shot `sota` order but inside the arm's top 10, 'with_positive_correction': how many of them have c > 0}``. `nn_sim` is each test query's largest cosine to a train query.
- Timing. Shared first stage (query encoding, dense search) is excluded for every arm. Model load and downloads are excluded. GPU: FP16, batch 64, pairs sorted by document character length (longest first), tokenisation inside the timer, one warm-up batch before, `torch.cuda.synchronize()` before the clock stops; timed over all test lists. CPU cross-encoder: FP32, `torch.set_num_threads(4)`, timed one list (30 pairs) at a time on the latency sample = the 16 test qids with the smallest `sha256(qid)` hex; its per-query figure is flagged `extrapolated`. Adapter and heads: CPU, `threadpool_limits(4)`, batched over all test queries, median of 5 repeats; also one query at a time on the latency sample. Each stage records wall seconds (`perf_counter`) and process CPU seconds (`process_time`).
  - `per_query_ms[x] = 1000 * wall_s / queries timed`. `logistic_cpu` = BM25 scoring of the 30 candidates + logistic features and head. `logistic_fast_cpu` = `logistic_cpu` + fast correction. `shared_first_stage` = test query encoding + dense search (GPU). Win B uses the cross-encoder's GPU figure as numerator (the stricter choice); CPU ratios are reported next to it, and so are end-to-end ratios `(shared_first_stage + cross-encoder) / (shared_first_stage + logistic_fast_cpu)`, because the shared stage caps the whole-pipeline speed-up.
- Caveats that must be reported: NFCorpus and SciFact test sets were inspected in the earlier benchmark and motivated the gate, so they are not fresh; FiQA is fresh but has no document reuse, so it can only show whether the adapter stays harmless; heads and memory use in-domain train feedback while the cross-encoders are zero-shot; the plain head already passes the speed-and-quality rule against minilm without memory; pretraining overlap unknown; intervals unadjusted for many comparisons; the pipeline is deterministic, so seeds do not vary.

## Constants

- `K = 30`
- `BOOT_DRAWS = 10000`
- `BOOT_SEED = 42`
- `GUARD_DRAWS = 2000`
- `GUARD_SEED = 7`
- `HARM_TOLERANCE = 0.002`
- `MIN_SPEEDUP = 50.0`
- `SOTA_RATIO = 0.99`
- `DATASETS = ('nfcorpus', 'scifact', 'fiqa')`
- `ALPHAS = (0.25, 0.5, 1.0, 2.0)`
- `BETAS = (5.0, 10.0, 20.0, 40.0)`
- `TAUS = (-1.0, 0.6, 0.7, 0.8, 0.85, 0.9)`
- `LAMBDA = 0.5`
- `RIDGE_C = (0.001, 0.01, 0.1)`
- `ARMS = ('bge', 'minilm', 'sota', 'logistic', 'logistic_ridge', 'logistic_knn', 'logistic_doc_lookup', 'logistic_pair', 'logistic_fast', 'logistic_hybrid', 'sota_cal', 'sota_cal_ridge', 'sota_cal_knn', 'sota_cal_doc_lookup', 'sota_cal_pair', 'sota_cal_fast', 'sota_cal_hybrid')`
- `COMPARISONS` (tuple of `(a, b)` meaning `a` minus `b`, result keys `'<a>__minus__<b>'`), in order:
  1. `('logistic_ridge', 'logistic')`
  2. `('logistic_knn', 'logistic')`
  3. `('logistic_doc_lookup', 'logistic')`
  4. `('logistic_pair', 'logistic')`
  5. `('logistic_fast', 'logistic')`
  6. `('logistic_hybrid', 'logistic')`
  7. `('logistic_fast', 'logistic_ridge')`
  8. `('logistic_fast', 'logistic_knn')`
  9. `('logistic_fast', 'logistic_doc_lookup')`
  10. `('logistic_hybrid', 'logistic_fast')`
  11. `('logistic_hybrid', 'logistic_pair')`
  12. `('sota_cal_ridge', 'sota_cal')`
  13. `('sota_cal_knn', 'sota_cal')`
  14. `('sota_cal_doc_lookup', 'sota_cal')`
  15. `('sota_cal_pair', 'sota_cal')`
  16. `('sota_cal_fast', 'sota_cal')`
  17. `('sota_cal_hybrid', 'sota_cal')`
  18. `('sota_cal_fast', 'sota_cal_ridge')`
  19. `('sota_cal_fast', 'sota_cal_knn')`
  20. `('sota_cal_fast', 'sota_cal_doc_lookup')`
  21. `('sota_cal_hybrid', 'sota_cal_fast')`
  22. `('sota_cal_hybrid', 'sota_cal_pair')`
  23. `('logistic', 'bge')`
  24. `('sota', 'minilm')`
  25. `('sota_cal', 'sota')`
  26. `('logistic_fast', 'minilm')`
  27. `('logistic_fast', 'sota')`
  28. `('logistic_fast', 'sota_cal')`
  29. `('sota_cal_fast', 'logistic_fast')`

## Data and models

| dataset | archive SHA-256 | MD5 (matches BEIR table) | docs | train/dev/test after rules | removed train/dev | test queries seen/unseen |
|---|---|---|---|---|---|---|
| nfcorpus | efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b | a89dba18a62ef92f7d323ec890a0d38d | 3633 | 2582/323/323 | 8/1 | 323/0 |
| scifact | 536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165 | 5f7d1de60b170fc8027bb7898e2efca1 | 5183 | 643/164/300 | 2/0 (dev = hash carve of train) | 165/135 |
| fiqa | 32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02 | 17918ed23cd04fb15047f73e6c3bd9d9 | 57638 | 5500/500/648 | 0/0 | 0/648 |

- URL pattern: `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/<name>.zip`. FiQA has official train, dev and test qrels; all grades are 1. In FiQA no test or dev query has a relevant document that is relevant to any train query: the seen group is empty there, and on NFCorpus the unseen group is empty. Both groups must be nullable everywhere.
- Models (Hugging Face, public, safetensors, downloaded by `resolve/<revision>/<file>` URL, weights SHA-256 checked):
  - `dense`: `BAAI/bge-base-en-v1.5` @ `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`, weights SHA-256 `c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7`
  - `minilm`: `cross-encoder/ms-marco-MiniLM-L6-v2` @ `233902d25c440f23af6f7d6e94d2946bac0bee0a`, weights SHA-256 `821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae`
  - `sota`: `BAAI/bge-reranker-v2-m3` @ `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, weights SHA-256 `d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286` (has `sentencepiece.bpe.model` and `tokenizer.json` and no `vocab.txt`, so the reference file list would 404).
- Fallback rule: BAAI/bge-reranker-v2-m3 is the sota model; only if it cannot load, BAAI/bge-reranker-large @ 55611d7bca2a7133960a6d3b71e083071bbfc312 (weights c5ae4e262c60ed2fb507ec587358285377ec36ee0a2e6da029f0534272b06d36) replaces it, and the switch is written here and in sources.json before any test scoring.

## Timing definitions

per_query_ms, with n_test test queries and S[x] the stage wall_s: shared_first_stage = 1000*(S[query_encoding_test]+S[retrieval_test])/n_test; minilm_gpu = 1000*S[minilm_rerank_test_gpu]/n_test; sota_gpu likewise; minilm_cpu = 1000*S[minilm_rerank_test_cpu]/16 and sota_cpu likewise (flagged extrapolated); logistic_cpu = 1000*(S[bm25_test]+S[logistic_score_test])/n_test; fast_adapter_cpu = 1000*S[fast_score_test_logistic]/n_test; logistic_fast_cpu = logistic_cpu + fast_adapter_cpu (also when the fast arm is inactive); pair_cpu = 1000*S[pair_score_test]/n_test. Speed-ups are ratios of these values as named in the contract; end-to-end = (shared_first_stage + cross-encoder) / (shared_first_stage + logistic_fast_cpu).

- Named `speedup` keys: `logistic_vs_minilm_gpu`, `logistic_vs_sota_gpu`, `logistic_fast_vs_minilm_gpu`, `logistic_fast_vs_sota_gpu`, `logistic_fast_vs_minilm_cpu`, `logistic_fast_vs_sota_cpu`, `minilm_gpu_vs_cpu`, `sota_gpu_vs_cpu`, `fast_adapter_vs_pair` (each the ratio of the two `per_query_ms` values, slower over faster as named), and `end_to_end_logistic_fast_vs_minilm_gpu`, `end_to_end_logistic_fast_vs_sota_gpu` (`(shared_first_stage + cross-encoder) / (shared_first_stage + logistic_fast_cpu)`).
