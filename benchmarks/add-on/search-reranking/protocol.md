# Frozen retrieval protocol

Written before computing rankings. We inspected archive schemas, counts, duplicate
texts and grade frequencies. This is a local protocol, without external registration.

* Evaluate BEIR NFCorpus and SciFact independently. Retain every official test
  query with qrels. Reserve NFCorpus dev and SciFact training texts with
  SHA-256(normalized text) mod 5 equal to zero for validation. Normalize with
  casefold and whitespace collapsing. Remove earlier copies of texts shared
  across partitions, prioritizing test, then validation. Shared corpus allowed.
* Retrieve exact cosine top 30 over every title plus abstract using frozen
  BAAI/bge-base-en-v1.5 with the retrieval query instruction, normalized CLS
  and 512-token limit. No injected positives. All methods reorder this same
  list. Break dense ties by corpus order and reranking ties by dense order.
* Controls are BGE, BM25 (k1=1.2, b=.75), convex combination of within-list
  standardized BGE and BM25 (lexical weight 0 to 1 by .1), frozen MS MARCO
  MiniLM-L6-v2 cross-encoder (512 tokens), and L2 logistic regression
  (C=1, train-standardized raw and within-list standardized dense and BM25
  scores, log rank and gap to best dense). Fit binary relevance on train
  candidates only. Unjudged counts as zero throughout.
* Primary comparison is binary RepresentationAdapter versus the identical
  logistic head alone. Store all training pairs, concatenating unit query
  and document vectors. Use one cosine local expert, 64 neighbors, kappa
  20, lambda .5, same timestamp. Tune the logit correction multiplier from
  [.25, .5, 1, 2]. Also compare adding a smoothed kernel kNN relevance
  logit using the same neighbors, weights, .5 pseudocount per class and
  multiplier grid. Select each setting by highest mean validation nDCG@10,
  first on ties. No refit or adaptation on validation/test labels.
* Report macro nDCG@10 with raw grades, log2(rank+1) discounts, ideal
  computed over all judgments including retrieval misses. Report candidate
  recall and oracle nDCG. Paired percentile 95% intervals for RMA minus
  each comparator, 10,000 query resamples with seed 42, unadjusted.
  Measure batched wall time by stage and peak CUDA allocation. Keep all
  outcomes, including losses. No test-driven changes to methods or grids.
