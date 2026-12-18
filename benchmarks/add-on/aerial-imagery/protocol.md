# Land-use transfer protocol

Fixed locally on 2026-12-18 before scoring. This is a new closed-set
cross-collection test, not an official dataset split or public preregistration.

* Use every UC Merced image in the 19 matching classes for supervision.
  Match names after removing underscores and equating storage tanks with
  storage tank. Exclude agricultural and buildings. Target the entire matching
  portion of the timm RESISC45 test partition. Keep first occurrences within
  collections and prefer source over target for exact RGB matches or 64-bit
  DCT perceptual hashes within Hamming distance 4. No target updates, prompt
  search, model selection or hyperparameter search.
* Freeze google/siglip2-so400m-patch14-384. Normalize image and text vectors.
  Prompt each RESISC45 class once as "a satellite photo of {class}." with
  underscores replaced by spaces. Softmax its scaled similarities for
  single-label classification. Share the resulting logits and images across
  heads. Use the checkpoint scale also for cosine class prototypes.
* Compare bare, source NLL temperature fit (T in [0.05, 20]), normalized class
  centroids, multinomial logistic regression (summed NLL + 0.5 times squared
  weight norm, no intercept) both standalone and as an additive correction
  to frozen logits, and default RepresentationAdapter. Use identical source
  labels for all fits, shuffled seed 42, adapter updates in batches of 64.
  Keep targets at one time immediately after the final update.
* Primary outcome is adapter minus additive logistic accuracy in percentage
  points. Also report all accuracies and natural-log losses, paired 95%
  percentile intervals for differences against each control (5,000 bootstrap
  resamples of whole target classes, seed 42), and single-thread CPU fit and
  full target inference times (median of three after warm-up), excluding
  shared feature extraction. Report common GPU cost separately. Keep all
  outcomes regardless of ranking.
