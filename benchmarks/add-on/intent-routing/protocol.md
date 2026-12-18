# BANKING77 support-ticket routing

Local design before scoring. Use the official train and test CSVs at
PolyAI commit 57ec275d8078af65b7731c2a98be812d844a6d6b. The primary
question is whether memory improves a trained classifier given exactly
ten labeled requests per intent. Keep all 77 intents and 3,080 test
requests. Draw support from the 10,003 training rows without replacement
within each class, seeds 42–46. Use only the support labels and the 77
class names. All methods have the same budget and no test feedback.
Only label names have underscores replaced by spaces. Compare frozen
Qwen3-Embedding-0.6B and BGE-small-en-v1.5, independently.

* The primary base represents each class by its normalized support mean.
  Subtract the support mean across classes from each vector before
  normalization. Use 30 times the cosine as the logits. Compare this
  base with the repo's default multiclass RepresentationAdapter trained
  on out-of-fold logits. Split support into ten folds, each holding out
  one example per class, so a labeled example does not predict itself.
  Use one timestamp for all support, with no arbitrary row-age ordering.
* Compare label-name similarity, nearest example, normalized class means,
  multinomial logistic regression (C=10), kernel ridge regression and a
  simple 75% class-mean / 25% label-name score. For a separate experimental
  residual memory, regress out-of-fold probability residuals on
  K = cosine + cosine squared with ridge 0.5, then add 5 times the predicted
  residual to base logits. Use this same kernel and penalty for the direct
  one-hot kernel ridge control. Also test both corrections on the simple
  mean/name mixture to separate label-name information from adaptation.
* Primary outcome is top-1 accuracy. Average correctness across the five
  support seeds for each query. Use 10,000 paired bootstrap draws over
  whole intents (seed 42) and report 95% intervals for point differences.
  Keep log loss secondary since score scales differ. A convincing default
  adapter win needs positive lower bounds against the identical base on
  both encoders. Check against the strongest control as well. Interpret
  additional comparisons as exploratory. Report training and inference
  times separately from once-only embedding costs. No claim of being
  best in the literature on this test.
* Label names are meaningful metadata. Other papers may sample different
  supports or omit names. A frozen encoder can have seen benchmark data
  in pretraining. No user IDs are available for grouping. This is a
  single classification benchmark, not a production time series.
