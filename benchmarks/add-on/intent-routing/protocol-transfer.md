# CLINC transfer check

After the first BANKING77 results, freeze the lightweight residual
correction from kernel_check.py. Test it on CLINC150 at upstream commit
828f8093932c8fe6ca7936c3d2e52903b1c523de. Use only the train fold for
supervision. Discard two training rows with lowercased, trimmed text
matching test requests. Use ten examples per intent, seeds 42–46.
The Qwen instruction refers to a user request instead of banking.
No new label descriptions or parameter search.

Compare calibrated direct kernel ridge and the same model with a
local residual correction. Include a matched local vote using the
same neighborhood weights and a one-unit prior at the base probability.
The support residuals use predictions made without each support fold.
Report the mean accuracy difference and a 95% paired interval over
150 intents for the 4,500 in-scope requests. Require a positive lower
bound against both controls on both encoders for a transfer win.
Also measure log loss and AUROC for separating 1,000 out-of-scope
requests from in-scope using maximum class probability. An AUROC loss
larger than 0.01 is a deployment warning. This is a benchmark of
crowdsourced examples. It has no operational chronology.
