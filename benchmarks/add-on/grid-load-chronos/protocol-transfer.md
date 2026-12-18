# Later-month test with the same forecast inputs

Written after viewing the first [grid test](chronos-protocol.md) and
before scoring July through November 2026. Retain the original 12
authorities and score all 153 UTC days. No new base training. Warm
up from September 2025 through June 2026 inclusive. Keep the original
hourly alignment and rolling feedback assumption.

1. Retest the prediction-only correction independently on Chronos-3
   and reported demand forecasts. Retain the original success criteria.
2. Give Chronos-3 the archived operator forecasts as a past and future
   covariate. This assumes the reported forecast for each entire UTC
   block was known at issue time. The archive cannot verify that. Use
   this as a matched-input retrospective test, not an operational claim.
3. Apply the same prediction-only correction to this stronger base.
   Also test the model with a second opinion. First correct the
   operator forecast using its own history. Add disagreement with this
   corrected forecast as a feature of the Chronos-3 residual model.
   The operator correction sees no Chronos forecasts. Both update only
   after issuance. Compare with a simple convex blend whose scalar
   weight minimizes prior squared error with the same 56-block half-life.
4. For the second-opinion method require a positive lower bound versus
   covariate Chronos-3 and positive median gains against both the
   corrected operator and the learned blend. Report all methods even
   on a miss. For this comparison use the same observed hours for every
   method. Use the original joint weekly bootstrap and treat these as
   correlated streams from one source. Report the prediction-only results
   separately on each model's available hours.
