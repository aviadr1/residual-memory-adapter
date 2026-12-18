"""Build executive academic PDF of honest research proposals for Ofer Zivan via headless Chrome."""

from __future__ import annotations

import base64
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
FIG_REG = HERE / "fig_regression_evidence.png"
FIG_T1 = REPO / "benchmarks" / "foundation" / "scrutiny" / "fig_threat1_killtest.png"
OUT_HTML = HERE / "_proposal_ofer_zivan.html"
OUT_PDF = HERE / "Research_Proposals_Ofer_Zivan.pdf"

CHROME_PATHS = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def img_data_uri(p: Path) -> str:
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def main() -> None:
    reg_uri = img_data_uri(FIG_REG)
    t1_uri = img_data_uri(FIG_T1)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Honest Research Proposals — Prepared for Ofer Zivan</title>
<style>
  @page {{
    size: A4;
    margin: 13mm 14mm 14mm 14mm;
    @bottom-left {{
      content: "Research Collaboration Proposals — Prepared for Ofer Zivan (Post-Audit State)";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.4pt;
      color: #64748B;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.4pt;
      color: #64748B;
    }}
  }}
  @page :first {{
    margin-top: 11mm;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Arial, sans-serif;
    font-size: 8.85pt;
    line-height: 1.40;
    color: #1E293B;
    margin: 0;
    padding: 0;
  }}
  .banner {{
    border-top: 4.5px solid #0F172A;
    border-bottom: 1px solid #CBD5E1;
    padding: 8px 0 10px 0;
    margin-bottom: 11px;
  }}
  .kicker {{
    font-size: 7.8pt;
    text-transform: uppercase;
    letter-spacing: 1.1px;
    color: #0F766E;
    font-weight: 700;
    margin-bottom: 3px;
  }}
  h1 {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 16.8pt;
    line-height: 1.2;
    color: #0F172A;
    margin: 0 0 6px 0;
    font-weight: 700;
  }}
  .meta-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 8.1pt;
    color: #475569;
  }}
  .meta-row strong {{
    color: #0F172A;
  }}
  h2 {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 12pt;
    color: #0F172A;
    border-bottom: 1.5px solid #E2E8F0;
    padding-bottom: 2.5px;
    margin: 12px 0 6px 0;
    break-after: avoid;
  }}
  h3 {{
    font-size: 9.8pt;
    color: #0F766E;
    margin: 8px 0 3px 0;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 6px 0;
  }}
  ul, ol {{
    margin: 3px 0 6px 0;
    padding-left: 17px;
  }}
  li {{
    margin-bottom: 2.8px;
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 9px;
    margin: 7px 0 9px 0;
    break-inside: avoid;
  }}
  .card {{
    border: 1px solid #CBD5E1;
    border-radius: 5px;
    padding: 8px 10px;
    background: #F8FAFC;
  }}
  .card-red {{
    border-left: 4px solid #DC2626;
    background: #FEF2F2;
    border-color: #FECACA;
    border-left-color: #DC2626;
  }}
  .card-teal {{
    border-left: 4px solid #0F766E;
    background: #F0FDFA;
    border-color: #99F6E4;
    border-left-color: #0F766E;
  }}
  .card-title {{
    font-size: 8.2pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    margin-bottom: 4px;
  }}
  .card-red .card-title {{ color: #991B1B; }}
  .card-teal .card-title {{ color: #115E59; }}
  .proposal-box {{
    border: 1px solid #CBD5E1;
    border-left: 4.5px solid #0F172A;
    border-radius: 5px;
    padding: 7.5px 10px;
    margin: 6px 0 8px 0;
    background: #FFFFFF;
    break-inside: avoid;
  }}
  .proposal-box.p1 {{ border-left-color: #0F766E; }}
  .proposal-box.p2 {{ border-left-color: #2563EB; }}
  .proposal-box.p3 {{ border-left-color: #7C3AED; }}
  .prop-header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    margin-bottom: 3px;
  }}
  .prop-tag {{
    font-size: 7.4pt;
    font-weight: 700;
    padding: 1.5px 6.5px;
    border-radius: 3px;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    white-space: nowrap;
  }}
  .p1 .prop-tag {{ background: #CCFBF1; color: #115E59; }}
  .p2 .prop-tag {{ background: #DBEAFE; color: #1E40AF; }}
  .p3 .prop-tag {{ background: #EDE9FE; color: #5B21B6; }}
  .prop-title {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 10.3pt;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 4px 0;
  }}
  .gate-box {{
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 3.5px solid #D97706;
    border-radius: 4px;
    padding: 4.5px 8px;
    margin-top: 4px;
    font-size: 8.1pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0 7px 0;
    font-size: 7.6pt;
    break-inside: avoid;
  }}
  th {{
    background: #0F172A;
    color: #FFFFFF;
    font-weight: 600;
    text-align: left;
    padding: 4px 5px;
    border: 1px solid #0F172A;
  }}
  td {{
    padding: 3.1px 5px;
    border: 1px solid #CBD5E1;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{
    background: #F8FAFC;
  }}
  tr.neg-row td {{
    background: #FEF2F2;
    color: #7F1D1D;
  }}
  .num {{
    text-align: right;
    font-family: Consolas, "Courier New", monospace;
    white-space: nowrap;
  }}
  .win {{
    color: #0F766E;
    font-weight: 700;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 7.9pt;
    background: #F1F5F9;
    padding: 0.5px 3px;
    border-radius: 2.5px;
    color: #0F172A;
  }}
  .fig-wrap {{
    margin: 6px 0 8px 0;
    text-align: center;
    break-inside: avoid;
  }}
  .fig-wrap img {{
    width: 100%;
    height: auto;
    border: 1px solid #E2E8F0;
    border-radius: 4px;
  }}
  .fig-cap {{
    font-size: 7.6pt;
    color: #475569;
    text-align: left;
    margin-top: 3px;
    line-height: 1.32;
  }}
  .page-break {{
    page-break-before: always;
    break-before: page;
  }}
  .formula {{
    font-family: Georgia, "Times New Roman", serif;
    font-style: italic;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 4px;
    padding: 4.5px 9px;
    text-align: center;
    margin: 4px 0 6px 0;
    font-size: 9.2pt;
  }}
  .next-box {{
    background: #F0F9FF;
    border: 1px solid #BAE6FD;
    border-left: 4px solid #0284C7;
    border-radius: 5px;
    padding: 8px 11px;
    margin-top: 8px;
    break-inside: avoid;
  }}
</style>
</head>
<body>

<div class="banner">
  <div class="kicker">Research Collaboration Proposals — Post-Audit Empirical Synthesis</div>
  <h1>Online Adaptation of Frozen Models Under Temporal Drift:<br/>Honest Research Proposals for Collaboration</h1>
  <div class="meta-row">
    <span><strong>Prepared for:</strong> Ofer Zivan (Time-Series Regression)</span>
    <span><strong>Date:</strong> December 6, 2026</span>
    <span><strong>Codebase State:</strong> Post-Audit (PR #29 Independent Review + PR #30 Threat 1 Kill-Test)</span>
  </div>
</div>

<h2>1. Why We Are Sharing the Unvarnished Record First</h2>
<p>
  Before proposing a joint paper, we want to put the exact, unfiltered empirical state on the table — including every claim that broke under scrutiny. Our repository (<code>residual-memory-adapter</code>) just completed a strict independent technical audit (PR #29) and a follow-up missing-baseline kill-test (PR #30). That process <strong>retired several of our original headlines</strong>, but surfaced <strong>one durable positive signal directly in time-series regression</strong> alongside two honest empirical/ML paper directions.
</p>

<div class="grid-2">
  <div class="card card-red">
    <div class="card-title">What Failed or Was Retracted (Zero Spin)</div>
    <ul>
      <li><strong>Tabular classification headline:</strong> ~70% of our gain over frozen LightGBM is 2-parameter online Platt recalibration; plain kNN recovers most of the rest; UCI Covertype is a file-ordering artifact.</li>
      <li><strong>Held-out sensor &amp; market regressions:</strong> Same-information online Ridge <em>beat</em> our adapter on <strong>Beijing PM2.5</strong> and <strong>ETT</strong> outages; a training-period constant beat adaptation on <strong>8/8 market-direction streams</strong>; default lag tempering blew up <strong>17&times;</strong> on rare-event fraud.</li>
      <li><strong>11-expert neural adapter (<code>U-RMA</code>):</strong> Once a missing-slope bug in an earlier ablation was fixed, a <strong>15-line calibrated linear head</strong> (<code>a&middot;m0 + W&middot;phi + b</code>) beat <code>U-RMA</code> on target NLL on <strong>6/6 streams</strong> (95% CIs excluding zero).</li>
      <li><strong>Retired framings:</strong> "Universal dominance", "Decision-Axis Collapse Law", TabPFN-specific paper, and early-stopping routing (where <code>NoEarlyStop</code> won).</li>
    </ul>
  </div>
  <div class="card card-teal">
    <div class="card-title">What Survived Independent Audit</div>
    <ul>
      <li><strong>Time-series &amp; tabular regression (strongest result):</strong> In the independent reviewer's fresh runs, local tree-leaf residual memory beat <strong>all-data retraining + online recalibration</strong> on <strong>7/7 streams</strong> (median <strong>-3.7%</strong> RMSE; <strong>-7.5% to -15.4%</strong> on hourly/spatiotemporal series) — and survived a lagged-feature &amp; Ridge check on Bike Sharing under 1-week label delay.</li>
      <li><strong>Cross-paradigm recalibration confound:</strong> Across both tabular GBDTs and frozen LLMs, <strong>70%–90%+</strong> of reported gains vanish once baselines receive fair 2-parameter online recalibration — leaving a clean, publishable diagnostic boundary.</li>
      <li><strong>Black-box LLM sidecar + forgetting paradox:</strong> A 15-line sidecar using only black-box LLM logits + a 33M external embedder beats recalibrated <code>RAG-ICL</code> on <strong>3/3 Qwen2.5-3B streams</strong>, matches white-box <code>cls768</code> on FinBERT, yet forgets <strong>-9.5 pp</strong> cross-style unless locally gated.</li>
    </ul>
  </div>
</div>

<h2>2. Verified Empirical Baseline</h2>
<p>
  Every number below comes directly from committed, deterministic scripts verified in PR #29 (<code>review/peer-review-tabular.md</code>) and PR #30 (<code>benchmarks/foundation/scrutiny/THREAT1_KILLTEST_REPORT.md</code>).
</p>

<div class="fig-wrap">
  <img src="{reg_uri}" alt="Verified Time-Series and Tabular Regression Evidence" />
  <div class="fig-cap">
    <strong>Figure 1 (Verified Regression Evidence, PR #29):</strong> Left: RMSE reduction across all 7 development regression streams vs. recalibrated frozen GBDT (median -4.9%) and vs. the best non-adapter including all-data periodic retraining + online recalibration (median -3.7%). Right: Independent reviewer's lagged-feature check on Bike Sharing under 1-week label delay — lagged Ridge scores 67.1 RMSE vs. Frozen+Adapter 58.3 and Retrain+Adapter 54.4. <em>Honest caveats: single-seed development streams, 1-hour delay untested, and held-out Beijing PM2.5 / ETT sensor outages lost to online Ridge.</em>
  </div>
</div>

<table>
  <thead>
    <tr>
      <th style="width:21%;">Regression Stream</th>
      <th class="num" style="width:9%;">Froz+Rec</th>
      <th class="num" style="width:9%;">Froz+Adp</th>
      <th class="num" style="width:9%;">Retr+Rec</th>
      <th class="num" style="width:9%;">Retr+Adp</th>
      <th class="num" style="width:12%;">Best vs. Non-Adp</th>
      <th style="width:31%;">Audit Status / Missing Check</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>UK Air Quality (hourly, multi-stn)</td>
      <td class="num">7.320</td><td class="num">6.165</td><td class="num">7.289</td><td class="num">6.388</td>
      <td class="num win">-15.4%</td><td>Dev stream, 1 seed; needs per-station AR lags</td>
    </tr>
    <tr>
      <td>Toulouse Bikes (spatiotemporal)</td>
      <td class="num">5.927</td><td class="num">5.378</td><td class="num">6.479</td><td class="num">5.463</td>
      <td class="num win">-9.3%</td><td>Dev stream, 1 seed; needs per-station AR lags</td>
    </tr>
    <tr>
      <td>Bike Sharing (hourly, 1-wk delay)</td>
      <td class="num">64.17</td><td class="num">58.31</td><td class="num">58.79</td><td class="num">54.40</td>
      <td class="num win">-7.5%</td><td>Beat lagged Ridge (67.09); 1-hr delay untested</td>
    </tr>
    <tr>
      <td>NYC Taxis (temporal)</td>
      <td class="num">4.627</td><td class="num">4.401</td><td class="num">4.452</td><td class="num">4.286</td>
      <td class="num win">-3.7%</td><td>Dev stream, 1 seed; no bootstrap CIs yet</td>
    </tr>
    <tr>
      <td>Elevators (shuffled control)</td>
      <td class="num">2.549</td><td class="num">2.454</td><td class="num">2.286</td><td class="num">2.253</td>
      <td class="num">-1.5%</td><td>Stationary control (extra labeled rows, no drift)</td>
    </tr>
    <tr>
      <td>King County Houses</td>
      <td class="num">133.49</td><td class="num">130.96</td><td class="num">126.87</td><td class="num">125.11</td>
      <td class="num">-1.4%</td><td>Small; seed variance (1.9%) &approx; gain</td>
    </tr>
    <tr>
      <td>Online News Popularity</td>
      <td class="num">0.8942</td><td class="num">0.8846</td><td class="num">0.8828</td><td class="num">0.8778</td>
      <td class="num">-0.6%</td><td>Negligible practical margin</td>
    </tr>
    <tr class="neg-row">
      <td><strong>Held-Out Negative:</strong> PM2.5 &amp; ETT</td>
      <td class="num" colspan="4">Same-information online Ridge beat peer-sensor adapter on both</td>
      <td class="num"><strong>Negative</strong></td><td>Only held-out regression audit run so far</td>
    </tr>
    <tr class="neg-row">
      <td><strong>Held-Out Negative:</strong> 8 Markets</td>
      <td class="num" colspan="4">Training-period constant beat adaptation on 8/8 instruments</td>
      <td class="num"><strong>Negative</strong></td><td>Finance volatility still lacks HAR / EWMA</td>
    </tr>
  </tbody>
</table>

<div class="fig-wrap" style="margin-top:10px;">
  <img src="{t1_uri}" alt="Gauntlet 3 Threat 1 Kill-Test Summary" />
  <div class="fig-cap">
    <strong>Figure 2 (Gauntlet 3 Threat 1 Kill-Test, PR #30 — 6 Streams, Paired Block-Bootstrap 95% CIs):</strong> Left: 15-line <code>CalLin_m0phi_CausalSel</code> statistically significantly beats 11-expert <code>U_RMA_Default</code> on target NLL on 6/6 streams (retracting Spike B2), while both beat recalibrated <code>RAG-ICL</code> and <code>Blend(Recal+kNN)</code>. Right: FinBERT+BGE-33M adaptation vs. formal-news retention frontier — global <code>CalLin</code> drops -9.5 pp (matching Online LoRA), while localized <code>U-RMA</code> preserves 89.8% retention and strictly dominates matched-regularization <code>CalLin_hl400_l2_2</code>. <em>Caveat: zero real chronological text streams tested yet.</em>
  </div>
</div>

<h2>3. Three Honest Research Proposals</h2>

<div class="proposal-box p1">
  <div class="prop-header">
    <span class="prop-tag">Proposal 1 &middot; Direct Fit for Time-Series Regression (10/10)</span>
    <span style="font-size:8pt; color:#475569;"><strong>Target:</strong> TMLR / Int. J. Forecasting / JMLR</span>
  </div>
  <div class="prop-title">When Does Local Residual Memory Beat Online Recalibration and Autoregressive Ridge for Frozen Time-Series Regressors?</div>
  <p>
    <strong>The Core Scientific Puzzle:</strong> Why did nonparametric tree-leaf residual memory beat all-data recalibrated retraining by <strong>-7.5% to -15.4%</strong> on UK Air Quality, Toulouse Bikes, and Bike Sharing (and beat lagged Ridge <code>67.09 &rarr; 58.31 / 54.40</code> under 1-week label delay), yet <strong>lose to online Ridge on Beijing PM2.5 and ETT</strong>? Solving this cleanly requires real time-series regression rigor rather than generic ML benchmarking.
  </p>
  <p><strong>Three Falsifiable Hypotheses to Test:</strong></p>
  <ul>
    <li><strong>H1 (Label-Delay vs. Autocorrelation Horizon):</strong> When label delay &tau; is short (1 hour) and cross-sensor signals are linearly coupled (PM2.5, ETT), AR lags + online Ridge / RLS / Kalman state-space residual filters win. When &tau; exceeds the fast AR decay horizon (e.g., 1-week settlement on Bike Sharing), linear lags decay while covariate-conditioned local residuals (<em>x</em> &rarr; <em>r&#770;<sub>t</sub>(x)</em> in leaf space) still capture nonlinear regime bias (rush-hour, station, or weather interactions).</li>
    <li><strong>H2 (Additive Level/Scale Drift vs. Interaction Drift):</strong> Pure mean/variance drift is solved by 2-parameter online affine recalibration (<em>a<sub>t</sub> y&#770;<sub>0</sub> + b<sub>t</sub></em>). Local residual correction helps specifically when drift creates non-additive covariate-by-error interactions.</li>
    <li><strong>H3 (Minimal 3-Expert Model):</strong> Per-expert logs show a single residual expert matches or beats our 12-expert bank on 4/7 streams. Test a minimal 3-expert design (Frozen + Affine Recalibrator + 1 Local Residual Expert, paired with <code>BinaryLossBudget</code> / safe lag anchoring) to eliminate rare-event instability and simplify theory.</li>
  </ul>
  <p><strong>Experimental Design (Zero Development Leakage):</strong></p>
  <ul>
    <li><strong>Untouched real-timestamp benchmarks:</strong> 8+ real industrial timestamped regression datasets from <strong>TabReD</strong> (never used in development) + multi-station series (UK Air Quality, Toulouse, Bike Sharing, PM2.5, ETT) + financial volatility (FRED spreads).</li>
    <li><strong>Proper time-series comparators:</strong> Causally tuned online affine recalibration; all-data retraining + recalibration; <strong>per-station lagged/AR GBDT</strong>; <strong>online Ridge / RLS / Kalman residual filter</strong>; <strong>HAR &amp; EWMA</strong> (volatility); <strong>Local Linear Forests</strong> &amp; MoDeVa leaf-kernel — across explicit <strong>label-delay sweeps (&tau; &isin; {{1h, 24h, 168h}})</strong>.</li>
    <li><strong>Autocorrelation-valid inference:</strong> Stationary/moving block-bootstrap 95% CIs (block length chosen from empirical residual ACF), Diebold-Mariano tests per stream, and cross-stream Wilcoxon/sign tests (counting each dataset once).</li>
  </ul>
  <div class="gate-box">
    <strong>Honest Go / Pivot Gate:</strong> <em>Confirm as strong method + boundary paper</em> if local residual correction delivers median &ge;3% RMSE gain (block-bootstrap CIs excluding zero) over retrained + recalibrated + lagged/Ridge on untouched TabReD / delayed temporal streams and H1 predicts where Ridge vs. local residuals win. <em>Pivot cleanly to Proposal 2</em> if lagged AR/Ridge or recalibration explains the held-out gains — zero wasted effort.
  </div>
</div>

<div class="proposal-box p2">
  <div class="prop-header">
    <span class="prop-tag">Proposal 2 &middot; Highest Acceptance Probability Today (~65%–75%)</span>
    <span style="font-size:8pt; color:#475569;"><strong>Target:</strong> TMLR / DMLR</span>
  </div>
  <div class="prop-title">How Much of Online Adaptation for Frozen Models Is Just 2-Parameter Recalibration — and Where Does It Fail?</div>
  <p>
    <strong>Core Thesis:</strong> Explicitly recommended by the PR #29 independent audit — and strengthened dramatically by PR #30's Gauntlet 3. Across <em>both</em> tabular GBDTs and frozen LLMs, complex online adapters routinely look impressive because baselines (<code>River</code>, <code>CapyMOA</code>, bare <code>RAG-ICL</code>, uncalibrated zero-shot LLMs, unit-slope Ridge) lack an online 2-parameter recalibration layer (Gupta &amp; Ramdas, ICML 2023):
  </p>
  <ul>
    <li><strong>Tabular classification:</strong> ~70% of headline gains over frozen LightGBM is 2-parameter online Platt recalibration; plain sliding-window kNN (<code>SAM-kNN</code>) gets most of the rest; UCI Covertype is largely a file-ordering autocorrelation artifact.</li>
    <li><strong>Frozen LLMs (<code>Qwen2.5-3B</code>):</strong> &gt;90% of raw NLL gain (<code>2.84 &rarr; 0.223</code>) is 2-parameter recalibration; fixing a single frozen slope (<code>1.0&middot;m0 &rarr; a&middot;m0</code>) flipped a 5/5 linear-head loss into a <strong>6/6 win</strong> over an 11-expert kernel adapter.</li>
    <li><strong>Verified positive exceptions + honest negative results:</strong> Maps exactly where recalibration fails (localized time-series regression residuals from Proposal 1, black-box <code>m0 + phi_ext</code> synergy over recalibrated <code>RAG-ICL</code>, and cross-style source retention) beside verified negative results (fraud lag-tempering blowup, Beijing PM2.5/ETT Ridge loss, 8/8 market direction null, early-label acquisition).</li>
  </ul>
  <div class="gate-box">
    <strong>Why This Is Bulletproof:</strong> Modeled on high-impact empirical audit papers (Hammoud et al. / Ghunaim et al., CVPR 2023). Structurally immune to negative outcomes: whether untouched TabReD and WildTime favor recalibration, lagged Ridge, or local residuals, reporting the exact boundary with autocorrelation-valid CIs is the paper's core contribution. Needs ~3–4 weeks (TabReD runner + 1–2 WildTime streams).
  </div>
</div>

<div class="proposal-box p3">
  <div class="prop-header">
    <span class="prop-tag">Proposal 3 &middot; Highest Main-Track Ceiling (Gated by 48h Kill-Test)</span>
    <span style="font-size:8pt; color:#475569;"><strong>Target:</strong> COLM / EMNLP / ICML / NeurIPS</span>
  </div>
  <div class="prop-title">Density-Gated Black-Box Linear Sidecars vs. Recalibrated RAG-ICL and Online LoRA Under Real Chronological Drift</div>
  <p>
    <strong>Why This Is Still Unpublished (Even After RanPAC, RAIL, F-OAL, DuoCL):</strong> Gauntlet 3 (PR #30, Figure 2 above) surfaced two findings that white-box vision linear-probe papers do not cover:
  </p>
  <ul>
    <li><strong>True Black-Box Sidecar (<code>m0</code> logprobs only + 33M external <code>BGE-33M</code>):</strong> Without reading target hidden states or backpropagating, a 15-line calibrated linear sidecar beat recalibrated <code>RAG-ICL</code> on <strong>3/3 Qwen2.5-3B streams</strong> (-0.021 to -0.043 NLL; +8.8 to +10.3 AUROC pts on CivilComments; +11.25 pp Auditor accuracy on FinTwit) and matched white-box internal <code>cls768</code> on FinBERT (<code>0.4897</code> vs <code>0.4904</code> NLL), outperforming white-box Online LoRA (<code>0.5388</code>).</li>
    <li><strong>The Frozen-Adapter Forgetting Paradox &amp; 1-Line Fix:</strong> Contrary to common belief, freezing the backbone does <em>not</em> prevent forgetting: global <code>CalLin</code> lost <strong>-9.5 pp</strong> on FinBERT formal news (<code>89.3% &rarr; 79.8%</code>, nearly matching Online LoRA <code>78.3%</code>), whereas localized kernel support (<code>U-RMA</code>) held <strong>89.8%–90.6%</strong>. This motivates a 1-line unsupervised <strong>density-gated linear sidecar</strong>:</li>
  </ul>
  <div class="formula">
    z(x) = a &middot; m<sub>0</sub>(x) + g(&phi;<sub>ext</sub>(x)) &middot; (W &phi;<sub>ext</sub>(x) + b), &nbsp;&nbsp; where g(&phi;) &rarr; 0 outside adaptation memory support
  </div>
  <p>
    If this 1-line gate hits <em>both</em> ~0.490 FinTwit NLL and ~90% Auditor retention with true <em>O(W)</em> stateless unlearning and &lt;1 ms/query CPU cost, it strictly dominates <code>CalLin</code>, <code>U-RMA</code>, <code>RAG_ICL_Recal</code>, and <code>Online LoRA</code> simultaneously.
  </p>
  <div class="gate-box">
    <strong>Mandatory 48-Hour Kill-Test BEFORE Committing:</strong> (1) Half-day test of density-gated <code>CalLin</code> on FinBERT retention Pareto. (2) 1–2 untouched real-timestamped streams (<code>WildTime</code> HuffPost/arXiv or <code>JailbreaksOverTime</code>) across <strong>both Qwen2.5-3B and Qwen2.5-7B/14B</strong> under delayed labels. If <code>RAG_ICL_Recal</code> catches up at 7B–14B or weekly refit wins under real temporal drift, fold those findings cleanly into <strong>Proposal 2</strong>.
  </div>
</div>

<h2>4. Side-by-Side Comparison &amp; Proposed Collaboration Split</h2>

<table>
  <thead>
    <tr>
      <th style="width:16%;">Dimension</th>
      <th style="width:28%;">Proposal 1: Time-Series Residual Regressors</th>
      <th style="width:28%;">Proposal 2: Recalibration Diagnostic Audit</th>
      <th style="width:28%;">Proposal 3: Black-Box Gated LLM Sidecars</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Time-Series Fit</strong></td>
      <td><strong>Direct bullseye (10/10)</strong></td>
      <td><strong>Strong (8/10)</strong> — TS is core half</td>
      <td>Moderate (5/10) — drift inference</td>
    </tr>
    <tr>
      <td><strong>Target Venue</strong></td>
      <td>TMLR / Int. J. Forecasting / JMLR</td>
      <td>TMLR / DMLR</td>
      <td>COLM / EMNLP / ICML / NeurIPS</td>
    </tr>
    <tr>
      <td><strong>Honest Odds</strong></td>
      <td><strong>55%–70%</strong> (if TabReD + lags hold)</td>
      <td><strong>65%–75%</strong> (immune to nulls)</td>
      <td><strong>35%–50%</strong> (if 48h gate passes)</td>
    </tr>
    <tr>
      <td><strong>Timeline</strong></td>
      <td>3–5 weeks</td>
      <td>3–4 weeks</td>
      <td>4–6 weeks (post 48h kill-test)</td>
    </tr>
    <tr>
      <td><strong>Main Risk</strong></td>
      <td>AR lags / Ridge explain TabReD gains</td>
      <td>Modest ceiling (audit vs. new method)</td>
      <td>7B–14B ICL or weekly refit closes gap</td>
    </tr>
    <tr>
      <td><strong>Ofer's Lead Role</strong></td>
      <td>Delay/AR regime theory (H1–H2), state-space/Kalman/HAR/lag baselines, ACF block-bootstrap &amp; DM tests</td>
      <td>Statistical methodology, TabReD temporal regression design, rigorous negative-result diagnosis</td>
      <td>Temporal drift evaluation design, delay modeling, uncertainty quantification</td>
    </tr>
    <tr>
      <td><strong>Ready Today</strong></td>
      <td>Deterministic Python pkg, 7 regression runners, PR #29 review scripts, Lean-proved loss budget</td>
      <td>Complete audited tabular + LLM codebases, 7 regression &amp; 6 LLM streams verified</td>
      <td>Full RTX 3090 GPU harness (Qwen, FinBERT, LoRA, RAG-ICL), Gauntlet 3 + 95% CI code</td>
    </tr>
  </tbody>
</table>

<div class="next-box">
  <strong>Suggested Next Step (Low-Commitment 72-Hour Start):</strong>
  <ol style="margin-bottom:0;">
    <li><strong>Choose the anchor track:</strong> Decide whether you are most interested in co-leading <strong>Proposal 1</strong> (time-series regression &amp; delay/AR regime theory on TabReD + spatiotemporal series) or <strong>Proposal 2</strong> (the broader TMLR diagnostic audit that cleanly absorbs Proposal 1 either way).</li>
    <li><strong>Co-design the TabReD + delay-sweep protocol before running:</strong> Freeze the dataset list, per-station AR/Ridge/Kalman/HAR baselines, delay grid (&tau; &isin; {{1h, 24h, 168h}}), and ACF block-bootstrap rules upfront so there is zero post-hoc peeking.</li>
    <li><strong>Parallel 48h GPU check (on our side):</strong> Run the density-gate + <code>WildTime</code> / <code>Qwen-7B</code> kill-test for Proposal 3 so we know with hard data whether it stays live or rolls into Proposal 2.</li>
  </ol>
</div>

</body>
</html>
"""

    OUT_HTML.write_text(html, encoding="utf-8")

    chrome = next((p for p in CHROME_PATHS if p.exists()), None)
    if chrome is None:
        raise FileNotFoundError("Neither Chrome nor Edge found for headless PDF rendering.")

    cmd = [
        str(chrome),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        OUT_HTML.as_uri(),
    ]
    subprocess.run(cmd, check=True)
    OUT_HTML.unlink(missing_ok=True)
    print(f"Generated PDF: {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
