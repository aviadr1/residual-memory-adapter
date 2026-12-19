"""Study 4: Frozen UniversalAdapter on HWU64 Multi-Domain Intent Routing.

Unseen 64-intent virtual-assistant dataset (60 in-scope intents + 1 held-out
4-intent OOD domain), evaluated on frozen Qwen3-Embedding-0.6B and
BGE-small-en-v1.5 across 5 random 10-shot draws. Uses UniversalAdapter(task='multiclass')
with exact frozen defaults (commit 7f4ce53) and zero tuning.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))
from residual_memory_adapter import UniversalAdapter  # noqa: E402

HERE = Path(__file__).resolve().parent
SEEDS = (0, 1, 2, 3, 4)
MODELS = ("qwen", "bge")


def load_hwu64(cache: Path):
    csv_path = cache / "hwu64.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")
    df = pd.read_csv(csv_path, sep=";", encoding="utf-8-sig")
    df["text"] = df["answer"].fillna("").astype(str).str.strip()
    df["label"] = df["scenario"].astype(str).str.strip() + ":" + df["intent"].astype(str).str.strip()
    df = df[df["text"] != ""].copy()
    # Deduplicate by normalized text (keep first deterministic occurrence)
    df["norm"] = df["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    df = df.drop_duplicates(subset=["norm"], keep="first").reset_index(drop=True)

    # Keep classes with >= 30 examples so every class supports 10-shot pool + test cleanly
    counts = df["label"].value_counts()
    valid_labels = sorted(counts[counts >= 30].index.tolist())
    df = df[df["label"].isin(valid_labels)].reset_index(drop=True)

    # Hold out 1 entire domain with 4 intents as OOD test queries (deterministic: first scenario with 4 intents)
    scen_intents = df.groupby("scenario")["label"].nunique()
    ood_candidates = sorted(scen_intents[scen_intents == 4].index.tolist())
    ood_scenario = ood_candidates[0] if ood_candidates else sorted(df["scenario"].unique())[0]

    ood_df = df[df["scenario"] == ood_scenario].reset_index(drop=True)
    in_df = df[df["scenario"] != ood_scenario].reset_index(drop=True)
    in_labels = sorted(in_df["label"].unique().tolist())

    # Deterministic stratified 70/30 pool/test split per intent (seed 42)
    rng = np.random.default_rng(42)
    pool_idx, test_idx = [], []
    for lbl in in_labels:
        rows = np.flatnonzero(in_df["label"].to_numpy() == lbl)
        perm = rng.permutation(rows)
        cut = int(round(0.7 * len(perm)))
        pool_idx.extend(perm[:cut].tolist())
        test_idx.extend(perm[cut:].tolist())

    pool_df = in_df.iloc[sorted(pool_idx)].reset_index(drop=True)
    test_df = in_df.iloc[sorted(test_idx)].reset_index(drop=True)
    return in_labels, ood_scenario, pool_df, test_df, ood_df


def encode_hwu64(cache: Path, key: str, texts: list[str]) -> tuple[np.ndarray, float]:
    out = cache / f"hwu64-{key}.npz"
    if out.exists():
        with np.load(out) as d:
            return d["features"].astype(np.float64), float(d["seconds"])

    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    intent_cache = Path(os.environ.get("TEMP", "/tmp")) / "rma-intents" / key
    hf_map = {"qwen": "Qwen/Qwen3-Embedding-0.6B", "bge": "BAAI/bge-small-en-v1.5"}
    model_path = str(intent_cache) if intent_cache.exists() else hf_map[key]

    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left" if key == "qwen" else "right")
    model = AutoModel.from_pretrained(model_path, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

    inputs_text = [f"Instruct: Identify the user request intent.\nQuery: {t}" for t in texts] if key == "qwen" else texts
    t0 = perf_counter()
    parts = []
    with torch.inference_mode():
        for i in range(0, len(inputs_text), 64):
            batch = tok(inputs_text[i : i + 64], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            hidden = model(**batch).last_hidden_state
            vec = hidden[:, -1 if key == "qwen" else 0].float()
            parts.append(torch.nn.functional.normalize(vec, dim=-1).cpu().numpy())
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = perf_counter() - t0
    feats = np.concatenate(parts).astype(np.float32)
    np.savez_compressed(out, features=feats, seconds=elapsed)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return feats.astype(np.float64), elapsed


def fit_scale(scores: np.ndarray, labels: np.ndarray) -> float:
    rows = np.arange(len(labels))
    def loss(a: float) -> float:
        return float(np.mean(logsumexp(a * scores, axis=1) - a * scores[rows, labels]))
    return float(minimize_scalar(loss, bounds=(0.1, 100.0), method="bounded").x)


def kernel_mat(a: np.ndarray, b: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    return np.exp(gamma * (a @ b.T - 1.0))


def kernel_ridge_fit(x: np.ndarray, y_oh: np.ndarray, lam: float = 0.05) -> np.ndarray:
    K = kernel_mat(x, x)
    K.flat[:: len(K) + 1] += lam
    return np.linalg.solve(K, y_oh)


def evaluate_encoder(cache: Path, key: str, in_labels: list[str], pool_df: pd.DataFrame, test_df: pd.DataFrame, ood_df: pd.DataFrame):
    all_texts = pool_df["text"].tolist() + test_df["text"].tolist() + ood_df["text"].tolist()
    feats, enc_sec = encode_hwu64(cache, key, all_texts)
    n_pool, n_test = len(pool_df), len(test_df)
    x_pool = feats[:n_pool]
    x_test = feats[n_pool : n_pool + n_test]
    x_ood = feats[n_pool + n_test :]

    lbl_to_id = {l: i for i, l in enumerate(in_labels)}
    y_pool = np.asarray([lbl_to_id[l] for l in pool_df["label"]], dtype=np.int64)
    y_test = np.asarray([lbl_to_id[l] for l in test_df["label"]], dtype=np.int64)
    n_classes = len(in_labels)

    records = []
    timings = []
    sample_weights = {}

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        sup_idx = []
        for c in range(n_classes):
            c_rows = np.flatnonzero(y_pool == c)
            sup_idx.append(rng.choice(c_rows, size=10, replace=False))
        sup_idx = np.concatenate(sup_idx)
        x_tr = x_pool[sup_idx]
        y_tr = y_pool[sup_idx]
        y_oh = np.eye(n_classes)[y_tr]

        # 5-fold stratified OOF for both calibrated Kernel Ridge and calibrated Logistic Regression
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(x_tr, y_tr))

        # --- Arm A: Calibrated Kernel Ridge ---
        t0 = perf_counter()
        kr_oof = np.zeros((len(y_tr), n_classes), dtype=np.float64)
        for tr_i, va_i in folds:
            w_f = kernel_ridge_fit(x_tr[tr_i], y_oh[tr_i])
            kr_oof[va_i] = kernel_mat(x_tr[va_i], x_tr[tr_i]) @ w_f
        a_kr = fit_scale(kr_oof, y_tr)
        kr_w = kernel_ridge_fit(x_tr, y_oh)
        t_kr_fit = perf_counter() - t0
        t0 = perf_counter()
        kr_te_logits = a_kr * (kernel_mat(x_test, x_tr) @ kr_w)
        kr_ood_logits = a_kr * (kernel_mat(x_ood, x_tr) @ kr_w)
        t_kr_pred = perf_counter() - t0

        # UniversalAdapter on calibrated Kernel Ridge
        t0 = perf_counter()
        u_kr = UniversalAdapter(task="multiclass", n_classes=n_classes).fit(a_kr * kr_oof, y_tr, X=x_tr)
        t_ukr_fit = perf_counter() - t0
        t0 = perf_counter()
        p_ukr_te = u_kr.predict_proba(kr_te_logits, X=x_test)
        p_ukr_ood = u_kr.predict_proba(kr_ood_logits, X=x_ood)
        t_ukr_pred = perf_counter() - t0

        # --- Arm B: Calibrated Logistic Regression ---
        t0 = perf_counter()
        lr_oof = np.zeros((len(y_tr), n_classes), dtype=np.float64)
        for tr_i, va_i in folds:
            clf_f = LogisticRegression(C=10.0, max_iter=1000).fit(x_tr[tr_i], y_tr[tr_i])
            lr_oof[va_i] = clf_f.decision_function(x_tr[va_i])
        a_lr = fit_scale(lr_oof, y_tr)
        clf_full = LogisticRegression(C=10.0, max_iter=1000).fit(x_tr, y_tr)
        t_lr_fit = perf_counter() - t0
        t0 = perf_counter()
        lr_te_logits = a_lr * clf_full.decision_function(x_test)
        lr_ood_logits = a_lr * clf_full.decision_function(x_ood)
        t_lr_pred = perf_counter() - t0

        # UniversalAdapter on calibrated Logistic Regression
        t0 = perf_counter()
        u_lr = UniversalAdapter(task="multiclass", n_classes=n_classes).fit(a_lr * lr_oof, y_tr, X=x_tr)
        t_ulr_fit = perf_counter() - t0
        t0 = perf_counter()
        p_ulr_te = u_lr.predict_proba(lr_te_logits, X=x_test)
        p_ulr_ood = u_lr.predict_proba(lr_ood_logits, X=x_ood)
        t_ulr_pred = perf_counter() - t0

        if seed == 0:
            sample_weights = {
                "kernel_plus_universal": u_kr.channel_weights(),
                "logistic_plus_universal": u_lr.channel_weights(),
            }

        p_kr_te, p_kr_ood = softmax(kr_te_logits, axis=1), softmax(kr_ood_logits, axis=1)
        p_lr_te, p_lr_ood = softmax(lr_te_logits, axis=1), softmax(lr_ood_logits, axis=1)

        # Measure OOD vs in-scope mean max-prob shift
        shift_in_kr = float(np.mean(np.abs(p_ukr_te.max(axis=1) - p_kr_te.max(axis=1))))
        shift_ood_kr = float(np.mean(np.abs(p_ukr_ood.max(axis=1) - p_kr_ood.max(axis=1))))
        shift_in_lr = float(np.mean(np.abs(p_ulr_te.max(axis=1) - p_lr_te.max(axis=1))))
        shift_ood_lr = float(np.mean(np.abs(p_ulr_ood.max(axis=1) - p_lr_ood.max(axis=1))))

        timings.append({
            "model": key,
            "seed": seed,
            "encode_gpu_sec": enc_sec,
            "kr_fit": t_kr_fit,
            "kr_pred": t_kr_pred,
            "ukr_fit": t_ukr_fit,
            "ukr_pred": t_ukr_pred,
            "lr_fit": t_lr_fit,
            "lr_pred": t_lr_pred,
            "ulr_fit": t_ulr_fit,
            "ulr_pred": t_ulr_pred,
            "shift_in_kr": shift_in_kr,
            "shift_ood_kr": shift_ood_kr,
            "shift_in_lr": shift_in_lr,
            "shift_ood_lr": shift_ood_lr,
        })

        is_in = np.concatenate([np.ones(len(x_test), dtype=int), np.zeros(len(x_ood), dtype=int)])
        for arm_name, p_te, p_ood in (
            ("kernel_ridge", p_kr_te, p_kr_ood),
            ("kernel_plus_universal", p_ukr_te, p_ukr_ood),
            ("logistic", p_lr_te, p_lr_ood),
            ("logistic_plus_universal", p_ulr_te, p_ulr_ood),
        ):
            auc = float(roc_auc_score(is_in, np.concatenate([p_te.max(axis=1), p_ood.max(axis=1)])))
            hits = (p_te.argmax(axis=1) == y_test)
            nll = -np.log(p_te[np.arange(len(y_test)), y_test].clip(1e-15))
            for c in range(n_classes):
                mask = y_test == c
                records.append({
                    "model": key,
                    "seed": seed,
                    "arm": arm_name,
                    "intent": c,
                    "n": int(mask.sum()),
                    "hits": int(hits[mask].sum()),
                    "nll": float(nll[mask].sum()),
                    "ood_auc": auc,
                })

    return pd.DataFrame(records), pd.DataFrame(timings), sample_weights


def summarize_encoder(frame: pd.DataFrame, timings: pd.DataFrame, n_classes: int) -> dict:
    # Average across seeds per intent, then 10,000 paired class-level bootstrap draws
    rng = np.random.default_rng(42)
    draws = rng.integers(0, n_classes, size=(10_000, n_classes))
    out = {"acc_pct": {}, "nll": {}, "ood_auc": {}, "contrasts": {}}

    per_arm = {}
    for arm, grp in frame.groupby("arm"):
        by_c = grp.groupby("intent", sort=True).mean(numeric_only=True)
        n_c = by_c["n"].to_numpy()
        hits_c = by_c["hits"].to_numpy()
        nll_c = by_c["nll"].to_numpy()
        out["acc_pct"][arm] = float(100.0 * hits_c.sum() / n_c.sum())
        out["nll"][arm] = float(nll_c.sum() / n_c.sum())
        out["ood_auc"][arm] = float(grp["ood_auc"].mean())
        per_arm[arm] = (n_c, hits_c, nll_c)

    for label, cand, ref in (
        ("kernel_plus_u_vs_kernel", "kernel_plus_universal", "kernel_ridge"),
        ("logistic_plus_u_vs_logistic", "logistic_plus_universal", "logistic"),
    ):
        n_c, h_cand, l_cand = per_arm[cand]
        _, h_ref, l_ref = per_arm[ref]
        dh = h_cand - h_ref
        dl = l_ref - l_cand  # positive = lower NLL (better)
        acc_boots = 100.0 * dh[draws].sum(axis=1) / n_c[draws].sum(axis=1)
        nll_boots = dl[draws].sum(axis=1) / n_c[draws].sum(axis=1)
        out["contrasts"][label] = {
            "acc_gain_pp": float(100.0 * dh.sum() / n_c.sum()),
            "acc_ci95_pp": np.quantile(acc_boots, [0.025, 0.975]).tolist(),
            "nll_reduction": float(dl.sum() / n_c.sum()),
            "nll_ci95": np.quantile(nll_boots, [0.025, 0.975]).tolist(),
        }

    out["mean_timings_sec"] = timings.drop(columns=["model", "seed"]).mean(numeric_only=True).to_dict()
    return out


def run_study(cache: Path, out_dir: Path) -> dict:
    in_labels, ood_scenario, pool_df, test_df, ood_df = load_hwu64(cache)
    frames, times = [], []
    summary = {}
    weights = {}
    with threadpool_limits(limits=1):
        for key in MODELS:
            f, t, w = evaluate_encoder(cache, key, in_labels, pool_df, test_df, ood_df)
            frames.append(f)
            times.append(t)
            summary[key] = summarize_encoder(f, t, len(in_labels))
            weights[key] = w

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(out_dir / "study4-hwu64-losses.csv.gz", index=False)
    pd.concat(times, ignore_index=True).to_csv(out_dir / "study4-hwu64-timing.csv", index=False)

    verdict = {
        "qwen_kernel_win": bool(summary["qwen"]["contrasts"]["kernel_plus_u_vs_kernel"]["acc_ci95_pp"][0] > 0.0),
        "bge_kernel_win": bool(summary["bge"]["contrasts"]["kernel_plus_u_vs_kernel"]["acc_ci95_pp"][0] > 0.0),
        "qwen_logistic_win": bool(summary["qwen"]["contrasts"]["logistic_plus_u_vs_logistic"]["acc_ci95_pp"][0] > 0.0),
        "bge_logistic_win": bool(summary["bge"]["contrasts"]["logistic_plus_u_vs_logistic"]["acc_ci95_pp"][0] > 0.0),
        "qwen_nll_improved_both": bool(
            summary["qwen"]["contrasts"]["kernel_plus_u_vs_kernel"]["nll_ci95"][0] > 0.0
            and summary["qwen"]["contrasts"]["logistic_plus_u_vs_logistic"]["nll_ci95"][0] > 0.0
        ),
        "bge_nll_improved_both": bool(
            summary["bge"]["contrasts"]["kernel_plus_u_vs_kernel"]["nll_ci95"][0] > 0.0
            and summary["bge"]["contrasts"]["logistic_plus_u_vs_logistic"]["nll_ci95"][0] > 0.0
        ),
    }

    result = {
        "study": "hwu64_intent_routing",
        "n_in_scope_classes": len(in_labels),
        "ood_heldout_scenario": ood_scenario,
        "n_pool": len(pool_df),
        "n_test_in_scope": len(test_df),
        "n_test_ood": len(ood_df),
        "encoders": summary,
        "learned_weights_seed0": weights,
        "verdict": verdict,
    }
    (out_dir / "study4-hwu64-results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    cache_dir = Path.home() / ".cache" / "rma-universal"
    out_dir = HERE / "results"
    res = run_study(cache_dir, out_dir)
    print(json.dumps({
        "verdict": res["verdict"],
        "encoders": res["encoders"],
        "learned_weights_seed0": res["learned_weights_seed0"],
    }, indent=2))
