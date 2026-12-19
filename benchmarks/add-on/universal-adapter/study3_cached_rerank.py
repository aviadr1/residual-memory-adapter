"""Study 3 (CPU-only secondary replay): Frozen UniversalAdapter on cached BGE-reranker-v2-m3 features.

The planned GPU SciDocs run was halted after large-batch cross-encoder GPU runs
triggered two host crashes. To evaluate the exact frozen UniversalAdapter(task='binary')
(commit 7f4ce53) on search reranking without touching the GPU, this script runs
on CPU over the already-cached NFCorpus, SciFact, and FiQA feature/margin archives
produced by `search-reranking-sota`. Because these three collections were previously
inspected in `search-reranking-sota`, this is reported explicitly as a secondary
unification check rather than an unseen holdout.
"""

from __future__ import annotations

import csv
import io
import json
import os
import zipfile
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from residual_memory_adapter import UniversalAdapter

HERE = Path(__file__).resolve().parent
DATASETS = ("nfcorpus", "scifact", "fiqa")
TOP_K = 30


def load_qrels(archive_zip: Path, dataset: str, split: str = "test") -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with zipfile.ZipFile(archive_zip) as z:
        with io.TextIOWrapper(z.open(f"{dataset}/qrels/{split}.tsv"), encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                score = int(row["score"])
                if score > 0:
                    qrels[str(row["query-id"])][str(row["corpus-id"])] = score
    return qrels


def ndcg_at_10(scores: np.ndarray, cand_doc_ids: np.ndarray, qids: list[str], qrels: dict[str, dict[str, int]]) -> np.ndarray:
    disc = 1.0 / np.log2(np.arange(2, 12))
    out = np.zeros(len(qids), dtype=np.float64)
    for i, qid in enumerate(qids):
        rel_map = qrels[qid]
        ideal = sorted(rel_map.values(), reverse=True)[:10]
        if not ideal:
            continue
        idcg = float(np.sum(np.asarray(ideal, dtype=np.float64) * disc[: len(ideal)]))
        order = np.argsort(-scores[i], kind="stable")[:10]
        gains = np.asarray([rel_map.get(str(cand_doc_ids[i, j]), 0) for j in order], dtype=np.float64)
        out[i] = float(np.sum(gains * disc[: len(gains)])) / idcg
    return out


def bootstrap_diff(a: np.ndarray, b: np.ndarray, draws: int = 10_000, seed: int = 42) -> dict:
    diff = a - b
    idx = np.random.default_rng(seed).integers(0, len(diff), size=(draws, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean_diff": float(diff.mean()), "ci95": [float(lo), float(hi)]}


def run_dataset(cache_root: Path, ds: str):
    feat_path = cache_root / "features" / f"{ds}.npz"
    marg_path = cache_root / "features" / f"{ds}.margins.npz"
    zip_path = cache_root / "archives" / f"{ds}.zip"

    with np.load(feat_path, allow_pickle=True) as f, np.load(marg_path, allow_pickle=True) as m:
        doc_ids = np.asarray(f["doc_ids"]).astype(str)
        train_qids = [str(q) for q in f["train_qids"]]
        test_qids = [str(q) for q in f["test_qids"]]
        train_ids = np.asarray(f["train_ids"], dtype=np.int64)
        test_ids = np.asarray(f["test_ids"], dtype=np.int64)
        train_qvec = np.asarray(f["train_qvec"], dtype=np.float64)
        test_qvec = np.asarray(f["test_qvec"], dtype=np.float64)
        test_sota_raw = np.asarray(f["test_sota"], dtype=np.float64)
        test_minilm = np.asarray(f["test_minilm"], dtype=np.float64)

        y_tr = np.asarray(m["y_train"], dtype=np.float64)
        log_tr = np.asarray(m["logistic_train"], dtype=np.float64)
        log_te = np.asarray(m["logistic_test"], dtype=np.float64)
        sota_tr = np.asarray(m["sota_cal_train"], dtype=np.float64)
        sota_te = np.asarray(m["sota_cal_test"], dtype=np.float64)

    qrels_test = load_qrels(zip_path, ds, "test")
    qrels_train = load_qrels(zip_path, ds, "train")
    n_tr, n_te = len(train_qids), len(test_qids)
    cand_tr_docs = doc_ids[train_ids]
    cand_te_docs = doc_ids[test_ids]

    q_tr_rep = np.repeat(train_qvec, TOP_K, axis=0)
    q_te_rep = np.repeat(test_qvec, TOP_K, axis=0)
    d_tr_flat = cand_tr_docs.ravel()
    d_te_flat = cand_te_docs.ravel()

    # Run FROZEN UniversalAdapter(task='binary') with exact defaults (zero tuning!)
    t0 = perf_counter()
    u_log = UniversalAdapter(task="binary").fit(log_tr, y_tr, X=q_tr_rep, entity_id=d_tr_flat)
    t_ulog_fit = perf_counter() - t0
    t0 = perf_counter()
    p_ulog = u_log.predict_logits(log_te, X=q_te_rep, entity_id=d_te_flat).reshape(n_te, TOP_K)
    t_ulog_pred = perf_counter() - t0

    t0 = perf_counter()
    u_sota = UniversalAdapter(task="binary").fit(sota_tr, y_tr, X=q_tr_rep, entity_id=d_tr_flat)
    t_usota_fit = perf_counter() - t0
    t0 = perf_counter()
    p_usota = u_sota.predict_logits(sota_te, X=q_te_rep, entity_id=d_te_flat).reshape(n_te, TOP_K)
    t_usota_pred = perf_counter() - t0

    arm_scores = {
        "minilm": test_minilm,
        "bge_logistic": log_te.reshape(n_te, TOP_K),
        "bge_logistic_plus_universal": p_ulog,
        "bge_reranker_v2_m3": test_sota_raw,
        "sota_calibrated": sota_te.reshape(n_te, TOP_K),
        "sota_calibrated_plus_universal": p_usota,
    }
    per_q = {arm: ndcg_at_10(sc, cand_te_docs, test_qids, qrels_test) for arm, sc in arm_scores.items()}

    train_pos_docs = {d for q in train_qids for d, s in qrels_train.get(q, {}).items() if s > 0}
    has_seen = np.asarray([any(d in train_pos_docs for d in qrels_test[q]) for q in test_qids], dtype=bool)
    unseen_mask = ~has_seen

    rows = []
    for i, qid in enumerate(test_qids):
        rec = {"dataset": ds, "query_id": qid, "has_seen_pos_doc": bool(has_seen[i])}
        for arm in arm_scores:
            rec[arm] = float(per_q[arm][i])
        rows.append(rec)

    out = {
        "n_train_queries": n_tr,
        "n_test_queries": n_te,
        "n_seen_pos_queries": int(has_seen.sum()),
        "n_unseen_pos_queries": int(unseen_mask.sum()),
        "ndcg_at_10": {
            "overall": {a: float(per_q[a].mean()) for a in arm_scores},
            "seen_pos": {a: float(per_q[a][has_seen].mean()) for a in arm_scores} if has_seen.any() else None,
            "unseen_pos": {a: float(per_q[a][unseen_mask].mean()) for a in arm_scores} if unseen_mask.any() else None,
        },
        "contrasts": {
            "sota_plus_u_vs_sota_cal": bootstrap_diff(per_q["sota_calibrated_plus_universal"], per_q["sota_calibrated"]),
            "bge_plus_u_vs_bge_logistic": bootstrap_diff(per_q["bge_logistic_plus_universal"], per_q["bge_logistic"]),
            "bge_plus_u_vs_minilm": bootstrap_diff(per_q["bge_logistic_plus_universal"], per_q["minilm"]),
            "unseen_sota_plus_u_vs_sota_cal": (
                bootstrap_diff(per_q["sota_calibrated_plus_universal"][unseen_mask], per_q["sota_calibrated"][unseen_mask])
                if unseen_mask.any()
                else None
            ),
        },
        "learned_weights": {
            "bge_logistic_plus_universal": u_log.channel_weights(),
            "sota_calibrated_plus_universal": u_sota.channel_weights(),
        },
        "cpu_timings_sec": {
            "universal_on_bge_fit": t_ulog_fit,
            "universal_on_bge_pred": t_ulog_pred,
            "universal_on_sota_fit": t_usota_fit,
            "universal_on_sota_pred": t_usota_pred,
        },
    }
    return out, rows


def main() -> None:
    cache_root = Path(os.environ["TEMP"]) / "rma-retrieval-sota" / "cache"
    out_dir = HERE / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"study": "cached_sota_reranking_cpu_unification", "datasets": {}}
    all_rows = []
    with threadpool_limits(limits=1):
        for ds in DATASETS:
            ds_out, rows = run_dataset(cache_root, ds)
            summary["datasets"][ds] = ds_out
            all_rows.extend(rows)
    pd.DataFrame(all_rows).to_csv(out_dir / "study3-cached-rerank-queries.csv.gz", index=False)
    (out_dir / "study3-cached-rerank-results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
