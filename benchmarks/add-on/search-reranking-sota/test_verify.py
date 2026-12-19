"""Pytest suite for RS/verify.py on synthetic shallow and cached study folders."""

from __future__ import annotations

import copy
import csv
import gzip
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import verify  # noqa: E402


def _write_text_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _write_json(path: Path, obj: Any) -> None:
    _write_text_lf(path, json.dumps(obj, indent=2, allow_nan=False) + "\n")


def _write_csv_gz(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        formatted = [repr(float(v)) if isinstance(v, float) else str(v) for v in row]
        writer.writerow(formatted)
    raw = buf.getvalue().encode("utf-8")
    with path.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz:
            gz.write(raw)


def _make_sources_dict(use_fallback: bool = False) -> dict[str, Any]:
    models = copy.deepcopy(verify.EXPECTED_MODELS)
    if use_fallback:
        models["sota"] = copy.deepcopy(verify.SOTA_FALLBACK_MODEL)
    return {
        "archives": copy.deepcopy(verify.EXPECTED_ARCHIVES),
        "models": models,
    }


def _make_stages(n_test: int) -> dict[str, dict[str, Any]]:
    stages: dict[str, dict[str, Any]] = {}
    for st in verify.REQUIRED_STAGES:
        is_cpu_ce = st in ("minilm_rerank_test_cpu", "sota_rerank_test_cpu")
        stages[st] = {
            "wall_s": 8.0 if "rerank_test" in st else 0.02,
            "cpu_s": 0.01,
            "device": "cpu" if ("cpu" in st or "fit" in st or "bm25" in st or "score" in st) else "cuda",
            "queries": 16 if is_cpu_ce else n_test,
            "pairs": (16 if is_cpu_ce else n_test) * verify.K,
            "extrapolated": is_cpu_ce,
        }
    stages["query_encoding_test"]["wall_s"] = 0.15
    stages["retrieval_test"]["wall_s"] = 0.10
    stages["minilm_rerank_test_gpu"]["wall_s"] = 6.0
    stages["sota_rerank_test_gpu"]["wall_s"] = 12.0
    stages["minilm_rerank_test_cpu"]["wall_s"] = 4.0
    stages["sota_rerank_test_cpu"]["wall_s"] = 16.0
    stages["bm25_test"]["wall_s"] = 0.015
    stages["logistic_score_test"]["wall_s"] = 0.003
    stages["fast_score_test_logistic"]["wall_s"] = 0.004
    stages["pair_score_test"]["wall_s"] = 1.2
    return stages


def _build_study_from_arrays(
    study_dir: Path,
    anchors_path: Path,
    counts_spec: dict[str, dict[str, int]],
    archives_spec: dict[str, dict[str, str]],
    cache_inputs: dict[str, dict[str, Any]] | None = None,
) -> None:
    rng = np.random.default_rng(123)

    _write_text_lf(study_dir / "protocol.md", "# Frozen Protocol\nPrimary SOTA model.\n")
    _write_text_lf(study_dir / "sota_core.py", "# dummy sota_core\n")
    _write_text_lf(study_dir / "run.py", "# dummy run\n")

    sources_obj = {
        "archives": copy.deepcopy(archives_spec),
        "models": copy.deepcopy(verify.EXPECTED_MODELS),
    }
    _write_json(study_dir / "sources.json", sources_obj)

    anchors_obj: dict[str, Any] = {
        "nfcorpus": {
            "ndcg10": {
                "bge": 0.0,
                "logistic": 0.0,
                "cross_encoder": 0.0,
                "knn": 0.0,
                "rma": 0.0,
            }
        },
        "scifact": {
            "ndcg10": {
                "bge": 0.0,
                "logistic": 0.0,
                "cross_encoder": 0.0,
                "knn": 0.0,
                "rma": 0.0,
            }
        },
    }

    per_query_rows: list[list[Any]] = []
    rankings_rows: list[list[Any]] = []
    qrels_rows: list[list[Any]] = []
    splits_rows: list[list[Any]] = []
    corrections_rows: list[list[Any]] = []

    selection_datasets: dict[str, Any] = {}
    results_datasets: dict[str, Any] = {}

    for ds in verify.DATASETS:
        cspec = counts_spec[ds]
        n_docs = cspec["documents"]
        n_train = cspec["train"]
        n_dev = cspec["dev"]
        n_test = cspec["test"]
        n_seen = cspec["seen"]

        if cache_inputs is not None:
            ci = cache_inputs[ds]
            doc_ids = ci["doc_ids"]
            train_qids = ci["splits"]["train"]
            dev_qids = ci["splits"]["dev"]
            test_qids = ci["splits"]["test"]
            split_hashes = ci["split_hashes"]
            seen_flags = ci["seen"]
            nn_sim = ci["nn_sim"]
            test_ids = ci["test_ids"]
            in_memory = ci["in_memory"]
            qrels_by_q = ci["test_qrels"]
            sel_ds = ci["selection"]
            base_margins = ci["base_margins"]
            fast_corrs = ci["fast_corrs"]
            dl_corrs = ci["dl_corrs"]
        else:
            doc_ids = [f"D{i:05d}" for i in range(n_docs)]
            train_qids = sorted(f"{ds}_tr_{i:05d}" for i in range(n_train))
            dev_qids = sorted(f"{ds}_dv_{i:05d}" for i in range(n_dev))
            test_qids = sorted(f"{ds}_te_{i:05d}" for i in range(n_test))
            split_hashes = {
                "train": {
                    q: verify.sha256_normalized_text(f"{ds} train query {q}") for q in train_qids
                },
                "dev": {q: verify.sha256_normalized_text(f"{ds} dev query {q}") for q in dev_qids},
                "test": {
                    q: verify.sha256_normalized_text(f"{ds} test query {q}") for q in test_qids
                },
            }
            seen_flags = np.array([i < n_seen for i in range(n_test)], dtype=bool)
            nn_sim = rng.uniform(0.45, 0.95, size=n_test)
            base_idx = np.arange(verify.K, dtype=np.int64)
            offsets = (np.arange(n_test, dtype=np.int64)[:, None] * 7) % (n_docs - verify.K)
            test_ids = offsets + base_idx[None, :]
            in_memory = np.zeros((n_test, verify.K), dtype=np.int64)
            if ds != "fiqa":
                in_memory[:, :20] = 1
            else:
                in_memory[:, :10] = 1

            qrels_by_q = {}
            for qi, qid in enumerate(test_qids):
                d_rel_1 = doc_ids[int(test_ids[qi, 2])]
                d_rel_2 = doc_ids[int(test_ids[qi, 12])]
                d_unret = doc_ids[(int(test_ids[qi, -1]) + 1) % n_docs]
                qrels_by_q[qid] = {d_rel_1: 2, d_rel_2: 1, d_unret: 1}

            fast_active = ds != "fiqa"
            hyb_log_active = ds == "nfcorpus"
            hyb_sota_active = ds == "scifact"
            sel_ds = {
                "logistic": {
                    "fast": {
                        "active": fast_active,
                        "alpha": 1.0 if fast_active else 0.0,
                        "beta": 10.0,
                        "tau": 0.7,
                        "dev_base": 0.40,
                        "dev_best": 0.43 if fast_active else 0.40,
                        "dev_delta": {"mean": 0.03, "lo": 0.01 if fast_active else -0.01, "hi": 0.05},
                    },
                    "hybrid": {
                        "active": hyb_log_active,
                        "gamma": 0.5 if hyb_log_active else 0.0,
                        "tau_q": 0.8,
                        "dev_base": 0.43,
                        "dev_best": 0.44,
                        "dev_delta": {
                            "mean": 0.01,
                            "lo": 0.002 if hyb_log_active else -0.005,
                            "hi": 0.02,
                        },
                    },
                    "pair": {"scale": 1.0},
                    "knn": {"scale": 0.5},
                    "doc_lookup": {"scale": 0.5},
                    "ridge": {"C": 0.01},
                },
                "sota_cal": {
                    "fast": {
                        "active": fast_active,
                        "alpha": 1.0 if fast_active else 0.0,
                        "beta": 20.0,
                        "tau": 0.7,
                        "dev_base": 0.50,
                        "dev_best": 0.54 if fast_active else 0.50,
                        "dev_delta": {"mean": 0.04, "lo": 0.015 if fast_active else -0.01, "hi": 0.06},
                    },
                    "hybrid": {
                        "active": hyb_sota_active,
                        "gamma": 0.25 if hyb_sota_active else 0.0,
                        "tau_q": 0.85,
                        "dev_base": 0.54,
                        "dev_best": 0.55,
                        "dev_delta": {
                            "mean": 0.01,
                            "lo": 0.003 if hyb_sota_active else -0.004,
                            "hi": 0.02,
                        },
                    },
                    "pair": {"scale": 1.0},
                    "knn": {"scale": 0.5},
                    "doc_lookup": {"scale": 0.25},
                    "ridge": {"C": 0.01},
                },
            }
            base_margins = {
                "logistic": rng.normal(0.0, 1.0, size=(n_test, verify.K)),
                "sota_cal": rng.normal(0.2, 1.0, size=(n_test, verify.K)),
            }
            fast_corrs = {}
            for base in ("logistic", "sota_cal"):
                if sel_ds[base]["fast"]["active"]:
                    raw_c = rng.normal(0.0, 0.8, size=(n_test, verify.K))
                    raw_c[:, 12] = 2.5
                    raw_c[in_memory == 0] = 0.0
                    fast_corrs[base] = raw_c
                else:
                    fast_corrs[base] = np.zeros((n_test, verify.K), dtype=np.float64)
            dl_corrs = {
                "logistic": rng.normal(0.0, 0.3, size=(n_test, verify.K)) * in_memory,
                "sota_cal": rng.normal(0.0, 0.3, size=(n_test, verify.K)) * in_memory,
            }

        selection_datasets[ds] = sel_ds

        for sp_name, qlist in (("train", train_qids), ("dev", dev_qids), ("test", test_qids)):
            for q in qlist:
                splits_rows.append([ds, sp_name, q, split_hashes[sp_name][q]])

        for qid in test_qids:
            for did, grade in sorted(qrels_by_q.get(qid, {}).items()):
                qrels_rows.append([ds, qid, did, grade])

        scores_by_arm: dict[str, np.ndarray] = {}
        dense_desc = np.tile(np.linspace(1.0, 0.1, verify.K), (n_test, 1))
        scores_by_arm["bge"] = dense_desc + rng.normal(0.0, 0.02, size=(n_test, verify.K))
        scores_by_arm["minilm"] = rng.normal(0.0, 1.0, size=(n_test, verify.K))
        scores_by_arm["sota"] = rng.normal(0.1, 1.0, size=(n_test, verify.K))

        for base in ("logistic", "sota_cal"):
            m = base_margins[base]
            c_fast = fast_corrs[base]
            scores_by_arm[base] = m
            scores_by_arm[f"{base}_ridge"] = m + rng.normal(0.0, 0.25, size=(n_test, verify.K))
            scores_by_arm[f"{base}_knn"] = m + rng.normal(0.0, 0.3, size=(n_test, verify.K))
            scores_by_arm[f"{base}_doc_lookup"] = m + dl_corrs[base]
            scores_by_arm[f"{base}_pair"] = m + rng.normal(0.0, 0.35, size=(n_test, verify.K))
            fast_s = m + c_fast
            scores_by_arm[f"{base}_fast"] = fast_s
            if sel_ds[base]["hybrid"]["active"]:
                scores_by_arm[f"{base}_hybrid"] = fast_s + rng.normal(
                    0.0, 0.2, size=(n_test, verify.K)
                )
            else:
                scores_by_arm[f"{base}_hybrid"] = fast_s.copy()

        ablation_scores = {
            "logistic_fast_promote_only": base_margins["logistic"]
            + np.maximum(fast_corrs["logistic"], 0.0),
            "logistic_fast_demote_only": base_margins["logistic"]
            + np.minimum(fast_corrs["logistic"], 0.0),
            "sota_cal_fast_promote_only": base_margins["sota_cal"]
            + np.maximum(fast_corrs["sota_cal"], 0.0),
            "sota_cal_fast_demote_only": base_margins["sota_cal"]
            + np.minimum(fast_corrs["sota_cal"], 0.0),
        }

        arm_top10: dict[str, list[list[str]]] = {arm: [] for arm in verify.ARMS}
        per_q_ndcg: dict[str, np.ndarray] = {}
        for arm in verify.ARMS:
            sc = scores_by_arm[arm]
            order = np.argsort(-sc, axis=1, kind="stable")[:, :10]
            vals = np.zeros(n_test, dtype=np.float64)
            for qi, qid in enumerate(test_qids):
                top_docs = [doc_ids[int(test_ids[qi, col])] for col in order[qi]]
                arm_top10[arm].append(top_docs)
                rankings_rows.append([ds, arm, qid, " ".join(top_docs)])
                vals[qi] = verify.ndcg10_for_ranking(top_docs, qrels_by_q.get(qid, {}))
            per_q_ndcg[arm] = vals

        abl_ndcg: dict[str, np.ndarray] = {}
        for abl_name, sc in ablation_scores.items():
            order = np.argsort(-sc, axis=1, kind="stable")[:, :10]
            vals = np.zeros(n_test, dtype=np.float64)
            for qi, qid in enumerate(test_qids):
                top_docs = [doc_ids[int(test_ids[qi, col])] for col in order[qi]]
                vals[qi] = verify.ndcg10_for_ranking(top_docs, qrels_by_q.get(qid, {}))
            abl_ndcg[abl_name] = vals

        for qi, qid in enumerate(test_qids):
            row: list[Any] = [
                ds,
                qid,
                1 if seen_flags[qi] else 0,
                float(nn_sim[qi]),
                *(float(per_q_ndcg[arm][qi]) for arm in verify.ARMS),
                *(float(abl_ndcg[abl][qi]) for abl in verify.ABLATION_COLS),
            ]
            per_query_rows.append(row)

            lf_delta = (scores_by_arm["logistic_fast"][qi] - base_margins["logistic"][qi]).tolist()
            sf_delta = (scores_by_arm["sota_cal_fast"][qi] - base_margins["sota_cal"][qi]).tolist()
            for r in range(verify.K):
                corrections_rows.append(
                    [
                        ds,
                        qid,
                        r,
                        doc_ids[int(test_ids[qi, r])],
                        int(in_memory[qi, r]),
                        float(lf_delta[r]),
                        float(sf_delta[r]),
                    ]
                )

        ndcg_means = {arm: float(per_q_ndcg[arm].mean()) for arm in verify.ARMS}
        unseen_flags = ~seen_flags
        has_seen = bool(seen_flags.any())
        has_unseen = bool(unseen_flags.any())

        subgroups = {
            "seen": {
                "queries": int(seen_flags.sum()),
                "ndcg10": (
                    {arm: float(per_q_ndcg[arm][seen_flags].mean()) for arm in verify.ARMS}
                    if has_seen
                    else None
                ),
            },
            "unseen": {
                "queries": int(unseen_flags.sum()),
                "ndcg10": (
                    {arm: float(per_q_ndcg[arm][unseen_flags].mean()) for arm in verify.ARMS}
                    if has_unseen
                    else None
                ),
            },
        }

        def _ref_boot(vec: np.ndarray) -> dict[str, Any]:
            n_v = int(vec.size)
            idx_v = np.random.default_rng(42).integers(n_v, size=(10000, n_v))
            lo_v, hi_v = np.percentile(vec[idx_v].mean(axis=1), [2.5, 97.5])
            return {
                "mean": float(vec.mean()),
                "lo": float(lo_v),
                "hi": float(hi_v),
                "wins": int((vec > 0).sum()),
                "losses": int((vec < 0).sum()),
            }

        paired_block: dict[str, Any] = {}
        for a, b in verify.COMPARISONS:
            ckey = f"{a}__minus__{b}"
            d = per_q_ndcg[a] - per_q_ndcg[b]
            paired_block[ckey] = {
                "all": _ref_boot(d),
                "seen": _ref_boot(d[seen_flags]) if has_seen else None,
                "unseen": _ref_boot(d[unseen_flags]) if has_unseen else None,
            }

        stages = _make_stages(n_test)
        pq_ms, speedup = verify._recompute_per_query_ms_and_speedup(stages, n_test)
        compute_block = {
            "stages": stages,
            "per_query_ms": pq_ms,
            "latency_sample": {
                "queries": 16,
                "median_ms": dict(pq_ms),
            },
            "speedup": speedup,
            "memory_bytes": {
                "peak_cuda_minilm": 250_000_000,
                "peak_cuda_sota": 950_000_000,
                "weights_minilm": 90_000_000,
                "weights_sota": 1_100_000_000,
                "doc_memory": 1_200_000,
                "pair_memory": 48_000_000,
            },
        }

        win_a_block = {}
        for label, arm in (("primary", "sota_cal_fast"), ("secondary", "sota_cal_hybrid")):
            p_ent = paired_block[f"{arm}__minus__sota_cal"]
            win_a_block[label] = verify.compute_win_a(p_ent["all"], p_ent["seen"], p_ent["unseen"])

        wb_arms = ("logistic", "logistic_fast", "minilm", "sota")
        win_b_block = verify.compute_win_b(
            {a: ndcg_means[a] for a in wb_arms},
            {a: subgroups["seen"]["ndcg10"][a] for a in wb_arms} if has_seen else None,
            {a: subgroups["unseen"]["ndcg10"][a] for a in wb_arms} if has_unseen else None,
            pq_ms,
            paired_block["logistic_fast__minus__logistic"]["all"],
        )

        signals_block: dict[str, Any] = {}
        bin_indices = np.array_split(np.argsort(nn_sim, kind="stable"), 4)
        for base, arm in (("logistic", "logistic_fast"), ("sota_cal", "sota_cal_fast")):
            c_mat = scores_by_arm[arm] - base_margins[base]
            rel_mat = np.array(
                [
                    [
                        1.0 if qrels_by_q.get(qid, {}).get(doc_ids[int(test_ids[qi, r])], 0) > 0 else 0.0
                        for r in range(verify.K)
                    ]
                    for qi, qid in enumerate(test_qids)
                ],
                dtype=np.float64,
            )
            rescued = 0
            lost = 0
            b_docs = 0
            b_pos = 0
            for qi, qid in enumerate(test_qids):
                qrel = qrels_by_q.get(qid, {})
                b_rel = sum(1 for d in arm_top10[base][qi] if qrel.get(d, 0) > 0)
                a_rel = sum(1 for d in arm_top10[arm][qi] if qrel.get(d, 0) > 0)
                if a_rel > b_rel:
                    rescued += 1
                elif a_rel < b_rel:
                    lost += 1
                if arm == "sota_cal_fast":
                    sota_set = set(arm_top10["sota"][qi])
                    doc_c = {
                        doc_ids[int(test_ids[qi, r])]: float(c_mat[qi, r]) for r in range(verify.K)
                    }
                    for d in arm_top10[arm][qi]:
                        if d not in sota_set and qrel.get(d, 0) > 0:
                            b_docs += 1
                            if doc_c[d] > 0.0:
                                b_pos += 1

            flat_c = c_mat.ravel()
            flat_r = rel_mat.ravel()
            corr_summary = {}
            for bname, mask in (
                ("positive", flat_c > 0.0),
                ("negative", flat_c < 0.0),
                ("zero", flat_c == 0.0),
            ):
                cnt = int(mask.sum())
                corr_summary[bname] = {
                    "candidates": cnt,
                    "relevant_rate": None if cnt == 0 else float(flat_r[mask].mean()),
                }

            bins_out = []
            for bidx in bin_indices:
                bins_out.append(
                    {
                        "queries": int(bidx.size),
                        "nn_sim_min": float(nn_sim[bidx].min()),
                        "nn_sim_max": float(nn_sim[bidx].max()),
                        "base": float(per_q_ndcg[base][bidx].mean()),
                        "arm": float(per_q_ndcg[arm][bidx].mean()),
                        "delta": float((per_q_ndcg[arm][bidx] - per_q_ndcg[base][bidx]).mean()),
                    }
                )

            s_entry: dict[str, Any] = {
                "promote_only": float(abl_ndcg[f"{arm}_promote_only"].mean()),
                "demote_only": float(abl_ndcg[f"{arm}_demote_only"].mean()),
                "corrections": corr_summary,
                "rescued": rescued,
                "lost": lost,
                "by_similarity": bins_out,
            }
            if arm == "sota_cal_fast":
                s_entry["beyond_cross_encoder"] = {
                    "documents": b_docs,
                    "with_positive_correction": b_pos,
                }
            signals_block[arm] = s_entry

        activation_block = {}
        for base in ("logistic", "sota_cal"):
            f_arm = f"{base}_fast"
            h_arm = f"{base}_hybrid"
            c_mat = scores_by_arm[f_arm] - base_margins[base]
            nz_c = float((c_mat != 0.0).mean())
            nz_q = float((np.any(c_mat != 0.0, axis=1)).mean())
            activation_block[f_arm] = {
                "active": bool(sel_ds[base]["fast"]["active"]),
                "nonzero_candidate_rate": nz_c,
                "nonzero_query_rate": nz_q,
            }
            h_mat = scores_by_arm[h_arm] - scores_by_arm[f_arm]
            activation_block[h_arm] = {
                "active": bool(sel_ds[base]["hybrid"]["active"]),
                "nonzero_candidate_rate": float((h_mat != 0.0).mean()),
                "nonzero_query_rate": float((np.any(h_mat != 0.0, axis=1)).mean()),
            }

        if ds in ("nfcorpus", "scifact"):
            anchors_obj[ds]["ndcg10"] = {
                "bge": ndcg_means["bge"] - 0.0005,
                "logistic": ndcg_means["logistic"] + 0.0004,
                "cross_encoder": ndcg_means["minilm"] - 0.0003,
                "knn": ndcg_means["logistic_knn"] + 0.001,
                "rma": ndcg_means["logistic_pair"] - 0.002,
            }
            ds_anchors: dict[str, float] | None = {
                arm: ndcg_means[arm] - anchors_obj[ds]["ndcg10"][old_k]
                for arm, old_k, _ in verify.ANCHOR_ARM_MAP
            }
        else:
            ds_anchors = None

        results_datasets[ds] = {
            "archive_sha256": archives_spec[ds]["sha256"],
            "archive_md5": archives_spec[ds]["md5"],
            "documents": n_docs,
            "queries": {"train": n_train, "dev": n_dev, "test": n_test},
            "removed_overlaps": {
                "train": cspec["removed_train"],
                "dev": cspec["removed_dev"],
            },
            "train_pairs": n_train * verify.K,
            "train_positives": max(1, n_train),
            "recall30": 0.75,
            "oracle_ndcg10": 0.85,
            "no_positive_retrieved": 0,
            "ndcg10": ndcg_means,
            "subgroups": subgroups,
            "paired": paired_block,
            "selection": copy.deepcopy(sel_ds),
            "activation": activation_block,
            "win_a": win_a_block,
            "win_b": win_b_block,
            "signals": signals_block,
            "anchors": ds_anchors,
            "compute": compute_block,
        }

    _write_json(anchors_path, anchors_obj)

    results_dir = study_dir / "results"
    _write_csv_gz(
        results_dir / "per_query.csv.gz",
        ["dataset", "qid", "seen", "nn_sim", *verify.ARMS, *verify.ABLATION_COLS],
        per_query_rows,
    )
    _write_csv_gz(
        results_dir / "rankings.csv.gz",
        ["dataset", "arm", "qid", "top10"],
        rankings_rows,
    )
    _write_csv_gz(
        results_dir / "test_qrels.csv.gz",
        ["dataset", "qid", "doc_id", "grade"],
        qrels_rows,
    )
    _write_csv_gz(
        results_dir / "splits.csv.gz",
        ["dataset", "split", "qid", "text_sha256"],
        splits_rows,
    )
    _write_csv_gz(
        results_dir / "corrections.csv.gz",
        ["dataset", "qid", "rank", "doc_id", "in_memory", "logistic_fast", "sota_cal_fast"],
        corrections_rows,
    )

    proto_sha = verify.file_text_sha256(study_dir / "protocol.md")
    selection_obj = {
        "protocol_sha256": proto_sha,
        "grids": {
            "alphas": [0.25, 0.5, 1.0, 2.0],
            "betas": [5.0, 10.0, 20.0, 40.0],
            "taus": [-1.0, 0.6, 0.7, 0.8, 0.85, 0.9],
            "lambda": 0.5,
            "ridge_c": [0.001, 0.01, 0.1],
        },
        "datasets": selection_datasets,
    }
    _write_json(results_dir / "selection.json", selection_obj)

    results_obj = {
        "schema_version": 1,
        "protocol_sha256": proto_sha,
        "selection_sha256": verify.file_text_sha256(results_dir / "selection.json"),
        "code_sha256": {
            "sota_core.py": verify.file_text_sha256(study_dir / "sota_core.py"),
            "run.py": verify.file_text_sha256(study_dir / "run.py"),
        },
        "sources_sha256": verify.file_text_sha256(study_dir / "sources.json"),
        "environment": {
            "device": "NVIDIA GeForce RTX 3090",
            "cpu": "Intel Core i9-12900KS",
            "platform": "Windows-11",
            "python": "3.12.12",
            "blas_threads": 4,
            "torch_threads": 4,
            "versions": {"numpy": np.__version__},
        },
        "models": copy.deepcopy(verify.EXPECTED_MODELS),
        "datasets": results_datasets,
    }
    _write_json(results_dir / "results.json", results_obj)


@pytest.fixture(scope="session")
def golden_shallow_dir(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("golden_shallow")
    study_dir = base / "study"
    anchors_path = base / "anchors.json"
    _build_study_from_arrays(
        study_dir=study_dir,
        anchors_path=anchors_path,
        counts_spec=verify.EXPECTED_COUNTS,
        archives_spec=verify.EXPECTED_ARCHIVES,
    )
    return study_dir, anchors_path


def _clone_study(golden: tuple[Path, Path], tmp_path: Path) -> tuple[Path, Path]:
    src_study, src_anchors = golden
    dst_study = tmp_path / "study"
    dst_anchors = tmp_path / "anchors.json"
    shutil.copytree(src_study, dst_study)
    shutil.copy2(src_anchors, dst_anchors)
    return dst_study, dst_anchors


def _refresh_hashes(study_dir: Path, refresh_selection_copy: bool = False) -> None:
    res_path = study_dir / "results" / "results.json"
    sel_path = study_dir / "results" / "selection.json"
    res = json.loads(res_path.read_text(encoding="utf-8"))
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    proto_sha = verify.file_text_sha256(study_dir / "protocol.md")
    sel["protocol_sha256"] = proto_sha
    _write_json(sel_path, sel)
    if refresh_selection_copy:
        for ds in verify.DATASETS:
            res["datasets"][ds]["selection"] = copy.deepcopy(sel["datasets"][ds])
    res["protocol_sha256"] = proto_sha
    res["selection_sha256"] = verify.file_text_sha256(sel_path)
    res["sources_sha256"] = verify.file_text_sha256(study_dir / "sources.json")
    res["code_sha256"] = {
        "sota_core.py": verify.file_text_sha256(study_dir / "sota_core.py"),
        "run.py": verify.file_text_sha256(study_dir / "run.py"),
    }
    _write_json(res_path, res)


def _run_cli(
    capsys: pytest.CaptureFixture[str],
    study_dir: Path,
    anchors_path: Path,
    cache_dir: Path | None = None,
    report_path: Path | None = None,
) -> tuple[int, list[str]]:
    argv = ["--dir", str(study_dir), "--anchors", str(anchors_path)]
    if cache_dir is not None:
        argv.extend(["--cache", str(cache_dir)])
    if report_path is not None:
        argv.extend(["--report", str(report_path)])
    code = verify.main(argv)
    captured = capsys.readouterr().out.strip().splitlines()
    return code, captured


def test_good_folder_passes_and_writes_shallow_report(
    golden_shallow_dir: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    study_dir, anchors_path = _clone_study(golden_shallow_dir, tmp_path)
    report_path = tmp_path / "verify-report.json"
    code, lines = _run_cli(capsys, study_dir, anchors_path, report_path=report_path)

    assert code == 0
    assert lines[-1] == "OK"
    expected_names = [name for name, _ in verify.SHALLOW_CHECKS]
    assert lines[:-1] == [f"PASS {name}" for name in expected_names]

    raw_report = report_path.read_bytes().decode("utf-8")
    assert raw_report.endswith("\n")
    rep = json.loads(raw_report)
    assert rep["mode"] == "shallow"
    assert rep["ok"] is True
    assert rep["results_sha256"] == verify.file_text_sha256(study_dir / "results" / "results.json")
    assert [c["name"] for c in rep["checks"]] == expected_names
    assert all(c["ok"] is True for c in rep["checks"])


def test_tamper_ndcg_value_fails_ndcg_recompute(
    golden_shallow_dir: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    study_dir, anchors_path = _clone_study(golden_shallow_dir, tmp_path)
    pq_path = study_dir / "results" / "per_query.csv.gz"
    with gzip.open(pq_path, "rt", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    header, body = rows[0], rows[1:]
    arm_col = header.index("logistic_ridge")
    body[0][arm_col] = repr(float(body[0][arm_col]) + 0.123)
    _write_csv_gz(pq_path, header, body)

    code, lines = _run_cli(capsys, study_dir, anchors_path)
    assert code == 1
    assert any(line.startswith("FAIL ndcg_recompute:") for line in lines)
    assert lines[-1].startswith("FAILED ")


def test_tamper_changed_mean_fails_aggregates(
    golden_shallow_dir: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    study_dir, anchors_path = _clone_study(golden_shallow_dir, tmp_path)
    res_path = study_dir / "results" / "results.json"
    res = json.loads(res_path.read_text(encoding="utf-8"))
    res["datasets"]["nfcorpus"]["ndcg10"]["logistic_ridge"] += 0.05
    _write_json(res_path, res)

    code, lines = _run_cli(capsys, study_dir, anchors_path)
    assert code == 1
    failed = [line for line in lines if line.startswith("FAIL ")]
    assert len(failed) == 1
    assert failed[0].startswith("FAIL aggregates:")
    assert lines[-1] == "FAILED 1"


def test_bootstrap_zero_bound_does_not_report_harm() -> None:
    delta = np.array([-0.3, -0.2, -0.1, -0.1, 0.1])
    boot = verify.paired_bootstrap(delta)
    assert boot["hi"] == 0.0
    assert verify.compute_win_a(boot, boot, None)["status"] == "no_gain_no_harm"


def test_tamper_bootstrap_bound_fails_bootstrap(
    golden_shallow_dir: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    study_dir, anchors_path = _clone_study(golden_shallow_dir, tmp_path)
    res_path = study_dir / "results" / "results.json"
    res = json.loads(res_path.read_text(encoding="utf-8"))
    res["datasets"]["scifact"]["paired"]["logistic_ridge__minus__logistic"]["all"]["lo"] += 0.01
    _write_json(res_path, res)

    code, lines = _run_cli(capsys, study_dir, anchors_path)
    assert code == 1
    failed = [line for line in lines if line.startswith("FAIL ")]
    assert len(failed) == 1
    assert failed[0].startswith("FAIL bootstrap:")
    assert lines[-1] == "FAILED 1"


def test_tamper_flipped_verdict_fails_verdicts(
    golden_shallow_dir: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    study_dir, anchors_path = _clone_study(golden_shallow_dir, tmp_path)
    res_path = study_dir / "results" / "results.json"
    res = json.loads(res_path.read_text(encoding="utf-8"))
    cur = res["datasets"]["scifact"]["win_a"]["primary"]["pass"]
    res["datasets"]["scifact"]["win_a"]["primary"]["pass"] = not cur
    _write_json(res_path, res)

    code, lines = _run_cli(capsys, study_dir, anchors_path)
    assert code == 1
    failed = [line for line in lines if line.startswith("FAIL ")]
    assert len(failed) == 1
    assert failed[0].startswith("FAIL verdicts:")
    assert lines[-1] == "FAILED 1"


def test_tamper_shared_text_sha256_fails_splits_no_leak(
    golden_shallow_dir: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    study_dir, anchors_path = _clone_study(golden_shallow_dir, tmp_path)
    sp_path = study_dir / "results" / "splits.csv.gz"
    with gzip.open(sp_path, "rt", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    header, body = rows[0], rows[1:]
    test_hash = next(r[3] for r in body if r[0] == "scifact" and r[1] == "test")
    for r in body:
        if r[0] == "scifact" and r[1] == "train":
            r[3] = test_hash
            break
    _write_csv_gz(sp_path, header, body)

    code, lines = _run_cli(capsys, study_dir, anchors_path)
    assert code == 1
    failed = [line for line in lines if line.startswith("FAIL ")]
    assert len(failed) == 1
    assert failed[0].startswith("FAIL splits_no_leak:")
    assert lines[-1] == "FAILED 1"


def test_tamper_wrong_pin_and_fallback_pin(
    golden_shallow_dir: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    study_dir, anchors_path = _clone_study(golden_shallow_dir, tmp_path)
    src_path = study_dir / "sources.json"
    res_path = study_dir / "results" / "results.json"

    src = json.loads(src_path.read_text(encoding="utf-8"))
    res = json.loads(res_path.read_text(encoding="utf-8"))
    bad_sha = "0" * 64
    src["models"]["sota"]["weights_sha256"] = bad_sha
    res["models"]["sota"]["weights_sha256"] = bad_sha
    _write_json(src_path, src)
    _write_json(res_path, res)
    _refresh_hashes(study_dir)

    code, lines = _run_cli(capsys, study_dir, anchors_path)
    assert code == 1
    failed = [line for line in lines if line.startswith("FAIL ")]
    assert len(failed) == 1
    assert failed[0].startswith("FAIL pins:")

    # Fallback pin without recording in protocol.md fails pins; recording it passes.
    src = _make_sources_dict(use_fallback=True)
    res["models"]["sota"] = copy.deepcopy(verify.SOTA_FALLBACK_MODEL)
    _write_json(src_path, src)
    _write_json(res_path, res)
    _refresh_hashes(study_dir)

    code_unrecorded, lines_unrecorded = _run_cli(capsys, study_dir, anchors_path)
    assert code_unrecorded == 1
    assert any(line.startswith("FAIL pins:") for line in lines_unrecorded)

    fb = verify.SOTA_FALLBACK_MODEL
    _write_text_lf(
        study_dir / "protocol.md",
        f"# Protocol\nSwitched sota to {fb['name']} @ {fb['revision']} weights {fb['weights_sha256']}\n",
    )
    _refresh_hashes(study_dir)
    code_ok, lines_ok = _run_cli(capsys, study_dir, anchors_path)
    assert code_ok == 0
    assert lines_ok[-1] == "OK"


def test_tamper_selection_block_mismatch_fails_hashes(
    golden_shallow_dir: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    study_dir, anchors_path = _clone_study(golden_shallow_dir, tmp_path)
    res_path = study_dir / "results" / "results.json"
    res = json.loads(res_path.read_text(encoding="utf-8"))
    res["datasets"]["nfcorpus"]["selection"]["logistic"]["pair"]["scale"] = 2.0
    _write_json(res_path, res)

    code, lines = _run_cli(capsys, study_dir, anchors_path)
    assert code == 1
    failed = [line for line in lines if line.startswith("FAIL ")]
    assert len(failed) == 1
    assert failed[0].startswith("FAIL hashes:")
    assert lines[-1] == "FAILED 1"


def test_tamper_stale_hash_fails_hashes(
    golden_shallow_dir: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    study_dir, anchors_path = _clone_study(golden_shallow_dir, tmp_path)
    _write_text_lf(study_dir / "protocol.md", "# Edited after evaluation\n")

    code, lines = _run_cli(capsys, study_dir, anchors_path)
    assert code == 1
    failed = [line for line in lines if line.startswith("FAIL ")]
    assert len(failed) == 1
    assert failed[0].startswith("FAIL hashes:")
    assert lines[-1] == "FAILED 1"


def test_tamper_nonzero_correction_when_in_memory_zero_fails_unseen_doc_zero(
    golden_shallow_dir: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    study_dir, anchors_path = _clone_study(golden_shallow_dir, tmp_path)
    c_path = study_dir / "results" / "corrections.csv.gz"
    with gzip.open(c_path, "rt", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    header, body = rows[0], rows[1:]
    for r in body:
        if r[0] == "nfcorpus" and r[4] == "0":
            r[5] = repr(0.0125)
            break
    _write_csv_gz(c_path, header, body)

    code, lines = _run_cli(capsys, study_dir, anchors_path)
    assert code == 1
    assert any(line.startswith("FAIL unseen_doc_zero:") for line in lines)


def test_tamper_inactive_arm_differing_from_base_fails_inactive_is_identical(
    golden_shallow_dir: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    study_dir, anchors_path = _clone_study(golden_shallow_dir, tmp_path)
    # On fiqa, logistic_fast is inactive; perturb an in_memory==1 candidate correction.
    c_path = study_dir / "results" / "corrections.csv.gz"
    with gzip.open(c_path, "rt", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    header, body = rows[0], rows[1:]
    for r in body:
        if r[0] == "fiqa" and r[4] == "1":
            r[5] = repr(0.05)
            break
    _write_csv_gz(c_path, header, body)

    code, lines = _run_cli(capsys, study_dir, anchors_path)
    assert code == 1
    assert any(line.startswith("FAIL inactive_is_identical:") for line in lines)
    assert not any(line.startswith("FAIL unseen_doc_zero:") for line in lines)


def test_tamper_missing_files_exit_1(
    golden_shallow_dir: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    study_dir, anchors_path = _clone_study(golden_shallow_dir, tmp_path)
    (study_dir / "results" / "per_query.csv.gz").unlink()
    code1, lines1 = _run_cli(capsys, study_dir, anchors_path)
    assert code1 == 1
    assert lines1[-1].startswith("FAILED ")

    (study_dir / "results" / "results.json").unlink()
    rep_path = tmp_path / "missing-report.json"
    code2, lines2 = _run_cli(capsys, study_dir, anchors_path, report_path=rep_path)
    assert code2 == 1
    assert lines2[-1].startswith("FAILED ")
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["ok"] is False
    assert rep["results_sha256"] is None


def test_tamper_schema_finite_counts_signals_anchors(
    golden_shallow_dir: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. schema: forbidden 'pass' key in win_b
    s1, a1 = _clone_study(golden_shallow_dir, tmp_path / "c_schema")
    res_p = s1 / "results" / "results.json"
    res = json.loads(res_p.read_text(encoding="utf-8"))
    res["datasets"]["nfcorpus"]["win_b"]["pass"] = True
    _write_json(res_p, res)
    code, lines = _run_cli(capsys, s1, a1)
    assert code == 1 and any(line.startswith("FAIL schema:") for line in lines)

    # 2. finite: non-positive memory_bytes
    s2, a2 = _clone_study(golden_shallow_dir, tmp_path / "c_finite")
    res_p2 = s2 / "results" / "results.json"
    res2 = json.loads(res_p2.read_text(encoding="utf-8"))
    res2["datasets"]["nfcorpus"]["compute"]["memory_bytes"]["doc_memory"] = 0
    _write_json(res_p2, res2)
    code, lines = _run_cli(capsys, s2, a2)
    assert code == 1 and any(line.startswith("FAIL finite:") for line in lines)

    # 3. counts: wrong document count
    s3, a3 = _clone_study(golden_shallow_dir, tmp_path / "c_counts")
    res_p3 = s3 / "results" / "results.json"
    res3 = json.loads(res_p3.read_text(encoding="utf-8"))
    res3["datasets"]["fiqa"]["documents"] = 999
    _write_json(res_p3, res3)
    code, lines = _run_cli(capsys, s3, a3)
    assert code == 1 and any(line.startswith("FAIL counts:") for line in lines)

    # 4. signals: wrong rescued count
    s4, a4 = _clone_study(golden_shallow_dir, tmp_path / "c_signals")
    res_p4 = s4 / "results" / "results.json"
    res4 = json.loads(res_p4.read_text(encoding="utf-8"))
    res4["datasets"]["nfcorpus"]["signals"]["logistic_fast"]["rescued"] += 5
    _write_json(res_p4, res4)
    code, lines = _run_cli(capsys, s4, a4)
    assert code == 1 and any(line.startswith("FAIL signals:") for line in lines)

    # 5. anchors: drift > 0.003 from earlier study
    s5, a5 = _clone_study(golden_shallow_dir, tmp_path / "c_anchors")
    anc = json.loads(a5.read_text(encoding="utf-8"))
    anc["nfcorpus"]["ndcg10"]["bge"] -= 0.01
    _write_json(a5, anc)
    res_p5 = s5 / "results" / "results.json"
    res5 = json.loads(res_p5.read_text(encoding="utf-8"))
    res5["datasets"]["nfcorpus"]["anchors"]["bge"] = (
        res5["datasets"]["nfcorpus"]["ndcg10"]["bge"] - anc["nfcorpus"]["ndcg10"]["bge"]
    )
    _write_json(res_p5, res5)
    code, lines = _run_cli(capsys, s5, a5)
    assert code == 1 and any(line.startswith("FAIL anchors:") for line in lines)


def _build_tiny_cache_and_study(
    root: Path,
) -> tuple[
    Path,
    Path,
    Path,
    dict[str, dict[str, int]],
    dict[str, dict[str, str]],
]:
    rng = np.random.default_rng(77)
    study_dir = root / "study"
    anchors_path = root / "anchors.json"
    cache_dir = root / "cache"
    (cache_dir / "archives").mkdir(parents=True, exist_ok=True)
    (cache_dir / "features").mkdir(parents=True, exist_ok=True)

    counts_spec: dict[str, dict[str, int]] = {}
    archives_spec: dict[str, dict[str, str]] = {}
    cache_inputs: dict[str, dict[str, Any]] = {}
    dim = 16

    for ds in verify.DATASETS:
        n_docs = 40
        doc_ids = [f"{ds}_d{i:03d}" for i in range(n_docs)]
        dvec = rng.standard_normal((n_docs, dim)).astype(np.float32)
        dvec /= np.linalg.norm(dvec, axis=1, keepdims=True)

        queries: dict[str, str] = {}
        train_raw: list[str] = []
        dev_raw: list[str] = []
        test_raw: list[str] = [f"{ds}_te_{i:02d}" for i in range(8)]
        for i, q in enumerate(test_raw):
            queries[q] = f"Test question {ds} number {i}"

        if ds == "scifact":
            # Exercise missing dev.tsv -> hash carve (% 5 == 0) + 1 train text overlap with test
            for i in range(15):
                q = f"{ds}_tr_{i:02d}"
                train_raw.append(q)
                queries[q] = f"Train claim {ds} item {i}"
            leak_q = f"{ds}_tr_leak"
            train_raw.append(leak_q)
            queries[leak_q] = "  TEST   question scifact   number 0 "
        else:
            for i in range(10):
                q = f"{ds}_tr_{i:02d}"
                train_raw.append(q)
                queries[q] = f"Train query {ds} item {i}"
            for i in range(4):
                q = f"{ds}_dv_{i:02d}"
                dev_raw.append(q)
                queries[q] = f"Dev query {ds} item {i}"
            if ds == "nfcorpus":
                tr_dup = f"{ds}_tr_dup"
                train_raw.append(tr_dup)
                queries[tr_dup] = queries[dev_raw[0]].upper()

        qrels_train: dict[str, dict[int, int]] = {}
        for idx, q in enumerate(train_raw):
            qrels_train[q] = {idx % 15: 1}
        qrels_dev: dict[str, dict[int, int]] = {}
        for idx, q in enumerate(dev_raw):
            qrels_dev[q] = {(idx + 3) % 15: 1}
        qrels_test: dict[str, dict[int, int]] = {}
        for idx, q in enumerate(test_raw):
            if ds == "nfcorpus":
                qrels_test[q] = {idx % 10: 2}
            elif ds == "fiqa":
                qrels_test[q] = {20 + idx: 1}
            else:
                qrels_test[q] = {idx % 10: 1} if idx < 4 else {25 + idx: 1}

        zpath = cache_dir / "archives" / f"{ds}.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            c_lines = [
                json.dumps({"_id": did, "title": f"Title {i}", "text": f"Body {i}"})
                for i, did in enumerate(doc_ids)
            ]
            zf.writestr(f"{ds}/corpus.jsonl", "\n".join(c_lines) + "\n")
            q_lines = [json.dumps({"_id": q, "text": t}) for q, t in queries.items()]
            zf.writestr(f"{ds}/queries.jsonl", "\n".join(q_lines) + "\n")

            def _tsv(qmap: dict[str, dict[int, int]]) -> str:
                out = ["query-id\tcorpus-id\tscore"]
                for q, dmap in qmap.items():
                    for d_i, g in dmap.items():
                        out.append(f"{q}\t{doc_ids[d_i]}\t{g}")
                return "\n".join(out) + "\n"

            zf.writestr(f"{ds}/qrels/train.tsv", _tsv(qrels_train))
            if ds != "scifact":
                zf.writestr(f"{ds}/qrels/dev.tsv", _tsv(qrels_dev))
            zf.writestr(f"{ds}/qrels/test.tsv", _tsv(qrels_test))

        sha, md5 = verify.file_binary_hashes(zpath)
        archives_spec[ds] = {
            "url": f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{ds}.zip",
            "sha256": sha,
            "md5": md5,
        }

        parts: dict[str, set[str]] = {"train": set(qrels_train), "test": set(qrels_test)}
        if ds != "scifact":
            parts["dev"] = set(qrels_dev)
        splits, removed = verify.split_queries_with_removed(queries, parts)

        train_pos_docs = {
            d_i for q in splits["train"] for d_i, g in qrels_train.get(q, {}).items() if g > 0
        }
        seen = np.array(
            [
                any(d_i in train_pos_docs for d_i, g in qrels_test[q].items() if g > 0)
                for q in splits["test"]
            ],
            dtype=bool,
        )

        counts_spec[ds] = {
            "documents": n_docs,
            "train": len(splits["train"]),
            "dev": len(splits["dev"]),
            "test": len(splits["test"]),
            "removed_train": removed["train"],
            "removed_dev": removed["dev"],
            "seen": int(seen.sum()),
            "unseen": int((~seen).sum()),
        }

        def _unit_q(n: int) -> np.ndarray:
            arr = rng.standard_normal((n, dim)).astype(np.float32)
            arr /= np.linalg.norm(arr, axis=1, keepdims=True)
            return arr

        tr_qvec = _unit_q(len(splits["train"]))
        dv_qvec = _unit_q(len(splits["dev"]))
        te_qvec = _unit_q(len(splits["test"]))

        tr_ids = np.array(
            [(np.arange(verify.K) + i) % 32 for i in range(len(splits["train"]))],
            dtype=np.int64,
        )
        dv_ids = np.array(
            [(np.arange(verify.K) + i) % n_docs for i in range(len(splits["dev"]))],
            dtype=np.int64,
        )
        te_ids = np.array(
            [(np.arange(verify.K) + i * 2) % n_docs for i in range(len(splits["test"]))],
            dtype=np.int64,
        )

        feat_arrays: dict[str, np.ndarray] = {
            "doc_ids": np.array(doc_ids),
            "dvec": dvec,
            "train_qids": np.array(splits["train"]),
            "dev_qids": np.array(splits["dev"]),
            "test_qids": np.array(splits["test"]),
            "train_ids": tr_ids,
            "dev_ids": dv_ids,
            "test_ids": te_ids,
            "train_qvec": tr_qvec,
            "dev_qvec": dv_qvec,
            "test_qvec": te_qvec,
            "test_minilm": rng.normal(size=(len(splits["test"]), verify.K)),
        }
        for sp_n, n_q in (
            ("train", len(splits["train"])),
            ("dev", len(splits["dev"])),
            ("test", len(splits["test"])),
        ):
            for fname in ("dense", "bm25", "sota"):
                feat_arrays[f"{sp_n}_{fname}"] = rng.normal(size=(n_q, verify.K))

        np.savez(cache_dir / "features" / f"{ds}.npz", **feat_arrays)
        _write_json(cache_dir / "features" / f"{ds}.timing.json", {"stages": {}})

        n_tr = len(splits["train"])
        n_te = len(splits["test"])
        y_train = np.array(
            [
                1 if qrels_train.get(splits["train"][i], {}).get(int(tr_ids[i, j]), 0) > 0 else 0
                for i in range(n_tr)
                for j in range(verify.K)
            ],
            dtype=np.int64,
        )
        log_tr = rng.normal(0.0, 0.8, size=n_tr * verify.K)
        sota_tr = rng.normal(0.1, 0.8, size=n_tr * verify.K)
        log_te = rng.normal(0.0, 0.8, size=n_te * verify.K)
        sota_te = rng.normal(0.1, 0.8, size=n_te * verify.K)
        np.savez(
            cache_dir / "features" / f"{ds}.margins.npz",
            y_train=y_train,
            logistic_train=log_tr,
            sota_cal_train=sota_tr,
            logistic_test=log_te,
            sota_cal_test=sota_te,
        )

        active_fast = ds != "fiqa"
        sel_ds = {
            "logistic": {
                "fast": {
                    "active": active_fast,
                    "alpha": 0.5 if active_fast else 0.0,
                    "beta": 10.0,
                    "tau": -1.0 if ds == "nfcorpus" else 0.0,
                    "dev_base": 0.3,
                    "dev_best": 0.35,
                    "dev_delta": {"mean": 0.05, "lo": 0.01 if active_fast else -0.01, "hi": 0.09},
                },
                "hybrid": {
                    "active": False,
                    "gamma": 0.0,
                    "tau_q": 0.7,
                    "dev_base": 0.35,
                    "dev_best": 0.35,
                    "dev_delta": {"mean": 0.0, "lo": -0.01, "hi": 0.01},
                },
                "pair": {"scale": 0.5},
                "knn": {"scale": 0.5},
                "doc_lookup": {"scale": 1.0},
                "ridge": {"C": 0.01},
            },
            "sota_cal": {
                "fast": {
                    "active": active_fast,
                    "alpha": 1.0 if active_fast else 0.0,
                    "beta": 5.0,
                    "tau": -1.0,
                    "dev_base": 0.4,
                    "dev_best": 0.45,
                    "dev_delta": {"mean": 0.05, "lo": 0.01 if active_fast else -0.01, "hi": 0.09},
                },
                "hybrid": {
                    "active": False,
                    "gamma": 0.0,
                    "tau_q": 0.7,
                    "dev_base": 0.45,
                    "dev_best": 0.45,
                    "dev_delta": {"mean": 0.0, "lo": -0.01, "hi": 0.01},
                },
                "pair": {"scale": 0.5},
                "knn": {"scale": 0.5},
                "doc_lookup": {"scale": 0.5},
                "ridge": {"C": 0.01},
            },
        }

        in_mem_docs = np.zeros(n_docs, dtype=bool)
        in_mem_docs[tr_ids.ravel()] = True
        in_memory = in_mem_docs[te_ids].astype(np.int64)
        nn_sim = (te_qvec.astype(np.float64) @ tr_qvec.astype(np.float64).T).max(axis=1)

        fast_corrs = {}
        dl_corrs = {}
        for base, b_tr in (("logistic", log_tr), ("sota_cal", sota_tr)):
            fsel = sel_ds[base]["fast"]
            if fsel["active"]:
                rc = verify.plain_loop_fast_correction(
                    tr_ids, tr_qvec, y_train, b_tr, te_ids, te_qvec, fsel["beta"], fsel["tau"]
                )
                fast_corrs[base] = fsel["alpha"] * rc
            else:
                fast_corrs[base] = np.zeros((n_te, verify.K), dtype=np.float64)
            dl_s = sel_ds[base]["doc_lookup"]["scale"]
            dl_rc = verify.plain_loop_fast_correction(
                tr_ids, tr_qvec, y_train, b_tr, te_ids, te_qvec, 0.0, -1.0
            )
            dl_corrs[base] = dl_s * dl_rc

        cache_inputs[ds] = {
            "doc_ids": doc_ids,
            "splits": splits,
            "split_hashes": {
                sp: {q: verify.sha256_normalized_text(queries[q]) for q in splits[sp]}
                for sp in ("train", "dev", "test")
            },
            "seen": seen,
            "nn_sim": nn_sim,
            "test_ids": te_ids,
            "in_memory": in_memory,
            "test_qrels": {
                q: {doc_ids[d_i]: g for d_i, g in qrels_test[q].items()} for q in splits["test"]
            },
            "selection": sel_ds,
            "base_margins": {
                "logistic": log_te.reshape(n_te, verify.K),
                "sota_cal": sota_te.reshape(n_te, verify.K),
            },
            "fast_corrs": fast_corrs,
            "dl_corrs": dl_corrs,
        }

    _build_study_from_arrays(
        study_dir=study_dir,
        anchors_path=anchors_path,
        counts_spec=counts_spec,
        archives_spec=archives_spec,
        cache_inputs=cache_inputs,
    )
    return study_dir, anchors_path, cache_dir, counts_spec, archives_spec


def test_deep_cache_checks_and_tamperings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    study_dir, anchors_path, cache_dir, counts_spec, archives_spec = _build_tiny_cache_and_study(
        tmp_path
    )
    monkeypatch.setattr(verify, "EXPECTED_COUNTS", counts_spec)
    monkeypatch.setattr(verify, "EXPECTED_ARCHIVES", archives_spec)

    report_path = tmp_path / "deep-report.json"
    code, lines = _run_cli(
        capsys, study_dir, anchors_path, cache_dir=cache_dir, report_path=report_path
    )
    assert code == 0
    assert lines[-1] == "OK"
    all_names = [name for name, _ in (verify.SHALLOW_CHECKS + verify.DEEP_CHECKS)]
    assert lines[:-1] == [f"PASS {name}" for name in all_names]
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["mode"] == "deep"
    assert rep["ok"] is True

    # 1. Tamper margin in margins.npz -> fails cache_fast_recompute
    mpath = cache_dir / "features" / "nfcorpus.margins.npz"
    orig_margins = mpath.read_bytes()
    with np.load(mpath) as mdata:
        mdict = {k: mdata[k].copy() for k in mdata.files}
    mdict["logistic_train"] = mdict["logistic_train"] + 3.0
    np.savez(mpath, **mdict)
    code_m, lines_m = _run_cli(capsys, study_dir, anchors_path, cache_dir=cache_dir)
    assert code_m == 1
    assert any(line.startswith("FAIL cache_fast_recompute:") for line in lines_m)
    mpath.write_bytes(orig_margins)

    # 2. Tamper train_ids in features npz -> fails cache_in_memory
    fpath = cache_dir / "features" / "nfcorpus.npz"
    orig_feat = fpath.read_bytes()
    with np.load(fpath) as fdata:
        fdict = {k: fdata[k].copy() for k in fdata.files}
    fdict["train_ids"][:] = 39
    np.savez(fpath, **fdict)
    code_f, lines_f = _run_cli(capsys, study_dir, anchors_path, cache_dir=cache_dir)
    assert code_f == 1
    assert any(line.startswith("FAIL cache_in_memory:") for line in lines_f)
    fpath.write_bytes(orig_feat)

    # 3. Tamper archive bytes -> fails cache_archives
    zpath = cache_dir / "archives" / "fiqa.zip"
    orig_zip = zpath.read_bytes()
    zpath.write_bytes(orig_zip + b"\x00")
    code_z, lines_z = _run_cli(capsys, study_dir, anchors_path, cache_dir=cache_dir)
    assert code_z == 1
    assert any(line.startswith("FAIL cache_archives:") for line in lines_z)
    zpath.write_bytes(orig_zip)


def test_split_queries_does_not_mutate_inputs() -> None:
    queries = {
        "q_te": "Hello   World",
        "q_tr_dup": "hello world",
        "q_tr_0": "unique alpha",
        "q_tr_1": "unique beta",
        "q_tr_2": "unique gamma",
        "q_tr_3": "unique delta",
        "q_tr_4": "unique epsilon",
    }
    parts = {"train": {"q_tr_dup", "q_tr_0", "q_tr_1", "q_tr_2", "q_tr_3", "q_tr_4"}, "test": {"q_te"}}
    orig_parts = copy.deepcopy(parts)
    splits = verify.split_queries(queries, parts)
    assert parts == orig_parts
    assert splits["test"] == ["q_te"]
    assert "q_tr_dup" not in splits["train"]
    assert "q_tr_dup" not in splits["dev"]
    assert set(splits["train"]).isdisjoint(set(splits["dev"]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
