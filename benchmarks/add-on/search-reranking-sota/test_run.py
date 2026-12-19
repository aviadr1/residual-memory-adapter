"""Tests for benchmarks/add-on/search-reranking-sota/run.py (no torch required)."""

from __future__ import annotations

import builtins
import csv
import gzip
import hashlib
import io
import json
import struct
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run  # noqa: E402
import sota_core  # noqa: E402


def _make_beir_zip(
    path: Path,
    name: str,
    docs: list[tuple[str, str, str]],
    queries: dict[str, str],
    qrels: dict[str, list[tuple[str, str, int]]],
) -> tuple[str, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        corpus_lines = [
            json.dumps({"_id": doc_id, "title": title, "text": text})
            for doc_id, title, text in docs
        ]
        z.writestr(f"{name}/corpus.jsonl", "\n".join(corpus_lines) + "\n")
        query_lines = [
            json.dumps({"_id": qid, "text": text})
            for qid, text in queries.items()
        ]
        z.writestr(f"{name}/queries.jsonl", "\n".join(query_lines) + "\n")
        for split, rows in qrels.items():
            buf = io.StringIO()
            w = csv.writer(buf, delimiter="\t", lineterminator="\n")
            w.writerow(["query-id", "corpus-id", "score"])
            for qid, doc_id, grade in rows:
                w.writerow([qid, doc_id, grade])
            z.writestr(f"{name}/qrels/{split}.tsv", buf.getvalue())
    return run.file_digest(path, "sha256"), run.file_digest(path, "md5")


def _build_synthetic_env(tmp_path: Path) -> dict:
    cache = tmp_path / "cache"
    out = tmp_path / "results"
    k = 12
    d = 4
    n_docs = 15
    docs = [(f"d{i:02d}", f"Title {i}", f"Body text {i}") for i in range(n_docs)]
    rng = np.random.default_rng(123)
    dvec = rng.standard_normal((n_docs, d)).astype(np.float32)
    dvec /= np.linalg.norm(dvec, axis=1, keepdims=True)

    sources = {
        "archives": {},
        "models": {
            "dense": {"name": "dense-m", "revision": "r1", "weights_sha256": "0" * 64},
            "minilm": {"name": "minilm-m", "revision": "r2", "weights_sha256": "1" * 64},
            "sota": {"name": "sota-m", "revision": "r3", "weights_sha256": "2" * 64},
        },
    }

    for ds in sota_core.DATASETS:
        queries = {
            "q_tr1": f"{ds} train query one",
            "q_tr2": f"{ds} train query two",
            "q_dup": f"{ds} test query one",  # overlaps test -> removed from train
            "q_dv1": f"{ds} dev query one",
            "q_te1": f"{ds} test query one",
            "q_te2": f"{ds} test query two",
        }
        qrels = {
            "train": [
                ("q_tr1", "d00", 1),
                ("q_tr2", "d01", 1),
                ("q_dup", "d02", 1),
                ("q_te1", "d05", 1),  # only the test qrels for this qid may survive
            ],
            "dev": [("q_dv1", "d00", 1)],
            "test": [("q_te1", "d00", 2), ("q_te1", "d03", 1), ("q_te2", "d04", 1)],
        }
        sha, md5 = _make_beir_zip(cache / "archives" / f"{ds}.zip", ds, docs, queries, qrels)
        sources["archives"][ds] = {
            "url": f"https://example.invalid/{ds}.zip",
            "sha256": sha,
            "md5": md5,
        }

        splits = {"train": ["q_tr1", "q_tr2"], "dev": ["q_dv1"], "test": ["q_te1", "q_te2"]}
        arrays: dict[str, np.ndarray] = {
            "doc_ids": np.array([x[0] for x in docs], dtype=str),
            "dvec": dvec,
        }
        for sp, qids in splits.items():
            n_q = len(qids)
            qvec = rng.standard_normal((n_q, d)).astype(np.float32)
            qvec /= np.linalg.norm(qvec, axis=1, keepdims=True)
            ids = np.tile(np.arange(k, dtype=np.int64), (n_q, 1))
            dense = np.linspace(0.9, 0.1, k, dtype=np.float64)[None, :].repeat(n_q, axis=0)
            bm25 = np.linspace(5.0, 1.0, k, dtype=np.float64)[None, :].repeat(n_q, axis=0)
            sota = np.linspace(2.0, -1.0, k, dtype=np.float64)[None, :].repeat(n_q, axis=0)
            arrays[f"{sp}_qids"] = np.array(qids, dtype=str)
            arrays[f"{sp}_ids"] = ids
            arrays[f"{sp}_dense"] = dense
            arrays[f"{sp}_bm25"] = bm25
            arrays[f"{sp}_sota"] = sota
            arrays[f"{sp}_qvec"] = qvec
        arrays["test_minilm"] = np.linspace(1.5, -0.5, k, dtype=np.float64)[None, :].repeat(2, axis=0)
        run.atomic_savez(cache / "features" / f"{ds}.npz", **arrays)

        timing = {
            "stages": {
                "corpus_encoding": {"wall_s": 1.0, "cpu_s": 0.5, "device": "cuda", "queries": 0, "pairs": 0, "extrapolated": False},
                "query_encoding_test": {"wall_s": 0.02, "cpu_s": 0.01, "device": "cuda", "queries": 2, "pairs": 0, "extrapolated": False},
                "retrieval_test": {"wall_s": 0.01, "cpu_s": 0.01, "device": "cuda", "queries": 2, "pairs": 0, "extrapolated": False},
                "sota_scoring_train_dev": {"wall_s": 0.5, "cpu_s": 0.2, "device": "cuda", "queries": 3, "pairs": 36, "extrapolated": False},
                "minilm_rerank_test_gpu": {"wall_s": 0.1, "cpu_s": 0.05, "device": "cuda", "queries": 2, "pairs": 24, "extrapolated": False},
                "sota_rerank_test_gpu": {"wall_s": 0.4, "cpu_s": 0.2, "device": "cuda", "queries": 2, "pairs": 24, "extrapolated": False},
                "minilm_rerank_test_cpu": {"wall_s": 2.0, "cpu_s": 4.0, "device": "cpu", "queries": 16, "pairs": 480, "extrapolated": True},
                "sota_rerank_test_cpu": {"wall_s": 8.0, "cpu_s": 16.0, "device": "cpu", "queries": 16, "pairs": 480, "extrapolated": True},
                "bm25_test": {"wall_s": 0.002, "cpu_s": 0.002, "device": "cpu", "queries": 2, "pairs": 24, "extrapolated": False},
            },
            "latency_sample": {
                "qids": ["q_te1", "q_te2"],
                "median_ms": {
                    "shared_first_stage": 15.0,
                    "bm25_cpu": 1.0,
                    "minilm_gpu": 50.0,
                    "minilm_cpu": 125.0,
                    "sota_gpu": 200.0,
                    "sota_cpu": 500.0,
                },
            },
            "memory_bytes": {
                "peak_cuda_minilm": 1000,
                "weights_minilm": 2000,
                "peak_cuda_sota": 3000,
                "weights_sota": 4000,
            },
            "environment": {
                "device": "Synthetic GPU",
                "cpu": "Synthetic CPU",
                "platform": "Synthetic OS",
                "python": "3.12.0",
                "torch_threads": 4,
                "versions": {"numpy": np.__version__},
            },
        }
        run.write_json(cache / "features" / f"{ds}.timing.json", timing)

    anchors_path = tmp_path / "anchors.json"
    anchors_payload = {
        "nfcorpus": {"ndcg10": {"bge": 0.5, "logistic": 0.5, "cross_encoder": 0.5, "knn": 0.5, "rma": 0.5}},
        "scifact": {"ndcg10": {"bge": 0.5, "logistic": 0.5, "cross_encoder": 0.5, "knn": 0.5, "rma": 0.5}},
    }
    run.write_json(anchors_path, anchors_payload)
    return {"cache": cache, "out": out, "sources": sources, "anchors_path": anchors_path}


def _stub_fit_select(feat: dict, rels: dict, splits: dict) -> dict:
    assert not any(k.startswith("test_") for k in feat), "fit_select must not receive test_* arrays"
    assert set(rels) == set(splits["train"] + splits["dev"])
    return {
        base: {
            "fast": {
                "active": True,
                "alpha": 1.0,
                "beta": 10.0,
                "tau": 0.7,
                "dev_base": 0.5,
                "dev_best": 0.55,
                "dev_delta": {"mean": 0.05, "lo": 0.01, "hi": 0.09},
            },
            "hybrid": {
                "active": False,
                "gamma": 0.0,
                "tau_q": 0.7,
                "dev_base": 0.55,
                "dev_best": 0.55,
                "dev_delta": {"mean": 0.0, "lo": 0.0, "hi": 0.0},
            },
            "pair": {"scale": 0.5},
            "knn": {"scale": 0.5},
            "doc_lookup": {"scale": 0.5},
            "ridge": {"C": 0.01},
        }
        for base in ("logistic", "sota_cal")
    }


def _stub_evaluate(feat: dict, rels: dict, splits: dict, selection: dict, prep_timing: dict | None = None) -> dict:
    n_test, k = feat["test_ids"].shape
    n_train = feat["train_ids"].shape[0]
    scores = {}
    per_query = {}
    for arm in sota_core.ARMS:
        if arm == "minilm":
            # All ties -> stable argsort must preserve dense order 0..9
            scores[arm] = np.ones((n_test, k), dtype=np.float64)
        else:
            scores[arm] = feat["test_dense"].copy()
        per_query[arm] = np.full(n_test, 0.5, dtype=np.float64)

    paired = {
        sota_core.comparison_key(a, b): {
            "all": {"mean": 0.01, "lo": 0.0, "hi": 0.02, "wins": 1, "losses": 0},
            "seen": {"mean": 0.01, "lo": 0.0, "hi": 0.02, "wins": 1, "losses": 0},
            "unseen": None,
        }
        for a, b in sota_core.COMPARISONS
    }
    comp_entry = {
        "head_alone": {
            "quality_all": True,
            "quality_seen": True,
            "quality_unseen": None,
            "speedup_gpu": 60.0,
            "speed_ok": True,
            "general_ok": True,
            "seen_ok": True,
        },
        "with_addon": {
            "quality_all": True,
            "quality_seen": True,
            "quality_unseen": None,
            "speedup_gpu": 55.0,
            "speed_ok": True,
            "general_ok": True,
            "seen_ok": True,
        },
        "status": "head_alone_passes",
        "pipeline_pass": True,
        "addon_pass": False,
    }
    sig_base = {
        "promote_only": 0.51,
        "demote_only": 0.49,
        "corrections": {
            "positive": {"candidates": 2, "relevant_rate": 0.5},
            "negative": {"candidates": 1, "relevant_rate": 0.0},
            "zero": {"candidates": n_test * k - 3, "relevant_rate": 0.1},
        },
        "rescued": 1,
        "lost": 0,
        "by_similarity": [],
    }
    sig_sota = dict(sig_base)
    sig_sota["beyond_cross_encoder"] = {"documents": 1, "with_positive_correction": 1}
    summary = {
        "documents": int(len(feat["doc_ids"])),
        "queries": {p: len(splits[p]) for p in ("train", "dev", "test")},
        "train_pairs": int(n_train * k),
        "train_positives": 2,
        "recall30": 1.0,
        "oracle_ndcg10": 1.0,
        "no_positive_retrieved": 0,
        "ndcg10": {arm: 0.5 for arm in sota_core.ARMS},
        "subgroups": {
            "seen": {"queries": n_test, "ndcg10": {arm: 0.5 for arm in sota_core.ARMS}},
            "unseen": {"queries": 0, "ndcg10": None},
        },
        "paired": paired,
        "selection": selection,
        "activation": {
            arm: {"active": arm.endswith("_fast"), "nonzero_candidate_rate": 0.1, "nonzero_query_rate": 0.5}
            for arm in ("logistic_fast", "logistic_hybrid", "sota_cal_fast", "sota_cal_hybrid")
        },
        "win_a": {
            "primary": {"delta": 0.01, "lo": 0.001, "hi": 0.02, "gain_significant": True, "seen_gain_significant": True, "unseen_gain_significant": None, "unseen_drop": None, "unseen_harm_ok": None, "status": "win", "scope": "seen_only_unseen_untested", "pass": True},
            "secondary": {"delta": 0.0, "lo": 0.0, "hi": 0.0, "gain_significant": False, "seen_gain_significant": False, "unseen_gain_significant": None, "unseen_drop": None, "unseen_harm_ok": None, "status": "no_gain_no_harm", "scope": None, "pass": False},
        },
        "win_b": {
            "addon_gain": {"mean": 0.01, "lo": 0.001, "hi": 0.02, "significant": True},
            "vs_minilm": comp_entry,
            "vs_sota": comp_entry,
            "pipeline_pass": True,
            "addon_pass": False,
        },
        "signals": {"logistic_fast": sig_base, "sota_cal_fast": sig_sota},
        "compute": {
            "stages": prep_timing["stages"] if prep_timing else {},
            "per_query_ms": {
                "shared_first_stage": 15.0,
                "minilm_gpu": 50.0,
                "sota_gpu": 200.0,
                "minilm_cpu": 125.0,
                "sota_cpu": 500.0,
                "logistic_cpu": 0.5,
                "logistic_fast_cpu": 0.6,
                "fast_adapter_cpu": 0.1,
                "pair_cpu": 2.0,
            },
            "latency_sample": {"queries": 16, "median_ms": {}},
            "speedup": {
                "logistic_vs_minilm_gpu": 100.0,
                "logistic_vs_sota_gpu": 400.0,
                "logistic_fast_vs_minilm_gpu": 83.3,
                "logistic_fast_vs_sota_gpu": 333.3,
                "logistic_fast_vs_minilm_cpu": 208.3,
                "logistic_fast_vs_sota_cpu": 833.3,
                "minilm_gpu_vs_cpu": 2.5,
                "sota_gpu_vs_cpu": 2.5,
                "fast_adapter_vs_pair": 20.0,
                "end_to_end_logistic_fast_vs_minilm_gpu": 4.2,
                "end_to_end_logistic_fast_vs_sota_gpu": 13.8,
            },
            "memory_bytes": {
                "peak_cuda_minilm": 1000,
                "peak_cuda_sota": 3000,
                "weights_minilm": 2000,
                "weights_sota": 4000,
                "doc_memory": 500,
                "pair_memory": 5000,
            },
        },
    }
    return {
        "summary": summary,
        "scores": scores,
        "per_query": per_query,
        "seen": np.ones(n_test, dtype=bool),
        "corrections": {
            "logistic_fast": np.zeros((n_test, k), dtype=np.float64),
            "sota_cal_fast": np.zeros((n_test, k), dtype=np.float64),
        },
        "in_memory": np.ones((n_test, k), dtype=bool),
        "nn_sim": np.full(n_test, 0.85, dtype=np.float64),
        "ablations": {col: np.full(n_test, 0.5, dtype=np.float64) for col in run.ABLATION_COLS},
        "margins": {
            "y_train": np.zeros(n_train * k, dtype=np.int64),
            "logistic_train": np.zeros(n_train * k, dtype=np.float64),
            "logistic_test": np.zeros(n_test * k, dtype=np.float64),
            "sota_cal_train": np.zeros(n_train * k, dtype=np.float64),
            "sota_cal_test": np.zeros(n_test * k, dtype=np.float64),
        },
    }


def test_import_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name.split(".")[0] in {"torch", "transformers"}:
            raise ImportError(f"Blocked import of {name}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.delitem(sys.modules, "run", raising=False)
    import importlib

    mod = importlib.import_module("run")
    assert hasattr(mod, "main")


def test_prepare_missing_cuda_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    rc = run.main(["prepare", "--cache", str(tmp_path / "cache")])
    assert rc == 2
    assert "CUDA" in capsys.readouterr().err


def test_bad_archive_hash_raises(tmp_path: Path) -> None:
    p = tmp_path / "bad.zip"
    p.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run.download_file("https://example.invalid/bad.zip", p, sha256="0" * 64)
    with pytest.raises(ValueError, match="MD5 mismatch"):
        run.download_file(
            "https://example.invalid/bad.zip",
            p,
            sha256=run.file_digest(p, "sha256"),
            md5="0" * 32,
        )


def test_selection_guard_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "results"
    rc_missing = run.main(["evaluate", "--cache", str(tmp_path / "cache"), "--out", str(out)])
    assert rc_missing == 2
    assert "Missing selection" in capsys.readouterr().err

    run.write_json(out / "selection.json", {"protocol_sha256": "deadbeef", "datasets": {}})
    rc_mismatch = run.main(["evaluate", "--cache", str(tmp_path / "cache"), "--out", str(out)])
    assert rc_mismatch == 2
    assert "protocol_sha256" in capsys.readouterr().err


def test_select_evaluate_csv_json_and_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    env = _build_synthetic_env(tmp_path)
    monkeypatch.setattr(run, "load_sources", lambda study_dir=run.HERE: env["sources"])
    monkeypatch.setattr(sota_core, "fit_select", _stub_fit_select, raising=False)
    monkeypatch.setattr(sota_core, "evaluate", _stub_evaluate, raising=False)

    assert run.main(["select", "--cache", str(env["cache"]), "--out", str(env["out"])]) == 0
    sel_bytes = (env["out"] / "selection.json").read_bytes()
    assert b"\r\n" not in sel_bytes and sel_bytes.endswith(b"\n")
    sel = json.loads(sel_bytes.decode("utf-8"))
    assert sel["protocol_sha256"] == run.text_sha256(HERE / "protocol.md")
    assert set(sel["grids"]) == {"ALPHAS", "BETAS", "TAUS", "LAMBDA", "RIDGE_C"}
    assert set(sel["datasets"]) == set(sota_core.DATASETS)

    assert (
        run.main(
            [
                "evaluate",
                "--cache",
                str(env["cache"]),
                "--out",
                str(env["out"]),
                "--anchors",
                str(env["anchors_path"]),
            ]
        )
        == 0
    )

    res_bytes = (env["out"] / "results.json").read_bytes()
    assert b"\r\n" not in res_bytes and res_bytes.endswith(b"\n")
    res = json.loads(res_bytes.decode("utf-8"))
    assert res["schema_version"] == 1
    assert res["selection_sha256"] == run.text_sha256(env["out"] / "selection.json")
    assert res["datasets"]["nfcorpus"]["removed_overlaps"] == {"train": 2, "dev": 0}
    data = run.load_beir_data(env["cache"], "nfcorpus", env["sources"])
    assert data["rels"]["q_te1"] == {0: 2, 3: 1}
    assert res["datasets"]["fiqa"]["anchors"] is None
    assert res["datasets"]["nfcorpus"]["anchors"]["bge"] == pytest.approx(0.0)

    # Verify margins saved to cache
    for ds in sota_core.DATASETS:
        mpath = env["cache"] / "features" / f"{ds}.margins.npz"
        assert mpath.exists()
        with np.load(mpath) as mz:
            assert set(mz.files) == {
                "y_train",
                "logistic_train",
                "logistic_test",
                "sota_cal_train",
                "sota_cal_test",
            }

    # Verify all 5 .csv.gz files: mtime 0, LF, headers, float formatting, stable tie-breaking
    csv_files = [
        "per_query.csv.gz",
        "rankings.csv.gz",
        "test_qrels.csv.gz",
        "splits.csv.gz",
        "corrections.csv.gz",
    ]
    for fname in csv_files:
        raw_gz = (env["out"] / fname).read_bytes()
        mtime = struct.unpack("<I", raw_gz[4:8])[0]
        assert mtime == 0, f"{fname} gzip mtime must be 0"
        text = gzip.decompress(raw_gz).decode("utf-8")
        assert "\r\n" not in text
        assert "np.float64" not in text

    with gzip.open(env["out"] / "rankings.csv.gz", "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    minilm_rows = [r for r in rows if r["arm"] == "minilm" and r["dataset"] == "nfcorpus"]
    assert minilm_rows[0]["top10"] == " ".join(f"d{i:02d}" for i in range(10))

    with gzip.open(env["out"] / "splits.csv.gz", "rt", encoding="utf-8") as f:
        srows = list(csv.DictReader(f))
    expected_hash = hashlib.sha256(
        sota_core.normalize_text("nfcorpus test query one").encode("utf-8")
    ).hexdigest()
    nf_te1 = [r for r in srows if r["dataset"] == "nfcorpus" and r["qid"] == "q_te1"]
    assert len(nf_te1) == 1 and nf_te1[0]["text_sha256"] == expected_hash

    # Tables determinism without torch
    study_dir = tmp_path / "study"
    (study_dir / "results").mkdir(parents=True)
    (study_dir / "results" / "results.json").write_bytes(res_bytes)
    capsys.readouterr()
    assert run.main(["tables", "--dir", str(study_dir)]) == 0
    out1 = capsys.readouterr().out
    assert run.main(["tables", "--dir", str(study_dir)]) == 0
    out2 = capsys.readouterr().out
    assert out1 == out2
    for heading in (
        "### Headline nDCG@10",
        "### Paired bootstrap 95% intervals",
        "### Seen and unseen subgroups",
        "### Win A and Win B verdicts",
        "### Compute and speed-ups",
        "### Selection and activation",
        "### Post-hoc signals",
    ):
        assert heading in out1


def test_anchors_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    env = _build_synthetic_env(tmp_path)
    monkeypatch.setattr(run, "load_sources", lambda study_dir=run.HERE: env["sources"])

    class DummyHead:
        def decision_function(self, x: np.ndarray) -> np.ndarray:
            return x[:, 0]

    monkeypatch.setattr(
        sota_core,
        "base_features",
        lambda dense, bm25: np.column_stack([dense.ravel(), bm25.ravel()]),
        raising=False,
    )
    monkeypatch.setattr(sota_core, "fit_head", lambda x, y: DummyHead(), raising=False)

    # First run against anchors=0.5 should flag since synthetic ndcg10 is 1.0
    rc_flag = run.main(
        ["anchors", "--cache", str(env["cache"]), "--anchors", str(env["anchors_path"])]
    )
    assert rc_flag == 1
    out_flag = capsys.readouterr().out
    assert "FLAG" in out_flag

    # Update anchors to match actual synthetic ndcg10 -> should exit 0 with OK
    exact = {}
    for ds in run.ANCHOR_DATASETS:
        data = run.load_beir_data(env["cache"], ds, env["sources"], include_labels=True)
        feat = run.load_feat(env["cache"], ds, include_test=True)
        gains, ideal = sota_core.judgments(data["splits"]["test"], feat["test_ids"], data["rels"])
        val = float(sota_core.ndcg_at_10(feat["test_dense"], gains, ideal).mean())
        mval = float(sota_core.ndcg_at_10(feat["test_minilm"], gains, ideal).mean())
        exact[ds] = {"ndcg10": {"bge": val, "logistic": val, "cross_encoder": mval}}
    run.write_json(env["anchors_path"], exact)
    rc_ok = run.main(
        ["anchors", "--cache", str(env["cache"]), "--anchors", str(env["anchors_path"])]
    )
    assert rc_ok == 0
    out_ok = capsys.readouterr().out
    assert "FLAG" not in out_ok and "OK" in out_ok


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
