"""Independent offline and cache verifier for search-reranking-sota."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_ANCHORS = HERE.parent / "search-reranking" / "results" / "results.json"

K = 30
LAMBDA = 0.5
BOOT_DRAWS = 10000
BOOT_SEED = 42
HARM_TOLERANCE = 0.002
MIN_SPEEDUP = 50.0
SOTA_RATIO = 0.99
TOL = 1e-9
ANCHOR_TOL = 0.003
MAX_FILE_BYTES = 8 * 1024 * 1024

DATASETS = ("nfcorpus", "scifact", "fiqa")

ARMS = (
    "bge",
    "minilm",
    "sota",
    "logistic",
    "logistic_ridge",
    "logistic_knn",
    "logistic_doc_lookup",
    "logistic_pair",
    "logistic_fast",
    "logistic_hybrid",
    "sota_cal",
    "sota_cal_ridge",
    "sota_cal_knn",
    "sota_cal_doc_lookup",
    "sota_cal_pair",
    "sota_cal_fast",
    "sota_cal_hybrid",
)

ABLATION_COLS = (
    "logistic_fast_promote_only",
    "logistic_fast_demote_only",
    "sota_cal_fast_promote_only",
    "sota_cal_fast_demote_only",
)


def _build_comparisons() -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    for base in ("logistic", "sota_cal"):
        for suffix in ("ridge", "knn", "doc_lookup", "pair", "fast", "hybrid"):
            pairs.append((f"{base}_{suffix}", base))
        pairs.append((f"{base}_fast", f"{base}_ridge"))
        pairs.append((f"{base}_fast", f"{base}_knn"))
        pairs.append((f"{base}_fast", f"{base}_doc_lookup"))
        pairs.append((f"{base}_hybrid", f"{base}_fast"))
        pairs.append((f"{base}_hybrid", f"{base}_pair"))
    pairs.extend(
        [
            ("logistic", "bge"),
            ("sota", "minilm"),
            ("sota_cal", "sota"),
            ("logistic_fast", "minilm"),
            ("logistic_fast", "sota"),
            ("logistic_fast", "sota_cal"),
            ("sota_cal_fast", "logistic_fast"),
        ]
    )
    return tuple(pairs)


COMPARISONS = _build_comparisons()
COMPARISON_KEYS = tuple(f"{a}__minus__{b}" for a, b in COMPARISONS)

REQUIRED_STAGES = (
    "corpus_encoding",
    "query_encoding_test",
    "retrieval_test",
    "sota_scoring_train_dev",
    "minilm_rerank_test_gpu",
    "sota_rerank_test_gpu",
    "minilm_rerank_test_cpu",
    "sota_rerank_test_cpu",
    "bm25_test",
    "logistic_fit",
    "sota_cal_fit",
    "logistic_score_test",
    "sota_cal_score_test",
    "doc_memory_fit",
    "fast_score_test_logistic",
    "fast_score_test_sota_cal",
    "pair_memory_fit",
    "pair_score_test",
)

PER_QUERY_MS_KEYS = (
    "shared_first_stage",
    "minilm_gpu",
    "sota_gpu",
    "minilm_cpu",
    "sota_cpu",
    "logistic_cpu",
    "logistic_fast_cpu",
    "fast_adapter_cpu",
    "pair_cpu",
)

SPEEDUP_KEYS = (
    "logistic_vs_minilm_gpu",
    "logistic_vs_sota_gpu",
    "logistic_fast_vs_minilm_gpu",
    "logistic_fast_vs_sota_gpu",
    "logistic_fast_vs_minilm_cpu",
    "logistic_fast_vs_sota_cpu",
    "minilm_gpu_vs_cpu",
    "sota_gpu_vs_cpu",
    "fast_adapter_vs_pair",
    "end_to_end_logistic_fast_vs_minilm_gpu",
    "end_to_end_logistic_fast_vs_sota_gpu",
)

MEMORY_BYTES_KEYS = (
    "peak_cuda_minilm",
    "peak_cuda_sota",
    "weights_minilm",
    "weights_sota",
    "doc_memory",
    "pair_memory",
)

EXPECTED_ARCHIVES: dict[str, dict[str, str]] = {
    "nfcorpus": {
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip",
        "sha256": "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b",
        "md5": "a89dba18a62ef92f7d323ec890a0d38d",
    },
    "scifact": {
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
        "sha256": "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
        "md5": "5f7d1de60b170fc8027bb7898e2efca1",
    },
    "fiqa": {
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip",
        "sha256": "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02",
        "md5": "17918ed23cd04fb15047f73e6c3bd9d9",
    },
}

EXPECTED_MODELS: dict[str, dict[str, str]] = {
    "dense": {
        "name": "BAAI/bge-base-en-v1.5",
        "revision": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
        "weights_sha256": "c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7",
    },
    "minilm": {
        "name": "cross-encoder/ms-marco-MiniLM-L6-v2",
        "revision": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
        "weights_sha256": "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae",
    },
    "sota": {
        "name": "BAAI/bge-reranker-v2-m3",
        "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "weights_sha256": "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286",
    },
}

SOTA_FALLBACK_MODEL: dict[str, str] = {
    "name": "BAAI/bge-reranker-large",
    "revision": "55611d7bca2a7133960a6d3b71e083071bbfc312",
    "weights_sha256": "c5ae4e262c60ed2fb507ec587358285377ec36ee0a2e6da029f0534272b06d36",
}

EXPECTED_COUNTS: dict[str, dict[str, int]] = {
    "nfcorpus": {
        "documents": 3633,
        "train": 2582,
        "dev": 323,
        "test": 323,
        "removed_train": 8,
        "removed_dev": 1,
        "seen": 323,
        "unseen": 0,
    },
    "scifact": {
        "documents": 5183,
        "train": 643,
        "dev": 164,
        "test": 300,
        "removed_train": 2,
        "removed_dev": 0,
        "seen": 165,
        "unseen": 135,
    },
    "fiqa": {
        "documents": 57638,
        "train": 5500,
        "dev": 500,
        "test": 648,
        "removed_train": 0,
        "removed_dev": 0,
        "seen": 0,
        "unseen": 648,
    },
}

ANCHOR_ARM_MAP = (
    ("bge", "bge", True),
    ("logistic", "logistic", True),
    ("minilm", "cross_encoder", True),
    ("logistic_knn", "knn", False),
    ("logistic_pair", "rma", False),
)

DISCOUNT = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))
_BOOT_INDEX_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


class CheckError(Exception):
    """Raised when a named verification check fails."""


def _fail(msg: str) -> None:
    raise CheckError(msg)


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _assert_close(got: Any, exp: float, label: str, tol: float = TOL) -> None:
    if not _is_num(got) or not math.isfinite(float(got)):
        _fail(f"{label}: non-finite or non-numeric value {got!r}")
    diff = abs(float(got) - float(exp))
    if diff > tol:
        _fail(f"{label}: got {got!r}, expected {exp!r} (diff={diff:.3e} > {tol:.1e})")


def normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def sha256_normalized_text(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def file_text_sha256(path: Path) -> str:
    if not path.is_file():
        _fail(f"missing file {path}")
    try:
        content = path.read_bytes().decode("utf-8")
    except Exception as exc:
        _fail(f"unreadable UTF-8 file {path}: {exc}")
    normalized = content.replace("\r\n", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def file_binary_hashes(path: Path) -> tuple[str, str]:
    if not path.is_file():
        _fail(f"missing archive {path}")
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    try:
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                sha.update(chunk)
                md5.update(chunk)
    except Exception as exc:
        _fail(f"unreadable archive {path}: {exc}")
    return sha.hexdigest(), md5.hexdigest()


def split_queries_with_removed(
    queries: dict[str, str], parts: dict[str, set[str]]
) -> tuple[dict[str, list[str]], dict[str, int]]:
    work = {k: set(v) for k, v in parts.items()}
    norm = {q: normalize_text(text) for q, text in queries.items()}
    if "dev" not in work:
        carved = {
            q
            for q in work["train"]
            if int(hashlib.sha256(norm[q].encode("utf-8")).hexdigest(), 16) % 5 == 0
        }
        work["dev"] = carved
        work["train"] = work["train"] - carved
    pre_train = len(work["train"])
    pre_dev = len(work["dev"])
    blocked: set[str] = set()
    out: dict[str, list[str]] = {}
    for split_name in ("test", "dev", "train"):
        kept = sorted(q for q in work[split_name] if norm[q] not in blocked)
        out[split_name] = kept
        blocked.update(norm[q] for q in kept)
    removed = {
        "train": pre_train - len(out["train"]),
        "dev": pre_dev - len(out["dev"]),
    }
    return out, removed


def split_queries(
    queries: dict[str, str], parts: dict[str, set[str]]
) -> dict[str, list[str]]:
    splits, _ = split_queries_with_removed(queries, parts)
    return splits


def ndcg10_for_ranking(top10: list[str], qrel: dict[str, int]) -> float:
    pos = sorted((g for g in qrel.values() if g > 0), reverse=True)[:10]
    if not pos:
        return 0.0
    ideal = sum(g * float(DISCOUNT[i]) for i, g in enumerate(pos))
    if ideal <= 0.0:
        return 0.0
    dcg = sum(qrel.get(doc_id, 0) * float(DISCOUNT[i]) for i, doc_id in enumerate(top10[:10]))
    return float(dcg / ideal)


def _boot_indices(n: int, draws: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> np.ndarray:
    key = (n, draws, seed)
    if key not in _BOOT_INDEX_CACHE:
        _BOOT_INDEX_CACHE[key] = np.random.default_rng(seed).integers(n, size=(draws, n))
    return _BOOT_INDEX_CACHE[key]


def paired_bootstrap(
    delta: np.ndarray, draws: int = BOOT_DRAWS, seed: int = BOOT_SEED
) -> dict[str, Any]:
    arr = np.asarray(delta, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("paired_bootstrap requires a non-empty 1D array")
    idx = _boot_indices(int(arr.size), draws=draws, seed=seed)
    sample_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(sample_means, [2.5, 97.5])
    return {
        "mean": float(arr.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "wins": int((arr > 0).sum()),
        "losses": int((arr < 0).sum()),
    }


def _paired_bootstrap_batch(deltas: np.ndarray) -> list[dict[str, Any]]:
    return [paired_bootstrap(delta) for delta in deltas.T]


def compute_win_a(
    delta: dict[str, Any],
    seen_delta: dict[str, Any] | None,
    unseen_delta: dict[str, Any] | None,
) -> dict[str, Any]:
    lo = float(delta["lo"])
    hi = float(delta["hi"])
    gain_sig = bool(lo > 0.0)
    seen_sig = None if seen_delta is None else bool(float(seen_delta["lo"]) > 0.0)
    unseen_sig = None if unseen_delta is None else bool(float(unseen_delta["lo"]) > 0.0)
    unseen_drop = None if unseen_delta is None else float(-float(unseen_delta["mean"]))
    unseen_harm_ok = None if unseen_drop is None else bool(unseen_drop <= HARM_TOLERANCE)

    if hi < 0.0 or unseen_harm_ok is False:
        status = "harm"
    elif lo > 0.0:
        status = "win"
    else:
        status = "no_gain_no_harm"

    passed = status == "win"
    if not passed:
        scope = None
    elif seen_sig is True and unseen_sig is True:
        scope = "seen_and_unseen"
    elif seen_sig is True and unseen_sig is False:
        scope = "seen_only"
    elif seen_sig is True and unseen_sig is None:
        scope = "seen_only_unseen_untested"
    elif unseen_sig is True and seen_sig is not True:
        scope = "unseen_only"
    else:
        scope = "mixed"

    return {
        "delta": float(delta["mean"]),
        "lo": lo,
        "hi": hi,
        "gain_significant": gain_sig,
        "seen_gain_significant": seen_sig,
        "unseen_gain_significant": unseen_sig,
        "unseen_drop": unseen_drop,
        "unseen_harm_ok": unseen_harm_ok,
        "status": status,
        "scope": scope,
        "pass": passed,
    }


def compute_win_b(
    ndcg_all: dict[str, float],
    ndcg_seen: dict[str, float] | None,
    ndcg_unseen: dict[str, float] | None,
    per_query_ms: dict[str, float],
    addon_boot: dict[str, Any],
) -> dict[str, Any]:
    addon_sig = bool(float(addon_boot["lo"]) > 0.0)
    addon_gain = {
        "mean": float(addon_boot["mean"]),
        "lo": float(addon_boot["lo"]),
        "hi": float(addon_boot["hi"]),
        "significant": addon_sig,
    }

    def _quality(arm_val: float, comp_val: float, comp: str) -> bool:
        if comp == "minilm":
            return bool(arm_val - comp_val >= 0.0)
        return bool(arm_val >= SOTA_RATIO * comp_val)

    def _arm_eval(arm: str, cpu_key: str, comp: str) -> dict[str, Any]:
        q_all = _quality(ndcg_all[arm], ndcg_all[comp], comp)
        q_seen = None if ndcg_seen is None else _quality(ndcg_seen[arm], ndcg_seen[comp], comp)
        q_unseen = (
            None if ndcg_unseen is None else _quality(ndcg_unseen[arm], ndcg_unseen[comp], comp)
        )
        sp_gpu = float(per_query_ms[f"{comp}_gpu"]) / float(per_query_ms[cpu_key])
        sp_ok = bool(sp_gpu >= MIN_SPEEDUP)
        gen_ok = bool(sp_ok and q_all and (q_unseen is not False))
        sn_ok = bool(sp_ok and (q_seen is True))
        return {
            "quality_all": q_all,
            "quality_seen": q_seen,
            "quality_unseen": q_unseen,
            "speedup_gpu": sp_gpu,
            "speed_ok": sp_ok,
            "general_ok": gen_ok,
            "seen_ok": sn_ok,
        }

    comp_blocks: dict[str, dict[str, Any]] = {}
    for comp in ("minilm", "sota"):
        head_alone = _arm_eval("logistic", "logistic_cpu", comp)
        with_addon = _arm_eval("logistic_fast", "logistic_fast_cpu", comp)
        if head_alone["general_ok"]:
            status = "head_alone_passes"
        elif with_addon["general_ok"] and addon_sig:
            status = "addon_needed"
        elif with_addon["general_ok"]:
            status = "not_attributable"
        elif with_addon["seen_ok"]:
            status = "seen_only"
        else:
            status = "fails"
        comp_blocks[comp] = {
            "head_alone": head_alone,
            "with_addon": with_addon,
            "status": status,
            "pipeline_pass": bool(head_alone["general_ok"] or with_addon["general_ok"]),
            "addon_pass": bool(status == "addon_needed"),
        }

    return {
        "addon_gain": addon_gain,
        "vs_minilm": comp_blocks["minilm"],
        "vs_sota": comp_blocks["sota"],
        "pipeline_pass": bool(
            comp_blocks["minilm"]["pipeline_pass"] or comp_blocks["sota"]["pipeline_pass"]
        ),
        "addon_pass": bool(
            comp_blocks["minilm"]["addon_pass"] or comp_blocks["sota"]["addon_pass"]
        ),
    }


def _expit(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    pos = arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    ez = np.exp(arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def plain_loop_fast_correction(
    train_ids: np.ndarray,
    train_qvec: np.ndarray,
    y_train: np.ndarray,
    margin_train: np.ndarray,
    test_ids: np.ndarray,
    test_qvec: np.ndarray,
    beta: float,
    tau: float,
    use_f32_sim: bool = False,
) -> np.ndarray:
    n_train, k = train_ids.shape
    n_test, k_test = test_ids.shape
    if k_test != k:
        _fail(f"candidate width mismatch: train k={k}, test k={k_test}")
    y_arr = np.asarray(y_train, dtype=np.float64)
    m_arr = np.asarray(margin_train, dtype=np.float64)
    if y_arr.shape != (n_train * k,) or m_arr.shape != (n_train * k,):
        _fail("y_train or margin_train shape mismatch")

    p = _expit(m_arr)
    e = y_arr - p
    h = p * (1.0 - p)

    buckets: dict[int, list[tuple[int, float, float]]] = {}
    flat_ids = train_ids.ravel()
    for idx in range(flat_ids.size):
        doc = int(flat_ids[idx])
        buckets.setdefault(doc, []).append((idx // k, float(e[idx]), float(h[idx])))

    if use_f32_sim:
        tr_q = np.asarray(train_qvec, dtype=np.float32)
        te_q = np.asarray(test_qvec, dtype=np.float32)
        sim_mat = te_q @ tr_q.T
    else:
        tr_q64 = np.asarray(train_qvec, dtype=np.float64)
        te_q64 = np.asarray(test_qvec, dtype=np.float64)
        sim_mat = None

    out = np.zeros((n_test, k), dtype=np.float64)
    beta_f = float(beta)
    tau_f = float(tau)
    for i in range(n_test):
        if sim_mat is not None:
            sims = [float(v) for v in sim_mat[i]]
        else:
            sims = (te_q64[i] @ tr_q64.T).tolist()
        for j in range(k):
            rows = buckets.get(int(test_ids[i, j]))
            if not rows:
                continue
            num = 0.0
            den = 0.0
            matched = False
            for train_q_idx, er, hr in rows:
                s = sims[train_q_idx]
                if s > 1.0:
                    s = 1.0
                elif s < -1.0:
                    s = -1.0
                if s >= tau_f:
                    matched = True
                    w = math.exp(beta_f * (s - 1.0))
                    num += w * er
                    den += w * hr
            if matched:
                out[i, j] = num / (LAMBDA + den)
    return out


class StudyBundle:
    """Lazy, cached loader for study artifacts in --dir."""

    def __init__(self, study_dir: Path, anchors_path: Path, cache_dir: Path | None = None):
        self.study_dir = study_dir
        self.results_dir = study_dir / "results"
        self.anchors_path = anchors_path
        self.cache_dir = cache_dir
        self._json_cache: dict[Path, Any] = {}
        self._csv_cache: dict[str, Any] = {}
        self._zip_cache: dict[str, dict[str, Any]] = {}

    def load_json(self, path: Path) -> Any:
        if path not in self._json_cache:
            if not path.is_file():
                _fail(f"missing file {path}")
            try:
                raw = path.read_bytes().decode("utf-8")
                self._json_cache[path] = json.loads(raw)
            except Exception as exc:
                _fail(f"unreadable JSON {path}: {exc}")
        return self._json_cache[path]

    @property
    def results(self) -> dict[str, Any]:
        obj = self.load_json(self.results_dir / "results.json")
        if not isinstance(obj, dict):
            _fail("results.json top-level must be an object")
        return obj

    @property
    def selection_file(self) -> dict[str, Any]:
        obj = self.load_json(self.results_dir / "selection.json")
        if not isinstance(obj, dict):
            _fail("selection.json top-level must be an object")
        return obj

    @property
    def sources(self) -> dict[str, Any]:
        obj = self.load_json(self.study_dir / "sources.json")
        if not isinstance(obj, dict):
            _fail("sources.json top-level must be an object")
        return obj

    @property
    def anchors_file(self) -> dict[str, Any]:
        obj = self.load_json(self.anchors_path)
        if not isinstance(obj, dict):
            _fail("anchors JSON top-level must be an object")
        return obj

    def read_csv_gz(self, filename: str) -> tuple[list[str], list[list[str]]]:
        if filename not in self._csv_cache:
            path = self.results_dir / filename
            if not path.is_file():
                _fail(f"missing file {path}")
            try:
                with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
                    reader = csv.reader(fh)
                    header = next(reader, None)
                    if header is None:
                        _fail(f"empty CSV {path}")
                    rows = list(reader)
            except CheckError:
                raise
            except Exception as exc:
                _fail(f"unreadable gzip CSV {path}: {exc}")
            self._csv_cache[filename] = (header, rows)
        return self._csv_cache[filename]

    def per_query_data(self) -> dict[str, dict[str, Any]]:
        if "parsed_per_query" in self._csv_cache:
            return self._csv_cache["parsed_per_query"]
        header, rows = self.read_csv_gz("per_query.csv.gz")
        expected_header = ["dataset", "qid", "seen", "nn_sim", *ARMS, *ABLATION_COLS]
        if header != expected_header:
            _fail(f"per_query.csv.gz bad header: {header!r}")
        by_ds: dict[str, list[list[str]]] = {ds: [] for ds in DATASETS}
        ds_order_seen: list[str] = []
        last_ds: str | None = None
        for row in rows:
            if len(row) != len(expected_header):
                _fail("per_query.csv.gz row width mismatch")
            ds = row[0]
            if ds not in by_ds:
                _fail(f"per_query.csv.gz unknown dataset {ds!r}")
            if ds != last_ds:
                if ds in ds_order_seen:
                    _fail(f"per_query.csv.gz dataset {ds} rows not contiguous")
                ds_order_seen.append(ds)
                last_ds = ds
            by_ds[ds].append(row)
        if tuple(ds_order_seen) != DATASETS:
            _fail(f"per_query.csv.gz dataset order {ds_order_seen!r} != {list(DATASETS)!r}")

        parsed: dict[str, dict[str, Any]] = {}
        col_idx = {name: i for i, name in enumerate(expected_header)}
        for ds in DATASETS:
            ds_rows = by_ds[ds]
            qids = [r[1] for r in ds_rows]
            if qids != sorted(qids) or len(set(qids)) != len(qids):
                _fail(f"per_query.csv.gz {ds}: qids must be unique and sorted ascending")
            seen_vals: list[int] = []
            for r in ds_rows:
                if r[2] not in ("0", "1"):
                    _fail(f"per_query.csv.gz {ds}: invalid seen flag {r[2]!r}")
                seen_vals.append(int(r[2]))
            try:
                nn_sim = np.array([float(r[3]) for r in ds_rows], dtype=np.float64)
                cols: dict[str, np.ndarray] = {}
                for col in (*ARMS, *ABLATION_COLS):
                    ci = col_idx[col]
                    cols[col] = np.array([float(r[ci]) for r in ds_rows], dtype=np.float64)
            except ValueError as exc:
                _fail(f"per_query.csv.gz {ds}: invalid float value: {exc}")
            parsed[ds] = {
                "qids": qids,
                "seen": np.array(seen_vals, dtype=bool),
                "nn_sim": nn_sim,
                "cols": cols,
            }
        self._csv_cache["parsed_per_query"] = parsed
        return parsed

    def rankings_data(self) -> dict[str, dict[str, dict[str, list[str]]]]:
        if "parsed_rankings" in self._csv_cache:
            return self._csv_cache["parsed_rankings"]
        header, rows = self.read_csv_gz("rankings.csv.gz")
        if header != ["dataset", "arm", "qid", "top10"]:
            _fail(f"rankings.csv.gz bad header: {header!r}")
        out: dict[str, dict[str, dict[str, list[str]]]] = {
            ds: {arm: {} for arm in ARMS} for ds in DATASETS
        }
        for row in rows:
            if len(row) != 4:
                _fail("rankings.csv.gz row width mismatch")
            ds, arm, qid, top10_str = row
            if ds not in out or arm not in out[ds]:
                _fail(f"rankings.csv.gz unknown dataset/arm ({ds!r}, {arm!r})")
            if qid in out[ds][arm]:
                _fail(f"rankings.csv.gz duplicate row for ({ds}, {arm}, {qid})")
            docs = top10_str.split(" ") if top10_str else []
            if len(docs) != 10 or len(set(docs)) != 10 or any(not d for d in docs):
                _fail(f"rankings.csv.gz ({ds}, {arm}, {qid}) top10 must have 10 unique doc_ids")
            out[ds][arm][qid] = docs
        self._csv_cache["parsed_rankings"] = out
        return out

    def test_qrels_data(self) -> dict[str, dict[str, dict[str, int]]]:
        if "parsed_qrels" in self._csv_cache:
            return self._csv_cache["parsed_qrels"]
        header, rows = self.read_csv_gz("test_qrels.csv.gz")
        if header != ["dataset", "qid", "doc_id", "grade"]:
            _fail(f"test_qrels.csv.gz bad header: {header!r}")
        out: dict[str, dict[str, dict[str, int]]] = {ds: {} for ds in DATASETS}
        for row in rows:
            if len(row) != 4:
                _fail("test_qrels.csv.gz row width mismatch")
            ds, qid, doc_id, grade_str = row
            if ds not in out:
                _fail(f"test_qrels.csv.gz unknown dataset {ds!r}")
            try:
                grade = int(grade_str)
            except ValueError as exc:
                _fail(f"test_qrels.csv.gz invalid integer grade {grade_str!r}: {exc}")
            q_map = out[ds].setdefault(qid, {})
            if doc_id in q_map:
                _fail(f"test_qrels.csv.gz duplicate ({ds}, {qid}, {doc_id})")
            q_map[doc_id] = grade
        self._csv_cache["parsed_qrels"] = out
        return out

    def splits_data(self) -> dict[str, dict[str, list[tuple[str, str]]]]:
        if "parsed_splits" in self._csv_cache:
            return self._csv_cache["parsed_splits"]
        header, rows = self.read_csv_gz("splits.csv.gz")
        if header != ["dataset", "split", "qid", "text_sha256"]:
            _fail(f"splits.csv.gz bad header: {header!r}")
        out: dict[str, dict[str, list[tuple[str, str]]]] = {
            ds: {"train": [], "dev": [], "test": []} for ds in DATASETS
        }
        for row in rows:
            if len(row) != 4:
                _fail("splits.csv.gz row width mismatch")
            ds, sp, qid, sha = row
            if ds not in out or sp not in out[ds]:
                _fail(f"splits.csv.gz invalid dataset/split ({ds!r}, {sp!r})")
            if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                _fail(f"splits.csv.gz invalid sha256 {sha!r}")
            out[ds][sp].append((qid, sha))
        self._csv_cache["parsed_splits"] = out
        return out

    def corrections_data(self) -> dict[str, dict[str, dict[str, Any]]]:
        if "parsed_corrections" in self._csv_cache:
            return self._csv_cache["parsed_corrections"]
        header, rows = self.read_csv_gz("corrections.csv.gz")
        expected = [
            "dataset",
            "qid",
            "rank",
            "doc_id",
            "in_memory",
            "logistic_fast",
            "sota_cal_fast",
        ]
        if header != expected:
            _fail(f"corrections.csv.gz bad header: {header!r}")
        raw_by_q: dict[str, dict[str, dict[int, tuple[str, int, float, float]]]] = {
            ds: {} for ds in DATASETS
        }
        for row in rows:
            if len(row) != 7:
                _fail("corrections.csv.gz row width mismatch")
            ds, qid, rank_s, doc_id, in_mem_s, lf_s, sf_s = row
            if ds not in raw_by_q:
                _fail(f"corrections.csv.gz unknown dataset {ds!r}")
            if in_mem_s not in ("0", "1"):
                _fail(f"corrections.csv.gz invalid in_memory {in_mem_s!r}")
            try:
                rank = int(rank_s)
                lf = float(lf_s)
                sf = float(sf_s)
            except ValueError as exc:
                _fail(f"corrections.csv.gz invalid numeric value: {exc}")
            if not (0 <= rank < K):
                _fail(f"corrections.csv.gz rank out of [0, {K - 1}]: {rank}")
            q_bucket = raw_by_q[ds].setdefault(qid, {})
            if rank in q_bucket:
                _fail(f"corrections.csv.gz duplicate rank {rank} for ({ds}, {qid})")
            q_bucket[rank] = (doc_id, int(in_mem_s), lf, sf)

        out: dict[str, dict[str, dict[str, Any]]] = {ds: {} for ds in DATASETS}
        for ds in DATASETS:
            for qid, rmap in raw_by_q[ds].items():
                if len(rmap) != K:
                    _fail(f"corrections.csv.gz ({ds}, {qid}) has {len(rmap)} ranks, expected {K}")
                ordered = [rmap[r] for r in range(K)]
                doc_ids = [t[0] for t in ordered]
                if len(set(doc_ids)) != K:
                    _fail(f"corrections.csv.gz ({ds}, {qid}) duplicate candidate doc_id")
                out[ds][qid] = {
                    "doc_ids": doc_ids,
                    "in_memory": np.array([t[1] for t in ordered], dtype=np.int64),
                    "logistic_fast": np.array([t[2] for t in ordered], dtype=np.float64),
                    "sota_cal_fast": np.array([t[3] for t in ordered], dtype=np.float64),
                }
        self._csv_cache["parsed_corrections"] = out
        return out

    def load_beir_zip(self, ds: str) -> dict[str, Any]:
        if ds in self._zip_cache:
            return self._zip_cache[ds]
        if self.cache_dir is None:
            _fail("cache_dir not set")
        zpath = self.cache_dir / "archives" / f"{ds}.zip"
        if not zpath.is_file():
            _fail(f"missing cached archive {zpath}")
        try:
            with zipfile.ZipFile(zpath) as zf:
                names = set(zf.namelist())
                corpus_name = f"{ds}/corpus.jsonl"
                queries_name = f"{ds}/queries.jsonl"
                if corpus_name not in names or queries_name not in names:
                    _fail(f"{zpath} missing {corpus_name} or {queries_name}")
                doc_ids: list[str] = []
                doc_to_idx: dict[str, int] = {}
                with zf.open(corpus_name) as cf:
                    for raw_line in cf:
                        line = raw_line.decode("utf-8").strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        did = str(obj["_id"])
                        if did in doc_to_idx:
                            _fail(f"{zpath} duplicate corpus _id {did!r}")
                        doc_to_idx[did] = len(doc_ids)
                        doc_ids.append(did)
                queries: dict[str, str] = {}
                with zf.open(queries_name) as qf:
                    for raw_line in qf:
                        line = raw_line.decode("utf-8").strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        queries[str(obj["_id"])] = str(obj["text"])
                parts: dict[str, set[str]] = {}
                split_qrels: dict[str, dict[str, dict[int, int]]] = {}
                for part in ("train", "dev", "test"):
                    qname = f"{ds}/qrels/{part}.tsv"
                    if qname not in names:
                        continue
                    qset: set[str] = set()
                    pmap: dict[str, dict[int, int]] = {}
                    lines = zf.read(qname).decode("utf-8").splitlines()
                    reader = csv.reader(lines, delimiter="\t")
                    hdr = next(reader, None)
                    if hdr is None:
                        _fail(f"{zpath} empty qrels {qname}")
                    for row in reader:
                        if not row:
                            continue
                        qid, did, grade_s = row[0], row[1], row[2]
                        if did not in doc_to_idx:
                            _fail(f"{zpath} {qname} unknown doc_id {did!r}")
                        qset.add(qid)
                        pmap.setdefault(qid, {})[doc_to_idx[did]] = int(grade_s)
                    parts[part] = qset
                    split_qrels[part] = pmap
        except CheckError:
            raise
        except Exception as exc:
            _fail(f"failed reading archive {zpath}: {exc}")

        parsed = {
            "doc_ids": doc_ids,
            "doc_to_idx": doc_to_idx,
            "queries": queries,
            "parts": parts,
            "split_qrels": split_qrels,
        }
        self._zip_cache[ds] = parsed
        return parsed


def _require_keys(obj: Any, keys: tuple[str, ...] | set[str], ctx: str, exact: bool = False) -> None:
    if not isinstance(obj, dict):
        _fail(f"{ctx}: expected dict, got {type(obj).__name__}")
    req = set(keys)
    got = set(obj.keys())
    missing = sorted(req - got)
    if missing:
        _fail(f"{ctx}: missing keys {missing}")
    if exact and got != req:
        extra = sorted(got - req)
        _fail(f"{ctx}: unexpected extra keys {extra}")


def _check_selection_block_schema(sel: Any, ctx: str) -> None:
    _require_keys(sel, ("logistic", "sota_cal"), ctx, exact=True)
    for base in ("logistic", "sota_cal"):
        bsel = sel[base]
        _require_keys(
            bsel, ("fast", "hybrid", "pair", "knn", "doc_lookup", "ridge"), f"{ctx}.{base}", exact=True
        )
        _require_keys(
            bsel["fast"],
            ("active", "alpha", "beta", "tau", "dev_base", "dev_best", "dev_delta"),
            f"{ctx}.{base}.fast",
        )
        _require_keys(bsel["fast"]["dev_delta"], ("mean", "lo", "hi"), f"{ctx}.{base}.fast.dev_delta")
        _require_keys(
            bsel["hybrid"],
            ("active", "gamma", "tau_q", "dev_base", "dev_best", "dev_delta"),
            f"{ctx}.{base}.hybrid",
        )
        _require_keys(
            bsel["hybrid"]["dev_delta"], ("mean", "lo", "hi"), f"{ctx}.{base}.hybrid.dev_delta"
        )
        _require_keys(bsel["pair"], ("scale",), f"{ctx}.{base}.pair")
        _require_keys(bsel["knn"], ("scale",), f"{ctx}.{base}.knn")
        _require_keys(bsel["doc_lookup"], ("scale",), f"{ctx}.{base}.doc_lookup")
        _require_keys(bsel["ridge"], ("C",), f"{ctx}.{base}.ridge")


def check_schema(bundle: StudyBundle) -> None:
    required_files = [
        bundle.study_dir / "protocol.md",
        bundle.study_dir / "sources.json",
        bundle.study_dir / "sota_core.py",
        bundle.study_dir / "run.py",
        bundle.results_dir / "results.json",
        bundle.results_dir / "selection.json",
        bundle.results_dir / "per_query.csv.gz",
        bundle.results_dir / "rankings.csv.gz",
        bundle.results_dir / "test_qrels.csv.gz",
        bundle.results_dir / "splits.csv.gz",
        bundle.results_dir / "corrections.csv.gz",
    ]
    for fpath in required_files:
        if not fpath.is_file():
            _fail(f"missing required file {fpath}")
        if fpath.stat().st_size > MAX_FILE_BYTES:
            _fail(f"file exceeds 8 MB limit: {fpath}")

    res = bundle.results
    _require_keys(
        res,
        (
            "schema_version",
            "protocol_sha256",
            "selection_sha256",
            "code_sha256",
            "sources_sha256",
            "environment",
            "models",
            "datasets",
        ),
        "results",
    )
    if not _is_int(res["schema_version"]) or res["schema_version"] != 1:
        _fail(f"schema_version must be 1, got {res['schema_version']!r}")
    _require_keys(res["code_sha256"], ("sota_core.py", "run.py"), "code_sha256", exact=True)
    _require_keys(
        res["environment"],
        ("device", "cpu", "platform", "python", "blas_threads", "torch_threads", "versions"),
        "environment",
    )
    if not isinstance(res["environment"]["versions"], dict):
        _fail("environment.versions must be a dict")
    _require_keys(res["models"], ("dense", "minilm", "sota"), "models", exact=True)
    for mkey in ("dense", "minilm", "sota"):
        _require_keys(
            res["models"][mkey], ("name", "revision", "weights_sha256"), f"models.{mkey}", exact=True
        )

    sel_file = bundle.selection_file
    _require_keys(sel_file, ("protocol_sha256", "grids", "datasets"), "selection.json")
    if not isinstance(sel_file["grids"], dict):
        _fail("selection.json grids must be a dict")
    _require_keys(sel_file["datasets"], DATASETS, "selection.json.datasets", exact=True)
    for ds in DATASETS:
        _check_selection_block_schema(sel_file["datasets"][ds], f"selection.json.datasets.{ds}")

    _require_keys(res["datasets"], DATASETS, "results.datasets", exact=True)
    for ds in DATASETS:
        blk = res["datasets"][ds]
        ctx = f"datasets.{ds}"
        _require_keys(
            blk,
            (
                "archive_sha256",
                "archive_md5",
                "documents",
                "queries",
                "removed_overlaps",
                "train_pairs",
                "train_positives",
                "recall30",
                "oracle_ndcg10",
                "no_positive_retrieved",
                "ndcg10",
                "subgroups",
                "paired",
                "selection",
                "activation",
                "win_a",
                "win_b",
                "signals",
                "anchors",
                "compute",
            ),
            ctx,
        )
        _require_keys(blk["queries"], ("train", "dev", "test"), f"{ctx}.queries", exact=True)
        _require_keys(
            blk["removed_overlaps"], ("train", "dev"), f"{ctx}.removed_overlaps", exact=True
        )
        _require_keys(blk["ndcg10"], ARMS, f"{ctx}.ndcg10", exact=True)
        _require_keys(blk["subgroups"], ("seen", "unseen"), f"{ctx}.subgroups", exact=True)
        for sg in ("seen", "unseen"):
            sg_blk = blk["subgroups"][sg]
            _require_keys(sg_blk, ("queries", "ndcg10"), f"{ctx}.subgroups.{sg}", exact=True)
            if not _is_int(sg_blk["queries"]) or sg_blk["queries"] < 0:
                _fail(f"{ctx}.subgroups.{sg}.queries invalid")
            if sg_blk["queries"] == 0:
                if sg_blk["ndcg10"] is not None:
                    _fail(f"{ctx}.subgroups.{sg}.ndcg10 must be null when queries==0")
            else:
                _require_keys(sg_blk["ndcg10"], ARMS, f"{ctx}.subgroups.{sg}.ndcg10", exact=True)

        _require_keys(blk["paired"], COMPARISON_KEYS, f"{ctx}.paired", exact=True)
        for ckey in COMPARISON_KEYS:
            p_entry = blk["paired"][ckey]
            _require_keys(p_entry, ("all", "seen", "unseen"), f"{ctx}.paired.{ckey}", exact=True)
            for gname in ("all", "seen", "unseen"):
                gval = p_entry[gname]
                if gname != "all" and blk["subgroups"][gname]["queries"] == 0:
                    if gval is not None:
                        _fail(f"{ctx}.paired.{ckey}.{gname} must be null for empty group")
                else:
                    _require_keys(
                        gval,
                        ("mean", "lo", "hi", "wins", "losses"),
                        f"{ctx}.paired.{ckey}.{gname}",
                        exact=True,
                    )

        _check_selection_block_schema(blk["selection"], f"{ctx}.selection")
        _require_keys(
            blk["activation"],
            ("logistic_fast", "logistic_hybrid", "sota_cal_fast", "sota_cal_hybrid"),
            f"{ctx}.activation",
            exact=True,
        )
        for akey in ("logistic_fast", "logistic_hybrid", "sota_cal_fast", "sota_cal_hybrid"):
            _require_keys(
                blk["activation"][akey],
                ("active", "nonzero_candidate_rate", "nonzero_query_rate"),
                f"{ctx}.activation.{akey}",
                exact=True,
            )

        _require_keys(blk["win_a"], ("primary", "secondary"), f"{ctx}.win_a", exact=True)
        for wkey in ("primary", "secondary"):
            _require_keys(
                blk["win_a"][wkey],
                (
                    "delta",
                    "lo",
                    "hi",
                    "gain_significant",
                    "seen_gain_significant",
                    "unseen_gain_significant",
                    "unseen_drop",
                    "unseen_harm_ok",
                    "status",
                    "scope",
                    "pass",
                ),
                f"{ctx}.win_a.{wkey}",
                exact=True,
            )

        wb = blk["win_b"]
        if isinstance(wb, dict) and "pass" in wb:
            _fail(f"{ctx}.win_b must not contain key 'pass'")
        _require_keys(
            wb,
            ("addon_gain", "vs_minilm", "vs_sota", "pipeline_pass", "addon_pass"),
            f"{ctx}.win_b",
            exact=True,
        )
        _require_keys(
            wb["addon_gain"], ("mean", "lo", "hi", "significant"), f"{ctx}.win_b.addon_gain"
        )
        for ckey in ("vs_minilm", "vs_sota"):
            cblk = wb[ckey]
            _require_keys(
                cblk,
                ("head_alone", "with_addon", "status", "pipeline_pass", "addon_pass"),
                f"{ctx}.win_b.{ckey}",
                exact=True,
            )
            for sub in ("head_alone", "with_addon"):
                _require_keys(
                    cblk[sub],
                    (
                        "quality_all",
                        "quality_seen",
                        "quality_unseen",
                        "speedup_gpu",
                        "speed_ok",
                        "general_ok",
                        "seen_ok",
                    ),
                    f"{ctx}.win_b.{ckey}.{sub}",
                    exact=True,
                )

        _require_keys(blk["signals"], ("logistic_fast", "sota_cal_fast"), f"{ctx}.signals", exact=True)
        for sarm in ("logistic_fast", "sota_cal_fast"):
            sblk = blk["signals"][sarm]
            _require_keys(
                sblk,
                ("promote_only", "demote_only", "corrections", "rescued", "lost", "by_similarity"),
                f"{ctx}.signals.{sarm}",
            )
            _require_keys(
                sblk["corrections"],
                ("positive", "negative", "zero"),
                f"{ctx}.signals.{sarm}.corrections",
                exact=True,
            )
            for bname in ("positive", "negative", "zero"):
                _require_keys(
                    sblk["corrections"][bname],
                    ("candidates", "relevant_rate"),
                    f"{ctx}.signals.{sarm}.corrections.{bname}",
                    exact=True,
                )
            bins = sblk["by_similarity"]
            if not isinstance(bins, list) or len(bins) != 4:
                _fail(f"{ctx}.signals.{sarm}.by_similarity must have 4 bins")
            for bi, bdict in enumerate(bins):
                _require_keys(
                    bdict,
                    ("queries", "nn_sim_min", "nn_sim_max", "base", "arm", "delta"),
                    f"{ctx}.signals.{sarm}.by_similarity[{bi}]",
                    exact=True,
                )
        if "beyond_cross_encoder" not in blk["signals"]["sota_cal_fast"] or not isinstance(
            blk["signals"]["sota_cal_fast"]["beyond_cross_encoder"], dict
        ):
            _fail(f"{ctx}.signals.sota_cal_fast.beyond_cross_encoder missing")
        _require_keys(
            blk["signals"]["sota_cal_fast"]["beyond_cross_encoder"],
            ("documents", "with_positive_correction"),
            f"{ctx}.signals.sota_cal_fast.beyond_cross_encoder",
            exact=True,
        )

        if ds == "fiqa":
            if blk["anchors"] is not None:
                _fail("datasets.fiqa.anchors must be null")
        else:
            _require_keys(
                blk["anchors"],
                tuple(a for a, _, _ in ANCHOR_ARM_MAP),
                f"{ctx}.anchors",
            )

        comp = blk["compute"]
        _require_keys(
            comp,
            ("stages", "per_query_ms", "latency_sample", "speedup", "memory_bytes"),
            f"{ctx}.compute",
        )
        _require_keys(comp["stages"], REQUIRED_STAGES, f"{ctx}.compute.stages")
        for st_name, st_val in comp["stages"].items():
            _require_keys(
                st_val,
                ("wall_s", "cpu_s", "device", "queries", "pairs", "extrapolated"),
                f"{ctx}.compute.stages.{st_name}",
            )
        _require_keys(comp["per_query_ms"], PER_QUERY_MS_KEYS, f"{ctx}.compute.per_query_ms")
        _require_keys(
            comp["latency_sample"], ("queries", "median_ms"), f"{ctx}.compute.latency_sample"
        )
        if comp["latency_sample"]["queries"] != 16 or not _is_int(comp["latency_sample"]["queries"]):
            _fail(f"{ctx}.compute.latency_sample.queries must be int 16")
        _require_keys(
            comp["latency_sample"]["median_ms"],
            PER_QUERY_MS_KEYS,
            f"{ctx}.compute.latency_sample.median_ms",
        )
        _require_keys(comp["speedup"], SPEEDUP_KEYS, f"{ctx}.compute.speedup")
        _require_keys(comp["memory_bytes"], MEMORY_BYTES_KEYS, f"{ctx}.compute.memory_bytes")

    bundle.per_query_data()
    bundle.rankings_data()
    bundle.test_qrels_data()
    bundle.splits_data()
    bundle.corrections_data()


def _walk_finite(obj: Any, path: str) -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            _fail(f"non-finite number at {path}: {obj!r}")
        return
    if isinstance(obj, list):
        for i, item in enumerate(obj):
            _walk_finite(item, f"{path}[{i}]")
        return
    if isinstance(obj, dict):
        for k, val in obj.items():
            _walk_finite(val, f"{path}.{k}")
        return
    _fail(f"unexpected type at {path}: {type(obj).__name__}")


def _require_bool(val: Any, ctx: str, nullable: bool = False) -> None:
    if nullable and val is None:
        return
    if not isinstance(val, bool):
        _fail(f"{ctx}: expected bool, got {val!r} ({type(val).__name__})")


def _require_pos_num(val: Any, ctx: str, allow_zero: bool = False) -> None:
    if not _is_num(val) or not math.isfinite(float(val)):
        _fail(f"{ctx}: expected finite number, got {val!r}")
    fval = float(val)
    if allow_zero:
        if fval < 0.0:
            _fail(f"{ctx}: expected >= 0, got {val!r}")
    elif fval <= 0.0:
        _fail(f"{ctx}: expected > 0, got {val!r}")


def check_finite(bundle: StudyBundle) -> None:
    res = bundle.results
    sel_file = bundle.selection_file
    _walk_finite(res, "results")
    _walk_finite(sel_file, "selection.json")

    pq = bundle.per_query_data()
    corr = bundle.corrections_data()
    for ds in DATASETS:
        if not np.isfinite(pq[ds]["nn_sim"]).all():
            _fail(f"per_query.csv.gz {ds}.nn_sim has non-finite values")
        for col, arr in pq[ds]["cols"].items():
            if not np.isfinite(arr).all():
                _fail(f"per_query.csv.gz {ds}.{col} has non-finite values")
        for qid, cdata in corr[ds].items():
            if not np.isfinite(cdata["logistic_fast"]).all() or not np.isfinite(
                cdata["sota_cal_fast"]
            ).all():
                _fail(f"corrections.csv.gz ({ds}, {qid}) has non-finite values")

        for base in ("logistic", "sota_cal"):
            _require_bool(
                sel_file["datasets"][ds][base]["fast"]["active"],
                f"selection.json.{ds}.{base}.fast.active",
            )
            _require_bool(
                sel_file["datasets"][ds][base]["hybrid"]["active"],
                f"selection.json.{ds}.{base}.hybrid.active",
            )

        blk = res["datasets"][ds]
        ctx = f"datasets.{ds}"
        seen_empty = blk["subgroups"]["seen"]["queries"] == 0
        unseen_empty = blk["subgroups"]["unseen"]["queries"] == 0

        for num_field in ("recall30", "oracle_ndcg10"):
            if not _is_num(blk[num_field]) or not (0.0 <= float(blk[num_field]) <= 1.0):
                _fail(f"{ctx}.{num_field} must be number in [0, 1], got {blk[num_field]!r}")
        for arm in ARMS:
            if not _is_num(blk["ndcg10"][arm]):
                _fail(f"{ctx}.ndcg10.{arm} must be numeric, not {blk['ndcg10'][arm]!r}")

        for base in ("logistic", "sota_cal"):
            _require_bool(blk["selection"][base]["fast"]["active"], f"{ctx}.selection.{base}.fast.active")
            _require_bool(
                blk["selection"][base]["hybrid"]["active"], f"{ctx}.selection.{base}.hybrid.active"
            )
        for akey, ablk in blk["activation"].items():
            _require_bool(ablk["active"], f"{ctx}.activation.{akey}.active")
            for rkey in ("nonzero_candidate_rate", "nonzero_query_rate"):
                if not _is_num(ablk[rkey]) or not (0.0 <= float(ablk[rkey]) <= 1.0):
                    _fail(f"{ctx}.activation.{akey}.{rkey} must be in [0, 1]")

        for wkey in ("primary", "secondary"):
            wa = blk["win_a"][wkey]
            _require_bool(wa["gain_significant"], f"{ctx}.win_a.{wkey}.gain_significant")
            _require_bool(
                wa["seen_gain_significant"],
                f"{ctx}.win_a.{wkey}.seen_gain_significant",
                nullable=seen_empty,
            )
            _require_bool(
                wa["unseen_gain_significant"],
                f"{ctx}.win_a.{wkey}.unseen_gain_significant",
                nullable=unseen_empty,
            )
            _require_bool(
                wa["unseen_harm_ok"], f"{ctx}.win_a.{wkey}.unseen_harm_ok", nullable=unseen_empty
            )
            _require_bool(wa["pass"], f"{ctx}.win_a.{wkey}.pass")

        wb = blk["win_b"]
        _require_bool(wb["addon_gain"]["significant"], f"{ctx}.win_b.addon_gain.significant")
        _require_bool(wb["pipeline_pass"], f"{ctx}.win_b.pipeline_pass")
        _require_bool(wb["addon_pass"], f"{ctx}.win_b.addon_pass")
        for ckey in ("vs_minilm", "vs_sota"):
            cblk = wb[ckey]
            _require_bool(cblk["pipeline_pass"], f"{ctx}.win_b.{ckey}.pipeline_pass")
            _require_bool(cblk["addon_pass"], f"{ctx}.win_b.{ckey}.addon_pass")
            for sub in ("head_alone", "with_addon"):
                sblk = cblk[sub]
                _require_bool(sblk["quality_all"], f"{ctx}.win_b.{ckey}.{sub}.quality_all")
                _require_bool(
                    sblk["quality_seen"],
                    f"{ctx}.win_b.{ckey}.{sub}.quality_seen",
                    nullable=seen_empty,
                )
                _require_bool(
                    sblk["quality_unseen"],
                    f"{ctx}.win_b.{ckey}.{sub}.quality_unseen",
                    nullable=unseen_empty,
                )
                _require_pos_num(sblk["speedup_gpu"], f"{ctx}.win_b.{ckey}.{sub}.speedup_gpu")
                _require_bool(sblk["speed_ok"], f"{ctx}.win_b.{ckey}.{sub}.speed_ok")
                _require_bool(sblk["general_ok"], f"{ctx}.win_b.{ckey}.{sub}.general_ok")
                _require_bool(sblk["seen_ok"], f"{ctx}.win_b.{ckey}.{sub}.seen_ok")

        comp = blk["compute"]
        for st_name, st_val in comp["stages"].items():
            _require_pos_num(st_val["wall_s"], f"{ctx}.compute.stages.{st_name}.wall_s")
            _require_pos_num(
                st_val["cpu_s"], f"{ctx}.compute.stages.{st_name}.cpu_s", allow_zero=True
            )
            if not isinstance(st_val["device"], str) or not st_val["device"]:
                _fail(f"{ctx}.compute.stages.{st_name}.device must be non-empty str")
            for qk in ("queries", "pairs"):
                qv = st_val[qk]
                if qv is not None and (not _is_int(qv) or qv < 0):
                    _fail(f"{ctx}.compute.stages.{st_name}.{qk} must be int>=0 or null")
            _require_bool(st_val["extrapolated"], f"{ctx}.compute.stages.{st_name}.extrapolated")

        for k_ms in PER_QUERY_MS_KEYS:
            _require_pos_num(comp["per_query_ms"][k_ms], f"{ctx}.compute.per_query_ms.{k_ms}")
        for k_med, v_med in comp["latency_sample"]["median_ms"].items():
            _require_pos_num(v_med, f"{ctx}.compute.latency_sample.median_ms.{k_med}")
        for k_sp in SPEEDUP_KEYS:
            _require_pos_num(comp["speedup"][k_sp], f"{ctx}.compute.speedup.{k_sp}")
        for k_mb in MEMORY_BYTES_KEYS:
            if not _is_int(comp["memory_bytes"][k_mb]) or comp["memory_bytes"][k_mb] <= 0:
                _fail(
                    f"{ctx}.compute.memory_bytes.{k_mb} must be int > 0, "
                    f"got {comp['memory_bytes'][k_mb]!r}"
                )


def check_hashes(bundle: StudyBundle) -> None:
    res = bundle.results
    sel_file = bundle.selection_file

    proto_sha = file_text_sha256(bundle.study_dir / "protocol.md")
    sel_sha = file_text_sha256(bundle.results_dir / "selection.json")
    src_sha = file_text_sha256(bundle.study_dir / "sources.json")
    core_sha = file_text_sha256(bundle.study_dir / "sota_core.py")
    run_sha = file_text_sha256(bundle.study_dir / "run.py")

    if res.get("protocol_sha256") != proto_sha:
        _fail(f"results.protocol_sha256 mismatch: {res.get('protocol_sha256')!r} != {proto_sha!r}")
    if sel_file.get("protocol_sha256") != proto_sha:
        _fail(
            f"selection.json.protocol_sha256 mismatch: "
            f"{sel_file.get('protocol_sha256')!r} != {proto_sha!r}"
        )
    if res.get("selection_sha256") != sel_sha:
        _fail(f"results.selection_sha256 mismatch: {res.get('selection_sha256')!r} != {sel_sha!r}")
    if res.get("sources_sha256") != src_sha:
        _fail(f"results.sources_sha256 mismatch: {res.get('sources_sha256')!r} != {src_sha!r}")

    code_sha = res.get("code_sha256")
    if not isinstance(code_sha, dict):
        _fail("results.code_sha256 must be a dict")
    if code_sha.get("sota_core.py") != core_sha:
        _fail(
            f"code_sha256['sota_core.py'] mismatch: "
            f"{code_sha.get('sota_core.py')!r} != {core_sha!r}"
        )
    if code_sha.get("run.py") != run_sha:
        _fail(f"code_sha256['run.py'] mismatch: {code_sha.get('run.py')!r} != {run_sha!r}")

    sel_datasets = sel_file.get("datasets")
    if not isinstance(sel_datasets, dict):
        _fail("selection.json datasets must be a dict")
    for ds in DATASETS:
        res_sel = res.get("datasets", {}).get(ds, {}).get("selection")
        file_sel = sel_datasets.get(ds)
        if res_sel != file_sel:
            _fail(f"datasets.{ds}.selection does not match selection.json")


def _model_pin_tuple(m: Any, ctx: str) -> tuple[str, str, str]:
    if not isinstance(m, dict):
        _fail(f"{ctx}: expected dict")
    return (str(m.get("name")), str(m.get("revision")), str(m.get("weights_sha256")))


def check_pins(bundle: StudyBundle) -> None:
    res = bundle.results
    src = bundle.sources
    _require_keys(src, ("archives", "models"), "sources.json")
    _require_keys(src["archives"], DATASETS, "sources.json.archives", exact=True)
    _require_keys(src["models"], ("dense", "minilm", "sota"), "sources.json.models", exact=True)

    for ds in DATASETS:
        exp_arch = EXPECTED_ARCHIVES[ds]
        s_arch = src["archives"][ds]
        _require_keys(s_arch, ("url", "sha256", "md5"), f"sources.json.archives.{ds}")
        for k in ("url", "sha256", "md5"):
            if s_arch[k] != exp_arch[k]:
                _fail(f"sources.json.archives.{ds}.{k} mismatch: {s_arch[k]!r} != {exp_arch[k]!r}")
        blk = res["datasets"][ds]
        if blk.get("archive_sha256") != exp_arch["sha256"]:
            _fail(f"results.datasets.{ds}.archive_sha256 mismatch")
        if blk.get("archive_md5") != exp_arch["md5"]:
            _fail(f"results.datasets.{ds}.archive_md5 mismatch")

    for mkey in ("dense", "minilm"):
        exp_tup = _model_pin_tuple(EXPECTED_MODELS[mkey], f"expected.{mkey}")
        src_tup = _model_pin_tuple(src["models"][mkey], f"sources.models.{mkey}")
        res_tup = _model_pin_tuple(res["models"][mkey], f"results.models.{mkey}")
        if src_tup != exp_tup:
            _fail(f"sources.json models.{mkey} pin mismatch: {src_tup!r} != {exp_tup!r}")
        if res_tup != exp_tup:
            _fail(f"results.json models.{mkey} pin mismatch: {res_tup!r} != {exp_tup!r}")

    src_sota = _model_pin_tuple(src["models"]["sota"], "sources.models.sota")
    res_sota = _model_pin_tuple(res["models"]["sota"], "results.models.sota")
    if src_sota != res_sota:
        _fail(f"sota model pin differs between sources.json and results.json: {src_sota} vs {res_sota}")

    prim_sota = _model_pin_tuple(EXPECTED_MODELS["sota"], "expected.sota")
    fb_sota = _model_pin_tuple(SOTA_FALLBACK_MODEL, "fallback.sota")
    if src_sota == prim_sota:
        return
    if src_sota == fb_sota:
        proto_path = bundle.study_dir / "protocol.md"
        if not proto_path.is_file():
            _fail(f"missing file {proto_path}")
        proto_text = proto_path.read_bytes().decode("utf-8")
        for needle in (
            SOTA_FALLBACK_MODEL["name"],
            SOTA_FALLBACK_MODEL["revision"],
            SOTA_FALLBACK_MODEL["weights_sha256"],
        ):
            if needle not in proto_text:
                _fail(f"fallback sota model used without recording {needle!r} in protocol.md")
        return
    _fail(f"sota model pin {src_sota!r} matches neither primary nor fallback contract pin")


def check_counts(bundle: StudyBundle) -> None:
    res = bundle.results
    pq = bundle.per_query_data()
    rankings = bundle.rankings_data()
    splits = bundle.splits_data()
    corr = bundle.corrections_data()

    for ds in DATASETS:
        exp = EXPECTED_COUNTS[ds]
        blk = res["datasets"][ds]
        ctx = f"datasets.{ds}"
        if blk["documents"] != exp["documents"]:
            _fail(f"{ctx}.documents: got {blk['documents']}, expected {exp['documents']}")
        for sp in ("train", "dev", "test"):
            if blk["queries"][sp] != exp[sp]:
                _fail(f"{ctx}.queries.{sp}: got {blk['queries'][sp]}, expected {exp[sp]}")
        if blk["removed_overlaps"]["train"] != exp["removed_train"]:
            _fail(f"{ctx}.removed_overlaps.train mismatch")
        if blk["removed_overlaps"]["dev"] != exp["removed_dev"]:
            _fail(f"{ctx}.removed_overlaps.dev mismatch")
        if blk["train_pairs"] != exp["train"] * K:
            _fail(f"{ctx}.train_pairs: got {blk['train_pairs']}, expected {exp['train'] * K}")
        if not _is_int(blk["train_positives"]) or not (
            0 <= blk["train_positives"] <= blk["train_pairs"]
        ):
            _fail(f"{ctx}.train_positives out of range: {blk['train_positives']!r}")
        if not _is_int(blk["no_positive_retrieved"]) or not (
            0 <= blk["no_positive_retrieved"] <= exp["test"]
        ):
            _fail(f"{ctx}.no_positive_retrieved out of range")

        if blk["subgroups"]["seen"]["queries"] != exp["seen"]:
            _fail(
                f"{ctx}.subgroups.seen.queries: got {blk['subgroups']['seen']['queries']}, "
                f"expected {exp['seen']}"
            )
        if blk["subgroups"]["unseen"]["queries"] != exp["unseen"]:
            _fail(
                f"{ctx}.subgroups.unseen.queries: got {blk['subgroups']['unseen']['queries']}, "
                f"expected {exp['unseen']}"
            )

        qids = pq[ds]["qids"]
        if len(qids) != exp["test"]:
            _fail(f"per_query.csv.gz {ds}: got {len(qids)} rows, expected {exp['test']}")
        n_seen_csv = int(pq[ds]["seen"].sum())
        n_unseen_csv = int((~pq[ds]["seen"]).sum())
        if n_seen_csv != exp["seen"] or n_unseen_csv != exp["unseen"]:
            _fail(
                f"per_query.csv.gz {ds} seen/unseen {n_seen_csv}/{n_unseen_csv} "
                f"!= {exp['seen']}/{exp['unseen']}"
            )

        qset = set(qids)
        for arm in ARMS:
            if set(rankings[ds][arm].keys()) != qset:
                _fail(f"rankings.csv.gz ({ds}, {arm}) qids mismatch per_query.csv.gz")
        if set(corr[ds].keys()) != qset:
            _fail(f"corrections.csv.gz {ds} qids mismatch per_query.csv.gz")
        for sp in ("train", "dev", "test"):
            if len(splits[ds][sp]) != exp[sp]:
                _fail(
                    f"splits.csv.gz ({ds}, {sp}): got {len(splits[ds][sp])}, expected {exp[sp]}"
                )


def check_splits_no_leak(bundle: StudyBundle) -> None:
    res = bundle.results
    splits = bundle.splits_data()
    pq = bundle.per_query_data()

    for ds in DATASETS:
        qcounts = res["datasets"][ds]["queries"]
        split_hashes: dict[str, set[str]] = {}
        split_qids: dict[str, set[str]] = {}
        for sp in ("train", "dev", "test"):
            rows = splits[ds][sp]
            if len(rows) != qcounts[sp]:
                _fail(
                    f"splits.csv.gz ({ds}, {sp}) count {len(rows)} != results.queries.{sp} {qcounts[sp]}"
                )
            qlist = [q for q, _ in rows]
            if len(set(qlist)) != len(qlist):
                _fail(f"splits.csv.gz ({ds}, {sp}) has duplicate qids")
            split_qids[sp] = set(qlist)
            split_hashes[sp] = {sha for _, sha in rows}

        if split_qids["test"] != set(pq[ds]["qids"]):
            _fail(f"splits.csv.gz ({ds}, test) qids do not match per_query.csv.gz")
        for a, b in (("test", "train"), ("test", "dev"), ("dev", "train")):
            overlap_q = split_qids[a] & split_qids[b]
            if overlap_q:
                _fail(f"{ds}: qid shared between {a} and {b}: {sorted(overlap_q)[0]}")
            overlap_h = split_hashes[a] & split_hashes[b]
            if overlap_h:
                _fail(f"{ds}: text_sha256 shared between {a} and {b}: {sorted(overlap_h)[0]}")


def check_ndcg_recompute(bundle: StudyBundle) -> None:
    pq = bundle.per_query_data()
    rankings = bundle.rankings_data()
    qrels = bundle.test_qrels_data()
    corr = bundle.corrections_data()

    for ds in DATASETS:
        qids = pq[ds]["qids"]
        ds_qrels = qrels[ds]
        for qi, qid in enumerate(qids):
            cand_set = set(corr[ds][qid]["doc_ids"])
            qrel = ds_qrels.get(qid, {})
            for arm in ARMS:
                top10 = rankings[ds][arm][qid]
                if not set(top10).issubset(cand_set):
                    _fail(f"rankings.csv.gz ({ds}, {arm}, {qid}) contains doc outside top-{K} list")
                recomputed = ndcg10_for_ranking(top10, qrel)
                recorded = float(pq[ds]["cols"][arm][qi])
                _assert_close(recorded, recomputed, f"ndcg10({ds}, {arm}, {qid})")


def check_aggregates(bundle: StudyBundle) -> None:
    res = bundle.results
    pq = bundle.per_query_data()

    for ds in DATASETS:
        blk = res["datasets"][ds]
        seen_mask = pq[ds]["seen"]
        unseen_mask = ~seen_mask
        n_seen = int(seen_mask.sum())
        n_unseen = int(unseen_mask.sum())

        for arm in ARMS:
            vals = pq[ds]["cols"][arm]
            _assert_close(blk["ndcg10"][arm], float(vals.mean()), f"{ds}.ndcg10.{arm}")
            if n_seen == 0:
                if blk["subgroups"]["seen"]["ndcg10"] is not None:
                    _fail(f"{ds}.subgroups.seen.ndcg10 must be null")
            else:
                _assert_close(
                    blk["subgroups"]["seen"]["ndcg10"][arm],
                    float(vals[seen_mask].mean()),
                    f"{ds}.subgroups.seen.ndcg10.{arm}",
                )
            if n_unseen == 0:
                if blk["subgroups"]["unseen"]["ndcg10"] is not None:
                    _fail(f"{ds}.subgroups.unseen.ndcg10 must be null")
            else:
                _assert_close(
                    blk["subgroups"]["unseen"]["ndcg10"][arm],
                    float(vals[unseen_mask].mean()),
                    f"{ds}.subgroups.unseen.ndcg10.{arm}",
                )


def _compare_boot_dict(got: Any, exp: dict[str, Any], ctx: str) -> None:
    if not isinstance(got, dict):
        _fail(f"{ctx}: expected bootstrap dict, got {got!r}")
    for fkey in ("mean", "lo", "hi"):
        _assert_close(got.get(fkey), exp[fkey], f"{ctx}.{fkey}")
    for ikey in ("wins", "losses"):
        if not _is_int(got.get(ikey)) or got[ikey] != exp[ikey]:
            _fail(f"{ctx}.{ikey}: got {got.get(ikey)!r}, expected {exp[ikey]}")


def check_bootstrap(bundle: StudyBundle) -> None:
    res = bundle.results
    pq = bundle.per_query_data()

    for ds in DATASETS:
        paired = res["datasets"][ds]["paired"]
        seen_mask = pq[ds]["seen"]
        unseen_mask = ~seen_mask
        cols = pq[ds]["cols"]

        d_mat = np.column_stack([cols[a] - cols[b] for a, b in COMPARISONS])
        all_boots = _paired_bootstrap_batch(d_mat)
        has_seen = int(seen_mask.sum()) > 0
        has_unseen = int(unseen_mask.sum()) > 0
        seen_boots = _paired_bootstrap_batch(d_mat[seen_mask]) if has_seen else None
        unseen_boots = _paired_bootstrap_batch(d_mat[unseen_mask]) if has_unseen else None

        for j, (a, b) in enumerate(COMPARISONS):
            ckey = f"{a}__minus__{b}"
            entry = paired[ckey]
            _compare_boot_dict(entry["all"], all_boots[j], f"{ds}.paired.{ckey}.all")

            if not has_seen:
                if entry["seen"] is not None:
                    _fail(f"{ds}.paired.{ckey}.seen must be null")
            else:
                assert seen_boots is not None
                _compare_boot_dict(entry["seen"], seen_boots[j], f"{ds}.paired.{ckey}.seen")

            if not has_unseen:
                if entry["unseen"] is not None:
                    _fail(f"{ds}.paired.{ckey}.unseen must be null")
            else:
                assert unseen_boots is not None
                _compare_boot_dict(entry["unseen"], unseen_boots[j], f"{ds}.paired.{ckey}.unseen")


def _recompute_per_query_ms_and_speedup(
    stages: dict[str, Any], n_test: int
) -> tuple[dict[str, float], dict[str, float]]:
    def s(name: str) -> float:
        return float(stages[name]["wall_s"])

    n_f = float(n_test)
    logistic_cpu = 1000.0 * (s("bm25_test") + s("logistic_score_test")) / n_f
    fast_adapter_cpu = 1000.0 * s("fast_score_test_logistic") / n_f
    pq_ms = {
        "shared_first_stage": 1000.0 * (s("query_encoding_test") + s("retrieval_test")) / n_f,
        "minilm_gpu": 1000.0 * s("minilm_rerank_test_gpu") / n_f,
        "sota_gpu": 1000.0 * s("sota_rerank_test_gpu") / n_f,
        "minilm_cpu": 1000.0 * s("minilm_rerank_test_cpu") / 16.0,
        "sota_cpu": 1000.0 * s("sota_rerank_test_cpu") / 16.0,
        "logistic_cpu": logistic_cpu,
        "fast_adapter_cpu": fast_adapter_cpu,
        "logistic_fast_cpu": logistic_cpu + fast_adapter_cpu,
        "pair_cpu": 1000.0 * s("pair_score_test") / n_f,
    }
    speedup = {
        "logistic_vs_minilm_gpu": pq_ms["minilm_gpu"] / pq_ms["logistic_cpu"],
        "logistic_vs_sota_gpu": pq_ms["sota_gpu"] / pq_ms["logistic_cpu"],
        "logistic_fast_vs_minilm_gpu": pq_ms["minilm_gpu"] / pq_ms["logistic_fast_cpu"],
        "logistic_fast_vs_sota_gpu": pq_ms["sota_gpu"] / pq_ms["logistic_fast_cpu"],
        "logistic_fast_vs_minilm_cpu": pq_ms["minilm_cpu"] / pq_ms["logistic_fast_cpu"],
        "logistic_fast_vs_sota_cpu": pq_ms["sota_cpu"] / pq_ms["logistic_fast_cpu"],
        "minilm_gpu_vs_cpu": pq_ms["minilm_cpu"] / pq_ms["minilm_gpu"],
        "sota_gpu_vs_cpu": pq_ms["sota_cpu"] / pq_ms["sota_gpu"],
        "fast_adapter_vs_pair": pq_ms["pair_cpu"] / pq_ms["fast_adapter_cpu"],
        "end_to_end_logistic_fast_vs_minilm_gpu": (
            (pq_ms["shared_first_stage"] + pq_ms["minilm_gpu"])
            / (pq_ms["shared_first_stage"] + pq_ms["logistic_fast_cpu"])
        ),
        "end_to_end_logistic_fast_vs_sota_gpu": (
            (pq_ms["shared_first_stage"] + pq_ms["sota_gpu"])
            / (pq_ms["shared_first_stage"] + pq_ms["logistic_fast_cpu"])
        ),
    }
    return pq_ms, speedup


def _compare_verdict_tree(got: Any, exp: Any, ctx: str) -> None:
    if exp is None or isinstance(exp, (bool, str)):
        if type(got) is not type(exp) or got != exp:
            _fail(f"{ctx}: got {got!r}, expected {exp!r}")
        return
    if isinstance(exp, float):
        _assert_close(got, exp, ctx)
        return
    if isinstance(exp, dict):
        if not isinstance(got, dict):
            _fail(f"{ctx}: expected dict")
        for k, v in exp.items():
            if k not in got:
                _fail(f"{ctx}: missing key {k!r}")
            _compare_verdict_tree(got[k], v, f"{ctx}.{k}")
        return
    _fail(f"{ctx}: unhandled expected type {type(exp).__name__}")


def check_verdicts(bundle: StudyBundle) -> None:
    res = bundle.results
    pq = bundle.per_query_data()

    for ds in DATASETS:
        blk = res["datasets"][ds]
        comp = blk["compute"]
        n_test = len(pq[ds]["qids"])
        exp_pq_ms, exp_speedup = _recompute_per_query_ms_and_speedup(comp["stages"], n_test)

        for k_ms, v_ms in exp_pq_ms.items():
            _assert_close(comp["per_query_ms"][k_ms], v_ms, f"{ds}.compute.per_query_ms.{k_ms}")
        for k_sp, v_sp in exp_speedup.items():
            _assert_close(comp["speedup"][k_sp], v_sp, f"{ds}.compute.speedup.{k_sp}")

        cols = pq[ds]["cols"]
        seen_mask = pq[ds]["seen"]
        unseen_mask = ~seen_mask
        has_seen = int(seen_mask.sum()) > 0
        has_unseen = int(unseen_mask.sum()) > 0

        for label, arm in (("primary", "sota_cal_fast"), ("secondary", "sota_cal_hybrid")):
            d_all = cols[arm] - cols["sota_cal"]
            b_all = paired_bootstrap(d_all)
            b_seen = paired_bootstrap(d_all[seen_mask]) if has_seen else None
            b_unseen = paired_bootstrap(d_all[unseen_mask]) if has_unseen else None
            exp_wa = compute_win_a(b_all, b_seen, b_unseen)
            _compare_verdict_tree(blk["win_a"][label], exp_wa, f"{ds}.win_a.{label}")

        wb_arms = ("logistic", "logistic_fast", "minilm", "sota")
        ndcg_all = {a: float(cols[a].mean()) for a in wb_arms}
        ndcg_seen = {a: float(cols[a][seen_mask].mean()) for a in wb_arms} if has_seen else None
        ndcg_unseen = (
            {a: float(cols[a][unseen_mask].mean()) for a in wb_arms} if has_unseen else None
        )
        addon_boot = paired_bootstrap(cols["logistic_fast"] - cols["logistic"])
        exp_wb = compute_win_b(ndcg_all, ndcg_seen, ndcg_unseen, exp_pq_ms, addon_boot)
        _compare_verdict_tree(blk["win_b"], exp_wb, f"{ds}.win_b")


def check_signals(bundle: StudyBundle) -> None:
    res = bundle.results
    pq = bundle.per_query_data()
    rankings = bundle.rankings_data()
    qrels = bundle.test_qrels_data()
    corr = bundle.corrections_data()

    for ds in DATASETS:
        sig_block = res["datasets"][ds]["signals"]
        qids = pq[ds]["qids"]
        nn_sim = pq[ds]["nn_sim"]
        cols = pq[ds]["cols"]
        ds_qrels = qrels[ds]

        order = np.argsort(nn_sim, kind="stable")
        bin_indices = np.array_split(order, 4)

        for base, arm in (("logistic", "logistic_fast"), ("sota_cal", "sota_cal_fast")):
            got = sig_block[arm]
            ctx = f"{ds}.signals.{arm}"

            exp_prom = float(cols[f"{arm}_promote_only"].mean())
            exp_dem = float(cols[f"{arm}_demote_only"].mean())
            _assert_close(got["promote_only"], exp_prom, f"{ctx}.promote_only")
            _assert_close(got["demote_only"], exp_dem, f"{ctx}.demote_only")

            c_list: list[np.ndarray] = []
            rel_list: list[np.ndarray] = []
            rescued = 0
            lost = 0
            beyond_docs = 0
            beyond_pos = 0

            for qid in qids:
                qrel = ds_qrels.get(qid, {})
                q_corr = corr[ds][qid]
                c_vals = q_corr[arm]
                doc_ids = q_corr["doc_ids"]
                c_list.append(c_vals)
                rel_list.append(
                    np.array([1 if qrel.get(d, 0) > 0 else 0 for d in doc_ids], dtype=np.float64)
                )

                base_top10 = rankings[ds][base][qid]
                arm_top10 = rankings[ds][arm][qid]
                base_rel = sum(1 for d in base_top10 if qrel.get(d, 0) > 0)
                arm_rel = sum(1 for d in arm_top10 if qrel.get(d, 0) > 0)
                if arm_rel > base_rel:
                    rescued += 1
                elif arm_rel < base_rel:
                    lost += 1

                if arm == "sota_cal_fast":
                    sota_top10 = set(rankings[ds]["sota"][qid])
                    doc_to_c = dict(zip(doc_ids, c_vals.tolist(), strict=True))
                    for d in arm_top10:
                        if d not in sota_top10 and qrel.get(d, 0) > 0:
                            beyond_docs += 1
                            if doc_to_c[d] > 0.0:
                                beyond_pos += 1

            if got["rescued"] != rescued or not _is_int(got["rescued"]):
                _fail(f"{ctx}.rescued: got {got['rescued']!r}, expected {rescued}")
            if got["lost"] != lost or not _is_int(got["lost"]):
                _fail(f"{ctx}.lost: got {got['lost']!r}, expected {lost}")

            all_c = np.concatenate(c_list)
            all_rel = np.concatenate(rel_list)
            masks = {
                "positive": all_c > 0.0,
                "negative": all_c < 0.0,
                "zero": all_c == 0.0,
            }
            for bname, mask in masks.items():
                cnt = int(mask.sum())
                g_bucket = got["corrections"][bname]
                if g_bucket["candidates"] != cnt or not _is_int(g_bucket["candidates"]):
                    _fail(
                        f"{ctx}.corrections.{bname}.candidates: "
                        f"got {g_bucket['candidates']!r}, expected {cnt}"
                    )
                if cnt == 0:
                    if g_bucket["relevant_rate"] is not None:
                        _fail(f"{ctx}.corrections.{bname}.relevant_rate must be null when 0")
                else:
                    exp_rate = float(all_rel[mask].mean())
                    _assert_close(
                        g_bucket["relevant_rate"],
                        exp_rate,
                        f"{ctx}.corrections.{bname}.relevant_rate",
                    )

            base_arr = cols[base]
            arm_arr = cols[arm]
            for bi, bidx in enumerate(bin_indices):
                gbin = got["by_similarity"][bi]
                bctx = f"{ctx}.by_similarity[{bi}]"
                if gbin["queries"] != int(bidx.size) or not _is_int(gbin["queries"]):
                    _fail(f"{bctx}.queries: got {gbin['queries']!r}, expected {int(bidx.size)}")
                _assert_close(gbin["nn_sim_min"], float(nn_sim[bidx].min()), f"{bctx}.nn_sim_min")
                _assert_close(gbin["nn_sim_max"], float(nn_sim[bidx].max()), f"{bctx}.nn_sim_max")
                b_mean = float(base_arr[bidx].mean())
                a_mean = float(arm_arr[bidx].mean())
                d_mean = float((arm_arr[bidx] - base_arr[bidx]).mean())
                _assert_close(gbin["base"], b_mean, f"{bctx}.base")
                _assert_close(gbin["arm"], a_mean, f"{bctx}.arm")
                _assert_close(gbin["delta"], d_mean, f"{bctx}.delta")

            if arm == "sota_cal_fast":
                bce = got["beyond_cross_encoder"]
                if bce["documents"] != beyond_docs or not _is_int(bce["documents"]):
                    _fail(
                        f"{ctx}.beyond_cross_encoder.documents: "
                        f"got {bce['documents']!r}, expected {beyond_docs}"
                    )
                if bce["with_positive_correction"] != beyond_pos or not _is_int(
                    bce["with_positive_correction"]
                ):
                    _fail(
                        f"{ctx}.beyond_cross_encoder.with_positive_correction: "
                        f"got {bce['with_positive_correction']!r}, expected {beyond_pos}"
                    )


def check_inactive_is_identical(bundle: StudyBundle) -> None:
    res = bundle.results
    pq = bundle.per_query_data()
    rankings = bundle.rankings_data()
    corr = bundle.corrections_data()

    for ds in DATASETS:
        blk = res["datasets"][ds]
        sel = blk["selection"]
        act = blk["activation"]
        cols = pq[ds]["cols"]
        qids = pq[ds]["qids"]

        for base in ("logistic", "sota_cal"):
            fast_arm = f"{base}_fast"
            hyb_arm = f"{base}_hybrid"
            fast_active = sel[base]["fast"]["active"]
            hyb_active = sel[base]["hybrid"]["active"]

            if act[fast_arm]["active"] != fast_active:
                _fail(f"{ds}: activation.{fast_arm}.active != selection.{base}.fast.active")
            if act[hyb_arm]["active"] != hyb_active:
                _fail(f"{ds}: activation.{hyb_arm}.active != selection.{base}.hybrid.active")

            if not fast_active:
                if sel[base]["fast"]["alpha"] != 0:
                    _fail(f"{ds}: inactive {fast_arm} has non-zero alpha")
                if not np.array_equal(cols[fast_arm], cols[base]):
                    _fail(f"{ds}: inactive {fast_arm} per_query values differ from {base}")
                for abl in (f"{fast_arm}_promote_only", f"{fast_arm}_demote_only"):
                    if not np.array_equal(cols[abl], cols[base]):
                        _fail(f"{ds}: inactive {abl} per_query values differ from {base}")
                if blk["ndcg10"][fast_arm] != blk["ndcg10"][base]:
                    _fail(f"{ds}: inactive {fast_arm} mean ndcg10 differs from {base}")
                for qid in qids:
                    if rankings[ds][fast_arm][qid] != rankings[ds][base][qid]:
                        _fail(f"{ds}: inactive {fast_arm} top10 differs from {base} on {qid}")
                    if np.any(corr[ds][qid][fast_arm] != 0.0):
                        _fail(f"{ds}: inactive {fast_arm} has non-zero correction on {qid}")
                if (
                    float(act[fast_arm]["nonzero_candidate_rate"]) != 0.0
                    or float(act[fast_arm]["nonzero_query_rate"]) != 0.0
                ):
                    _fail(f"{ds}: inactive {fast_arm} has non-zero activation rate")

            if not hyb_active:
                if sel[base]["hybrid"]["gamma"] != 0:
                    _fail(f"{ds}: inactive {hyb_arm} has non-zero gamma")
                if act[hyb_arm]["nonzero_candidate_rate"] or act[hyb_arm]["nonzero_query_rate"]:
                    _fail(f"{ds}: inactive {hyb_arm} has non-zero activation rate")
                if not np.array_equal(cols[hyb_arm], cols[fast_arm]):
                    _fail(f"{ds}: inactive {hyb_arm} per_query values differ from {fast_arm}")
                if blk["ndcg10"][hyb_arm] != blk["ndcg10"][fast_arm]:
                    _fail(f"{ds}: inactive {hyb_arm} mean ndcg10 differs from {fast_arm}")
                for qid in qids:
                    if rankings[ds][hyb_arm][qid] != rankings[ds][fast_arm][qid]:
                        _fail(f"{ds}: inactive {hyb_arm} top10 differs from {fast_arm} on {qid}")


def check_unseen_doc_zero(bundle: StudyBundle) -> None:
    corr = bundle.corrections_data()
    for ds in DATASETS:
        for qid, cdata in corr[ds].items():
            unseen_mask = cdata["in_memory"] == 0
            if np.any(cdata["logistic_fast"][unseen_mask] != 0.0):
                _fail(f"corrections.csv.gz ({ds}, {qid}) non-zero logistic_fast where in_memory==0")
            if np.any(cdata["sota_cal_fast"][unseen_mask] != 0.0):
                _fail(
                    f"corrections.csv.gz ({ds}, {qid}) non-zero sota_cal_fast where in_memory==0"
                )


def check_anchors(bundle: StudyBundle) -> None:
    res = bundle.results
    earlier = bundle.anchors_file

    if res["datasets"]["fiqa"]["anchors"] is not None:
        _fail("datasets.fiqa.anchors must be null")

    for ds in ("nfcorpus", "scifact"):
        if ds not in earlier or not isinstance(earlier[ds], dict) or "ndcg10" not in earlier[ds]:
            _fail(f"anchors file missing {ds}.ndcg10")
        old_ndcg = earlier[ds]["ndcg10"]
        if not isinstance(old_ndcg, dict):
            _fail(f"anchors file {ds}.ndcg10 must be a dict")
        new_ndcg = res["datasets"][ds]["ndcg10"]
        rec_anchors = res["datasets"][ds]["anchors"]
        if not isinstance(rec_anchors, dict):
            _fail(f"datasets.{ds}.anchors must be a dict")

        for arm, old_key, check_tol in ANCHOR_ARM_MAP:
            if old_key not in old_ndcg or not _is_num(old_ndcg[old_key]):
                _fail(f"anchors file {ds}.ndcg10 missing numeric {old_key!r}")
            expected_diff = float(new_ndcg[arm]) - float(old_ndcg[old_key])
            _assert_close(rec_anchors.get(arm), expected_diff, f"datasets.{ds}.anchors.{arm}")
            if check_tol and abs(expected_diff) > ANCHOR_TOL:
                _fail(
                    f"{ds} anchor {arm} differs from earlier {old_key} by "
                    f"{expected_diff:+.6f} (limit {ANCHOR_TOL})"
                )


def check_cache_archives(bundle: StudyBundle) -> None:
    if bundle.cache_dir is None:
        _fail("cache directory not provided")
    res = bundle.results
    for ds in DATASETS:
        zpath = bundle.cache_dir / "archives" / f"{ds}.zip"
        sha, md5 = file_binary_hashes(zpath)
        exp = EXPECTED_ARCHIVES[ds]
        if sha != exp["sha256"] or sha != res["datasets"][ds]["archive_sha256"]:
            _fail(f"{ds}.zip sha256 {sha} != expected {exp['sha256']}")
        if md5 != exp["md5"] or md5 != res["datasets"][ds]["archive_md5"]:
            _fail(f"{ds}.zip md5 {md5} != expected {exp['md5']}")


def check_cache_splits_qrels(bundle: StudyBundle) -> None:
    res = bundle.results
    pq = bundle.per_query_data()
    qrels_csv = bundle.test_qrels_data()
    splits_csv = bundle.splits_data()

    for ds in DATASETS:
        zdata = bundle.load_beir_zip(ds)
        doc_ids = zdata["doc_ids"]
        queries = zdata["queries"]
        if len(doc_ids) != res["datasets"][ds]["documents"]:
            _fail(f"{ds} zip corpus count {len(doc_ids)} != {res['datasets'][ds]['documents']}")

        rebuilt_splits, removed = split_queries_with_removed(queries, zdata["parts"])
        if removed != res["datasets"][ds]["removed_overlaps"]:
            _fail(
                f"{ds} rebuilt removed_overlaps {removed} != "
                f"{res['datasets'][ds]['removed_overlaps']}"
            )

        for sp in ("train", "dev", "test"):
            exp_map = {q: sha256_normalized_text(queries[q]) for q in rebuilt_splits[sp]}
            got_map = dict(splits_csv[ds][sp])
            if got_map != exp_map:
                _fail(f"{ds} splits.csv.gz ({sp}) differs from rebuilt BEIR zip split")

        test_qrels_zip = zdata["split_qrels"].get("test", {})
        expected_test_qrels: dict[str, dict[str, int]] = {}
        for qid in rebuilt_splits["test"]:
            row_map = {doc_ids[d_idx]: g for d_idx, g in test_qrels_zip.get(qid, {}).items()}
            if row_map:
                expected_test_qrels[qid] = row_map
        if qrels_csv[ds] != expected_test_qrels:
            _fail(f"{ds} test_qrels.csv.gz differs from rebuilt BEIR zip test qrels")

        train_qrels_zip = zdata["split_qrels"].get("train", {})
        train_pos_docs = {
            d_idx
            for qid in rebuilt_splits["train"]
            for d_idx, g in train_qrels_zip.get(qid, {}).items()
            if g > 0
        }
        rebuilt_seen = np.array(
            [
                any(
                    d_idx in train_pos_docs
                    for d_idx, g in test_qrels_zip.get(qid, {}).items()
                    if g > 0
                )
                for qid in rebuilt_splits["test"]
            ],
            dtype=bool,
        )
        if rebuilt_splits["test"] != pq[ds]["qids"]:
            _fail(f"{ds} rebuilt test qids differ from per_query.csv.gz")
        if not np.array_equal(rebuilt_seen, pq[ds]["seen"]):
            _fail(f"{ds} rebuilt seen flags differ from per_query.csv.gz")


def _load_feat_npz(cache_dir: Path, ds: str) -> dict[str, np.ndarray]:
    fpath = cache_dir / "features" / f"{ds}.npz"
    if not fpath.is_file():
        _fail(f"missing cached features {fpath}")
    try:
        with np.load(fpath, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
    except Exception as exc:
        _fail(f"unreadable cached features {fpath}: {exc}")


def _load_margins_npz(cache_dir: Path, ds: str) -> dict[str, np.ndarray]:
    mpath = cache_dir / "features" / f"{ds}.margins.npz"
    if not mpath.is_file():
        _fail(f"missing cached margins {mpath}")
    try:
        with np.load(mpath, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
    except Exception as exc:
        _fail(f"unreadable cached margins {mpath}: {exc}")


def check_cache_in_memory(bundle: StudyBundle) -> None:
    if bundle.cache_dir is None:
        _fail("cache directory not provided")
    pq = bundle.per_query_data()
    corr = bundle.corrections_data()

    req_feat_keys = {
        "doc_ids",
        "dvec",
        "test_minilm",
        *(
            f"{sp}_{field}"
            for sp in ("train", "dev", "test")
            for field in ("qids", "ids", "dense", "bm25", "sota", "qvec")
        ),
    }

    for ds in DATASETS:
        tpath = bundle.cache_dir / "features" / f"{ds}.timing.json"
        t_obj = bundle.load_json(tpath)
        if not isinstance(t_obj, dict):
            _fail(f"{tpath} must contain a JSON object")

        zdata = bundle.load_beir_zip(ds)
        rebuilt_splits = split_queries(zdata["queries"], zdata["parts"])
        feat = _load_feat_npz(bundle.cache_dir, ds)
        missing = sorted(req_feat_keys - set(feat.keys()))
        if missing:
            _fail(f"{ds}.npz missing arrays {missing}")

        feat_docs = [str(x) for x in feat["doc_ids"].tolist()]
        if feat_docs != zdata["doc_ids"]:
            _fail(f"{ds}.npz doc_ids do not match corpus.jsonl order")
        n_docs = len(feat_docs)

        for sp in ("train", "dev", "test"):
            fqids = [str(x) for x in feat[f"{sp}_qids"].tolist()]
            if fqids != rebuilt_splits[sp]:
                _fail(f"{ds}.npz {sp}_qids do not match split_queries")
            ids_arr = feat[f"{sp}_ids"]
            if ids_arr.shape != (len(fqids), K) or not np.issubdtype(ids_arr.dtype, np.integer):
                _fail(f"{ds}.npz {sp}_ids bad shape or dtype")
            if ids_arr.size > 0 and (int(ids_arr.min()) < 0 or int(ids_arr.max()) >= n_docs):
                _fail(f"{ds}.npz {sp}_ids out of [0, {n_docs})")

        in_mem_docs = np.zeros(n_docs, dtype=bool)
        in_mem_docs[feat["train_ids"].ravel()] = True
        test_ids = feat["test_ids"]
        exp_in_mem = in_mem_docs[test_ids].astype(np.int64)

        qids = pq[ds]["qids"]
        for qi, qid in enumerate(qids):
            exp_docs = [feat_docs[int(d)] for d in test_ids[qi]]
            q_corr = corr[ds][qid]
            if q_corr["doc_ids"] != exp_docs:
                _fail(f"{ds} corrections.csv.gz doc_ids mismatch cached test_ids on {qid}")
            if not np.array_equal(q_corr["in_memory"], exp_in_mem[qi]):
                _fail(f"{ds} corrections.csv.gz in_memory mismatch rebuilt in_memory on {qid}")

        tr_q64 = np.asarray(feat["train_qvec"], dtype=np.float64)
        te_q64 = np.asarray(feat["test_qvec"], dtype=np.float64)
        exp_nn_sim = (te_q64 @ tr_q64.T).max(axis=1)
        if float(np.max(np.abs(pq[ds]["nn_sim"] - exp_nn_sim))) > 1e-5:
            _fail(f"{ds} per_query.csv.gz nn_sim differs from cached query vectors")


def check_cache_fast_recompute(bundle: StudyBundle) -> None:
    if bundle.cache_dir is None:
        _fail("cache directory not provided")
    sel_datasets = bundle.selection_file["datasets"]
    pq = bundle.per_query_data()
    rankings = bundle.rankings_data()
    corr = bundle.corrections_data()

    req_margin_keys = {
        "y_train",
        "logistic_train",
        "sota_cal_train",
        "logistic_test",
        "sota_cal_test",
    }

    for ds in DATASETS:
        feat = _load_feat_npz(bundle.cache_dir, ds)
        margins = _load_margins_npz(bundle.cache_dir, ds)
        missing = sorted(req_margin_keys - set(margins.keys()))
        if missing:
            _fail(f"{ds}.margins.npz missing keys {missing}")

        train_ids = feat["train_ids"]
        test_ids = feat["test_ids"]
        train_qvec = feat["train_qvec"]
        test_qvec = feat["test_qvec"]
        feat_docs = [str(x) for x in feat["doc_ids"].tolist()]
        n_train = train_ids.shape[0]
        n_test = test_ids.shape[0]

        y_train = margins["y_train"]
        if y_train.shape != (n_train * K,):
            _fail(f"{ds}.margins.npz y_train shape {y_train.shape} != {(n_train * K,)}")
        if not np.all((y_train == 0) | (y_train == 1)):
            _fail(f"{ds}.margins.npz y_train must be 0/1")

        qids = pq[ds]["qids"]
        csv_corr_mat = {
            arm: np.vstack([corr[ds][qid][arm] for qid in qids])
            for arm in ("logistic_fast", "sota_cal_fast")
        }

        for base in ("logistic", "sota_cal"):
            b_train = np.asarray(margins[f"{base}_train"], dtype=np.float64)
            b_test_flat = np.asarray(margins[f"{base}_test"], dtype=np.float64)
            if b_train.shape != (n_train * K,) or b_test_flat.shape != (n_test * K,):
                _fail(f"{ds}.margins.npz {base} shape mismatch")
            b_test = b_test_flat.reshape(n_test, K)

            fast_sel = sel_datasets[ds][base]["fast"]
            fast_arm = f"{base}_fast"
            active = bool(fast_sel["active"])
            alpha = float(fast_sel["alpha"]) if active else 0.0
            beta = float(fast_sel["beta"])
            tau = float(fast_sel["tau"])

            if alpha == 0.0:
                raw_corr = np.zeros((n_test, K), dtype=np.float64)
            else:
                raw_corr = plain_loop_fast_correction(
                    train_ids, train_qvec, y_train, b_train, test_ids, test_qvec, beta, tau
                )
            fast_score = b_test + alpha * raw_corr
            fast_delta = fast_score - b_test
            max_diff = float(np.max(np.abs(fast_delta - csv_corr_mat[fast_arm])))

            if max_diff > TOL and alpha != 0.0 and test_qvec.dtype == np.float32:
                raw_corr_f32 = plain_loop_fast_correction(
                    train_ids,
                    train_qvec,
                    y_train,
                    b_train,
                    test_ids,
                    test_qvec,
                    beta,
                    tau,
                    use_f32_sim=True,
                )
                fast_score_f32 = b_test + alpha * raw_corr_f32
                fast_delta_f32 = fast_score_f32 - b_test
                diff_f32 = float(np.max(np.abs(fast_delta_f32 - csv_corr_mat[fast_arm])))
                if diff_f32 <= TOL:
                    fast_score = fast_score_f32
                    fast_delta = fast_delta_f32
                    max_diff = diff_f32

            if max_diff > TOL:
                _fail(
                    f"{ds} {fast_arm} plain-loop correction differs from corrections.csv.gz "
                    f"(max_diff={max_diff:.3e} > {TOL:.1e})"
                )

            fast_order = np.argsort(-fast_score, axis=1, kind="stable")[:, :10]
            for qi, qid in enumerate(qids):
                exp_top10 = [feat_docs[int(test_ids[qi, col])] for col in fast_order[qi]]
                if rankings[ds][fast_arm][qid] != exp_top10:
                    _fail(f"{ds} {fast_arm} top10 mismatch on {qid}")

            dl_arm = f"{base}_doc_lookup"
            dl_scale = float(sel_datasets[ds][base]["doc_lookup"]["scale"])
            if dl_scale == 0.0:
                dl_corr = np.zeros((n_test, K), dtype=np.float64)
            else:
                dl_corr = plain_loop_fast_correction(
                    train_ids, train_qvec, y_train, b_train, test_ids, test_qvec, 0.0, -1.0
                )
            dl_score = b_test + dl_scale * dl_corr
            dl_order = np.argsort(-dl_score, axis=1, kind="stable")[:, :10]
            for qi, qid in enumerate(qids):
                exp_dl_top10 = [feat_docs[int(test_ids[qi, col])] for col in dl_order[qi]]
                if rankings[ds][dl_arm][qid] != exp_dl_top10:
                    _fail(f"{ds} {dl_arm} top10 mismatch on {qid}")


SHALLOW_CHECKS = (
    ("schema", check_schema),
    ("finite", check_finite),
    ("hashes", check_hashes),
    ("pins", check_pins),
    ("counts", check_counts),
    ("splits_no_leak", check_splits_no_leak),
    ("ndcg_recompute", check_ndcg_recompute),
    ("aggregates", check_aggregates),
    ("bootstrap", check_bootstrap),
    ("verdicts", check_verdicts),
    ("signals", check_signals),
    ("inactive_is_identical", check_inactive_is_identical),
    ("unseen_doc_zero", check_unseen_doc_zero),
    ("anchors", check_anchors),
)

DEEP_CHECKS = (
    ("cache_archives", check_cache_archives),
    ("cache_splits_qrels", check_cache_splits_qrels),
    ("cache_in_memory", check_cache_in_memory),
    ("cache_fast_recompute", check_cache_fast_recompute),
)


def run_verification(
    study_dir: Path,
    anchors_path: Path,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    bundle = StudyBundle(study_dir=study_dir, anchors_path=anchors_path, cache_dir=cache_dir)
    checks_to_run = SHALLOW_CHECKS + (DEEP_CHECKS if cache_dir is not None else ())
    records: list[dict[str, Any]] = []
    for name, fn in checks_to_run:
        try:
            fn(bundle)
            records.append({"name": name, "ok": True, "detail": ""})
        except CheckError as exc:
            records.append({"name": name, "ok": False, "detail": str(exc)})
        except Exception as exc:
            records.append({"name": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}"})

    results_path = study_dir / "results" / "results.json"
    try:
        results_sha: str | None = file_text_sha256(results_path)
    except Exception:
        results_sha = None

    all_ok = bool(records) and all(r["ok"] for r in records) and results_sha is not None
    return {
        "mode": "deep" if cache_dir is not None else "shallow",
        "results_sha256": results_sha,
        "checks": records,
        "ok": all_ok,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=HERE, help="Study directory")
    parser.add_argument(
        "--anchors",
        type=Path,
        default=DEFAULT_ANCHORS,
        help="Path to earlier search-reranking results.json",
    )
    parser.add_argument("--cache", type=Path, default=None, help="Optional cache directory")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    report = run_verification(
        study_dir=args.dir,
        anchors_path=args.anchors,
        cache_dir=args.cache,
    )

    n_failed = 0
    for rec in report["checks"]:
        if rec["ok"]:
            print(f"PASS {rec['name']}")
        else:
            n_failed += 1
            print(f"FAIL {rec['name']}: {rec['detail']}")

    if n_failed == 0 and report["ok"]:
        print("OK")
    else:
        if n_failed == 0:
            n_failed = 1
        print(f"FAILED {n_failed}")

    if args.report is not None:
        try:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(report, indent=2, allow_nan=False) + "\n"
            with args.report.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        except Exception as exc:
            print(f"FAIL report_write: {exc}")
            return 1

    return 0 if (n_failed == 0 and report["ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
