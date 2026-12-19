"""Runner for the SOTA search reranking adaptive residual memory benchmark."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import statistics
import sys
import zipfile
from pathlib import Path
from time import perf_counter, process_time
from urllib.request import urlopen, urlretrieve

import numpy as np
import scipy
import sklearn
import threadpoolctl
from sklearn.feature_extraction.text import CountVectorizer
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import sota_core  # noqa: E402

PREFIX = "Represent this sentence for searching relevant passages: "
PREPARE_ORDER = ("fiqa", "nfcorpus", "scifact")
ANCHOR_DATASETS = ("nfcorpus", "scifact")
ANCHOR_TOLERANCE = 0.003
DEFAULT_ANCHORS = HERE.parent / "search-reranking" / "results" / "results.json"
BLAS_THREADS = 4
TORCH_THREADS = 4
CE_BATCH_SIZE = 64
DENSE_BATCH_SIZE = 32
LATENCY_SAMPLE_SIZE = 16
ABLATION_COLS = (
    "logistic_fast_promote_only",
    "logistic_fast_demote_only",
    "sota_cal_fast_promote_only",
    "sota_cal_fast_demote_only",
)
MODEL_FILES = {
    "dense": (
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "vocab.txt",
        "model.safetensors",
    ),
    "minilm": (
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "vocab.txt",
        "model.safetensors",
    ),
    "sota": (
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "sentencepiece.bpe.model",
        "model.safetensors",
    ),
}
MODEL_TOKENIZER_FILES = {
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "vocab.txt",
    "sentencepiece.bpe.model",
    "model.safetensors",
}


def text_sha256(path: Path) -> str:
    raw = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_digest(path: Path, algo: str) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, algo).hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def write_json(path: Path, payload: object) -> None:
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    atomic_write_bytes(path, text.encode("utf-8"))


def fmt_float(value: float) -> str:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float: {value!r}")
    return repr(val)


def write_csv_gz(path: Path, header: list[str], rows: list[list[object]]) -> None:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    gz_buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=gz_buf, mtime=0) as gz:
        gz.write(buf.getvalue().encode("utf-8"))
    atomic_write_bytes(path, gz_buf.getvalue())


def load_sources(study_dir: Path = HERE) -> dict:
    return json.loads((study_dir / "sources.json").read_text(encoding="utf-8"))


def download_file(url: str, path: Path, sha256: str | None = None, md5: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
        try:
            urlretrieve(url, tmp)
            os.replace(tmp, path)
        except Exception:
            if tmp.exists():
                tmp.unlink()
            raise
    if sha256 is not None:
        got = file_digest(path, "sha256")
        if got != sha256:
            raise ValueError(f"SHA-256 mismatch for {path}: expected {sha256}, got {got}")
    if md5 is not None:
        got = file_digest(path, "md5")
        if got != md5:
            raise ValueError(f"MD5 mismatch for {path}: expected {md5}, got {got}")
    return path


def list_hf_model_files(name: str, revision: str, fallback: tuple[str, ...]) -> list[str]:
    api_url = f"https://huggingface.co/api/models/{name}/tree/{revision}"
    try:
        with urlopen(api_url, timeout=30) as resp:
            entries = json.loads(resp.read().decode("utf-8"))
        present = {e["path"] for e in entries if e.get("type") == "file" and "path" in e}
        files = sorted(present & MODEL_TOKENIZER_FILES)
        if "model.safetensors" in files and "config.json" in files:
            return files
    except Exception:
        pass
    return list(fallback)


def ensure_model_files(cache: Path, key: str, spec: dict) -> Path:
    folder = cache / "models" / key
    name = spec["name"]
    revision = spec["revision"]
    weights_sha = spec["weights_sha256"]
    weights_path = folder / "model.safetensors"
    if weights_path.exists() and (folder / "config.json").exists():
        got = file_digest(weights_path, "sha256")
        if got != weights_sha:
            raise ValueError(f"SHA-256 mismatch for {weights_path}: expected {weights_sha}, got {got}")
        return folder
    files = list_hf_model_files(name, revision, MODEL_FILES[key])
    for fname in files:
        url = f"https://huggingface.co/{name}/resolve/{revision}/{fname}"
        download_file(
            url,
            folder / fname,
            sha256=weights_sha if fname == "model.safetensors" else None,
        )
    return folder


def ensure_archive(cache: Path, name: str, sources: dict) -> Path:
    spec = sources["archives"][name]
    path = cache / "archives" / f"{name}.zip"
    return download_file(spec["url"], path, sha256=spec["sha256"], md5=spec["md5"])


def load_beir_data(
    cache: Path,
    name: str,
    sources: dict,
    *,
    include_labels: bool = True,
    include_test_labels: bool = True,
) -> dict:
    archive_path = ensure_archive(cache, name, sources)
    with zipfile.ZipFile(archive_path) as z:
        doc_ids: list[str] = []
        docs: list[str] = []
        with z.open(f"{name}/corpus.jsonl") as f:
            for line in f:
                row = json.loads(line)
                doc_ids.append(row["_id"])
                docs.append((row["title"] + " " + row["text"]).strip())
        doc_index = {d: i for i, d in enumerate(doc_ids)}
        queries: dict[str, str] = {}
        with z.open(f"{name}/queries.jsonl") as f:
            for line in f:
                row = json.loads(line)
                queries[row["_id"]] = row["text"]
        parts: dict[str, set[str]] = {}
        split_rels: dict[str, dict[str, dict[int, int]]] = {}
        names_in_zip = set(z.namelist())
        for part in ("train", "dev", "test"):
            filename = f"{name}/qrels/{part}.tsv"
            if filename not in names_in_zip:
                continue
            qids: set[str] = set()
            rows = csv.reader(z.read(filename).decode("utf-8").splitlines(), delimiter="\t")
            next(rows, None)
            for row in rows:
                if not row:
                    continue
                q = row[0]
                qids.add(q)
                if include_labels and (part != "test" or include_test_labels):
                    split_rels.setdefault(part, {}).setdefault(q, {})[doc_index[row[1]]] = int(row[2])
            parts[part] = qids

    raw_train = set(parts["train"])
    if "dev" in parts:
        raw_dev = set(parts["dev"])
    else:
        raw_dev = {
            q
            for q in raw_train
            if int(
                hashlib.sha256(sota_core.normalize_text(queries[q]).encode("utf-8")).hexdigest(),
                16,
            )
            % 5
            == 0
        }
        raw_train -= raw_dev

    splits = sota_core.split_queries(queries, parts)
    kept = {part: set(qids) for part, qids in splits.items()}
    if "dev" not in parts:
        split_rels["dev"] = split_rels.get("train", {})
    rels = {
        q: grades
        for part, labels in split_rels.items()
        for q, grades in labels.items()
        if q in kept[part]
    }
    removed_overlaps = {
        "train": len(raw_train) - len(splits["train"]),
        "dev": len(raw_dev) - len(splits["dev"]),
    }
    return {
        "doc_ids": doc_ids,
        "docs": docs,
        "queries": queries,
        "rels": rels if include_labels else None,
        "splits": splits,
        "removed_overlaps": removed_overlaps,
    }


class BM25:
    """Reference BM25 implementation matching benchmarks/add-on/search-reranking/run.py."""

    def __init__(self, docs: list[str]) -> None:
        self.vectorizer = CountVectorizer(token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
        counts = self.vectorizer.fit_transform(docs)
        lengths = counts.sum(axis=1).A1
        df = counts.getnnz(axis=0)
        idf = np.log((len(docs) + 1) / (df + 0.5))
        norm = 1.2 * (0.25 + 0.75 * lengths / lengths.mean())
        counts.data *= 2.2 / (counts.data + np.repeat(norm, np.diff(counts.indptr)))
        self.index = counts.multiply(idf).T.tocsr()

    def score(self, texts: list[str], candidates: np.ndarray, chunk_size: int = 512) -> np.ndarray:
        n = len(texts)
        out = np.empty(candidates.shape, dtype=np.float64)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            scores = (self.vectorizer.transform(texts[start:end]) @ self.index).toarray()
            out[start:end] = np.take_along_axis(scores, candidates[start:end], axis=1)
        return out


def latency_sample_qids(test_qids: list[str], n: int = LATENCY_SAMPLE_SIZE) -> list[str]:
    return sorted(
        test_qids,
        key=lambda q: hashlib.sha256(q.encode("utf-8")).hexdigest(),
    )[:n]


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_versions(include_torch: bool = False) -> dict[str, str]:
    versions: dict[str, str] = {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "threadpoolctl": threadpoolctl.__version__,
    }
    if include_torch:
        import torch
        import transformers

        versions["torch"] = torch.__version__
        versions["transformers"] = transformers.__version__
        for pkg in ("safetensors", "sentencepiece", "tokenizers"):
            ver = _pkg_version(pkg)
            if ver is not None:
                versions[pkg] = ver
    rma_ver = _pkg_version("residual-memory-adapter")
    if rma_ver is not None:
        versions["residual-memory-adapter"] = rma_ver
    return versions


def _encode_dense(tokenizer, model, texts: list[str], batch_size: int = DENSE_BATCH_SIZE) -> np.ndarray:
    import torch

    results = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(model.device)
            out = model(**inputs)
            vals = torch.nn.functional.normalize(out.last_hidden_state[:, 0].float())
            results.append(vals.cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(results, axis=0)


def _retrieve_top_k(
    qvec: np.ndarray,
    dvec: np.ndarray,
    k: int = sota_core.K,
    device: str = "cuda",
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    n = qvec.shape[0]
    ids = np.empty((n, k), dtype=np.int64)
    dense = np.empty((n, k), dtype=np.float64)
    if device == "cuda":
        d_t = torch.from_numpy(dvec).to("cuda")
        with torch.inference_mode():
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                q_t = torch.from_numpy(qvec[start:end]).to("cuda")
                cos = (q_t @ d_t.T).cpu().numpy()
                top = np.argsort(-cos, axis=1, kind="stable")[:, :k]
                ids[start:end] = top
                dense[start:end] = np.take_along_axis(cos, top, axis=1)
        del d_t
    else:
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            cos = qvec[start:end] @ dvec.T
            top = np.argsort(-cos, axis=1, kind="stable")[:, :k]
            ids[start:end] = top
            dense[start:end] = np.take_along_axis(cos, top, axis=1)
    return ids, dense


def _score_cross_encoder_gpu(
    tokenizer,
    model,
    q_texts: list[str],
    doc_texts: list[str],
    batch_size: int = CE_BATCH_SIZE,
    warmup: bool = True,
) -> tuple[np.ndarray, float, float]:
    import torch

    n_pairs = len(doc_texts)
    order = sorted(range(n_pairs), key=lambda i: -len(doc_texts[i]))
    sorted_q = [q_texts[i] for i in order]
    sorted_d = [doc_texts[i] for i in order]

    with torch.inference_mode():
        if warmup and n_pairs > 0:
            wb = min(batch_size, n_pairs)
            w_in = tokenizer(
                sorted_q[:wb],
                sorted_d[:wb],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(model.device)
            _ = model(**w_in).logits[:, 0].float()
            torch.cuda.synchronize()

        torch.cuda.synchronize()
        t0 = perf_counter()
        c0 = process_time()
        chunks = []
        for start in range(0, n_pairs, batch_size):
            end = min(start + batch_size, n_pairs)
            inputs = tokenizer(
                sorted_q[start:end],
                sorted_d[start:end],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(model.device)
            logits = model(**inputs).logits[:, 0].float()
            chunks.append(logits.cpu().numpy())
        torch.cuda.synchronize()
        wall_s = perf_counter() - t0
        cpu_s = process_time() - c0

    sorted_scores = np.concatenate(chunks, axis=0) if chunks else np.empty(0, dtype=np.float32)
    out = np.empty(n_pairs, dtype=np.float64)
    out[order] = sorted_scores
    return out, wall_s, cpu_s


def _time_ce_sample_gpu(
    tokenizer,
    model,
    sample_lists: list[tuple[list[str], list[str]]],
) -> float:
    import torch

    per_query_ms: list[float] = []
    with torch.inference_mode():
        if sample_lists:
            q0, d0 = sample_lists[0]
            w_in = tokenizer(
                q0, d0, padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to(model.device)
            _ = model(**w_in).logits[:, 0].float()
            torch.cuda.synchronize()
        for q_list, d_list in sample_lists:
            torch.cuda.synchronize()
            t0 = perf_counter()
            inputs = tokenizer(
                q_list,
                d_list,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(model.device)
            _ = model(**inputs).logits[:, 0].float().cpu()
            torch.cuda.synchronize()
            per_query_ms.append((perf_counter() - t0) * 1000.0)
    return float(statistics.median(per_query_ms))


def _time_ce_sample_cpu(
    tokenizer,
    model,
    sample_lists: list[tuple[list[str], list[str]]],
) -> tuple[float, float, float]:
    import torch

    torch.set_num_threads(TORCH_THREADS)
    per_query_ms: list[float] = []
    total_wall = 0.0
    total_cpu = 0.0
    with torch.inference_mode():
        for q_list, d_list in sample_lists:
            t0 = perf_counter()
            c0 = process_time()
            inputs = tokenizer(
                q_list,
                d_list,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            _ = model(**inputs).logits[:, 0].float()
            dt = perf_counter() - t0
            dc = process_time() - c0
            total_wall += dt
            total_cpu += dc
            per_query_ms.append(dt * 1000.0)
    return total_wall, total_cpu, float(statistics.median(per_query_ms))


def _make_pairs(qids: list[str], ids: np.ndarray, queries: dict[str, str], docs: list[str]) -> tuple[list[str], list[str]]:
    k = ids.shape[1]
    q_texts = [queries[q] for q in qids for _ in range(k)]
    d_texts = [docs[int(d)] for d in ids.ravel()]
    return q_texts, d_texts


def _stage_rec(
    wall_s: float,
    cpu_s: float,
    device: str,
    queries: int,
    pairs: int,
    extrapolated: bool = False,
) -> dict:
    return {
        "wall_s": float(wall_s),
        "cpu_s": float(cpu_s),
        "device": device,
        "queries": int(queries),
        "pairs": int(pairs),
        "extrapolated": bool(extrapolated),
    }


def prepare_dataset(cache: Path, name: str, sources: dict, force: bool = False) -> None:
    feat_path = cache / "features" / f"{name}.npz"
    timing_path = cache / "features" / f"{name}.timing.json"
    if feat_path.exists() and timing_path.exists() and not force:
        print(f"{name}: already prepared, skipping (use --force to rerun)", flush=True)
        return

    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(42)
    dense_dir = ensure_model_files(cache, "dense", sources["models"]["dense"])
    minilm_dir = ensure_model_files(cache, "minilm", sources["models"]["minilm"])
    sota_dir = ensure_model_files(cache, "sota", sources["models"]["sota"])

    data = load_beir_data(cache, name, sources, include_labels=False)
    doc_ids = data["doc_ids"]
    docs = data["docs"]
    queries = data["queries"]
    splits = data["splits"]

    print(f"{name}: dense encoding and retrieval", flush=True)
    dense_tok = AutoTokenizer.from_pretrained(dense_dir)
    dense_model = AutoModel.from_pretrained(dense_dir, use_safetensors=True).eval().half().to("cuda")

    torch.cuda.synchronize()
    t0, c0 = perf_counter(), process_time()
    dvec = _encode_dense(dense_tok, dense_model, docs, batch_size=DENSE_BATCH_SIZE)
    torch.cuda.synchronize()
    stages: dict[str, dict] = {
        "corpus_encoding": _stage_rec(perf_counter() - t0, process_time() - c0, "cuda", 0, 0)
    }

    split_arrays: dict[str, np.ndarray] = {}
    bm25 = BM25(docs)
    for part in ("train", "dev", "test"):
        qids = splits[part]
        q_texts = [queries[q] for q in qids]
        prefixed = [PREFIX + t for t in q_texts]

        torch.cuda.synchronize()
        t0, c0 = perf_counter(), process_time()
        qvec = _encode_dense(dense_tok, dense_model, prefixed, batch_size=DENSE_BATCH_SIZE)
        torch.cuda.synchronize()
        enc_wall, enc_cpu = perf_counter() - t0, process_time() - c0

        torch.cuda.synchronize()
        t0, c0 = perf_counter(), process_time()
        ids, dense = _retrieve_top_k(qvec, dvec, k=sota_core.K, device="cuda")
        torch.cuda.synchronize()
        ret_wall, ret_cpu = perf_counter() - t0, process_time() - c0

        with threadpool_limits(limits=BLAS_THREADS):
            t0, c0 = perf_counter(), process_time()
            bm25_scores = bm25.score(q_texts, ids)
            bm25_wall, bm25_cpu = perf_counter() - t0, process_time() - c0

        split_arrays[f"{part}_qids"] = np.array(qids, dtype=str)
        split_arrays[f"{part}_ids"] = ids
        split_arrays[f"{part}_dense"] = dense
        split_arrays[f"{part}_bm25"] = bm25_scores
        split_arrays[f"{part}_qvec"] = qvec

        if part == "test":
            stages["query_encoding_test"] = _stage_rec(enc_wall, enc_cpu, "cuda", len(qids), 0)
            stages["retrieval_test"] = _stage_rec(ret_wall, ret_cpu, "cuda", len(qids), 0)
            stages["bm25_test"] = _stage_rec(
                bm25_wall, bm25_cpu, "cpu", len(qids), len(qids) * sota_core.K
            )

    test_qids = splits["test"]
    test_qid_to_idx = {q: i for i, q in enumerate(test_qids)}
    sample_qids = latency_sample_qids(test_qids)
    sample_idx = [test_qid_to_idx[q] for q in sample_qids]

    d_t = torch.from_numpy(dvec).to("cuda")
    sfs_ms: list[float] = []
    with torch.inference_mode():
        if sample_qids:
            _ = _encode_dense(dense_tok, dense_model, [PREFIX + queries[sample_qids[0]]], batch_size=1)
            torch.cuda.synchronize()
        for q in sample_qids:
            torch.cuda.synchronize()
            t0 = perf_counter()
            qv = _encode_dense(dense_tok, dense_model, [PREFIX + queries[q]], batch_size=1)
            cos = (torch.from_numpy(qv).to("cuda") @ d_t.T).cpu().numpy()
            _ = np.argsort(-cos, axis=1, kind="stable")[:, : sota_core.K]
            torch.cuda.synchronize()
            sfs_ms.append((perf_counter() - t0) * 1000.0)
    del d_t, dense_model, dense_tok
    torch.cuda.empty_cache()

    bm25_sample_ms: list[float] = []
    test_ids = split_arrays["test_ids"]
    with threadpool_limits(limits=BLAS_THREADS):
        for idx, q in zip(sample_idx, sample_qids, strict=True):
            t0 = perf_counter()
            _ = bm25.score([queries[q]], test_ids[idx : idx + 1])
            bm25_sample_ms.append((perf_counter() - t0) * 1000.0)

    sample_lists = [
        ([queries[q]] * sota_core.K, [docs[int(d)] for d in test_ids[idx]])
        for idx, q in zip(sample_idx, sample_qids, strict=True)
    ]

    print(f"{name}: minilm scoring", flush=True)
    torch.cuda.reset_peak_memory_stats()
    minilm_tok = AutoTokenizer.from_pretrained(minilm_dir)
    minilm_gpu = (
        AutoModelForSequenceClassification.from_pretrained(minilm_dir, use_safetensors=True)
        .eval()
        .half()
        .to("cuda")
    )
    test_q_pairs, test_d_pairs = _make_pairs(test_qids, test_ids, queries, docs)
    minilm_scores, wall_s, cpu_s = _score_cross_encoder_gpu(
        minilm_tok, minilm_gpu, test_q_pairs, test_d_pairs, batch_size=CE_BATCH_SIZE, warmup=True
    )
    split_arrays["test_minilm"] = minilm_scores.reshape(test_ids.shape)
    stages["minilm_rerank_test_gpu"] = _stage_rec(
        wall_s, cpu_s, "cuda", len(test_qids), len(test_q_pairs)
    )
    minilm_gpu_med_ms = _time_ce_sample_gpu(minilm_tok, minilm_gpu, sample_lists)
    peak_cuda_minilm = int(torch.cuda.max_memory_allocated())
    weights_minilm = int((minilm_dir / "model.safetensors").stat().st_size)
    del minilm_gpu
    torch.cuda.empty_cache()

    minilm_cpu = AutoModelForSequenceClassification.from_pretrained(
        minilm_dir, use_safetensors=True
    ).eval()
    m_cpu_wall, m_cpu_cpu, minilm_cpu_med_ms = _time_ce_sample_cpu(
        minilm_tok, minilm_cpu, sample_lists
    )
    stages["minilm_rerank_test_cpu"] = _stage_rec(
        m_cpu_wall,
        m_cpu_cpu,
        "cpu",
        len(sample_qids),
        len(sample_qids) * sota_core.K,
        extrapolated=True,
    )
    del minilm_cpu, minilm_tok

    print(f"{name}: sota scoring", flush=True)
    torch.cuda.reset_peak_memory_stats()
    sota_tok = AutoTokenizer.from_pretrained(sota_dir)
    sota_gpu = (
        AutoModelForSequenceClassification.from_pretrained(sota_dir, use_safetensors=True)
        .eval()
        .half()
        .to("cuda")
    )
    train_q_pairs, train_d_pairs = _make_pairs(
        splits["train"], split_arrays["train_ids"], queries, docs
    )
    dev_q_pairs, dev_d_pairs = _make_pairs(splits["dev"], split_arrays["dev_ids"], queries, docs)
    td_q_pairs = train_q_pairs + dev_q_pairs
    td_d_pairs = train_d_pairs + dev_d_pairs
    td_scores, td_wall, td_cpu = _score_cross_encoder_gpu(
        sota_tok, sota_gpu, td_q_pairs, td_d_pairs, batch_size=CE_BATCH_SIZE, warmup=True
    )
    n_train_pairs = len(train_q_pairs)
    split_arrays["train_sota"] = td_scores[:n_train_pairs].reshape(split_arrays["train_ids"].shape)
    split_arrays["dev_sota"] = td_scores[n_train_pairs:].reshape(split_arrays["dev_ids"].shape)
    stages["sota_scoring_train_dev"] = _stage_rec(
        td_wall,
        td_cpu,
        "cuda",
        len(splits["train"]) + len(splits["dev"]),
        len(td_q_pairs),
    )

    sota_test_scores, st_wall, st_cpu = _score_cross_encoder_gpu(
        sota_tok, sota_gpu, test_q_pairs, test_d_pairs, batch_size=CE_BATCH_SIZE, warmup=True
    )
    split_arrays["test_sota"] = sota_test_scores.reshape(test_ids.shape)
    stages["sota_rerank_test_gpu"] = _stage_rec(
        st_wall, st_cpu, "cuda", len(test_qids), len(test_q_pairs)
    )
    sota_gpu_med_ms = _time_ce_sample_gpu(sota_tok, sota_gpu, sample_lists)
    peak_cuda_sota = int(torch.cuda.max_memory_allocated())
    weights_sota = int((sota_dir / "model.safetensors").stat().st_size)
    del sota_gpu
    torch.cuda.empty_cache()

    sota_cpu = AutoModelForSequenceClassification.from_pretrained(
        sota_dir, use_safetensors=True
    ).eval()
    s_cpu_wall, s_cpu_cpu, sota_cpu_med_ms = _time_ce_sample_cpu(sota_tok, sota_cpu, sample_lists)
    stages["sota_rerank_test_cpu"] = _stage_rec(
        s_cpu_wall,
        s_cpu_cpu,
        "cpu",
        len(sample_qids),
        len(sample_qids) * sota_core.K,
        extrapolated=True,
    )
    del sota_cpu, sota_tok

    timing_payload = {
        "stages": stages,
        "latency_sample": {
            "qids": sample_qids,
            "median_ms": {
                "shared_first_stage": float(statistics.median(sfs_ms)),
                "bm25_cpu": float(statistics.median(bm25_sample_ms)),
                "minilm_gpu": minilm_gpu_med_ms,
                "minilm_cpu": minilm_cpu_med_ms,
                "sota_gpu": sota_gpu_med_ms,
                "sota_cpu": sota_cpu_med_ms,
            },
        },
        "memory_bytes": {
            "peak_cuda_minilm": peak_cuda_minilm,
            "weights_minilm": weights_minilm,
            "peak_cuda_sota": peak_cuda_sota,
            "weights_sota": weights_sota,
        },
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "cpu": platform.processor(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch_threads": TORCH_THREADS,
            "versions": collect_versions(include_torch=True),
        },
    }

    atomic_savez(
        feat_path,
        doc_ids=np.array(doc_ids, dtype=str),
        dvec=dvec,
        **split_arrays,
    )
    write_json(timing_path, timing_payload)
    print(f"{name}: finished prepare", flush=True)


def cmd_prepare(args: argparse.Namespace) -> int:
    import torch

    if not torch.cuda.is_available():
        print("ERROR: CUDA is required for prepare but no CUDA device is available.", file=sys.stderr)
        return 2
    sources = load_sources()
    datasets = tuple(args.datasets) if args.datasets else PREPARE_ORDER
    for name in datasets:
        prepare_dataset(args.cache, name, sources, force=args.force)
    return 0


def load_feat(cache: Path, name: str, *, include_test: bool = True) -> dict[str, np.ndarray]:
    feat_path = cache / "features" / f"{name}.npz"
    with np.load(feat_path, allow_pickle=False) as z:
        return {
            k: z[k]
            for k in z.files
            if include_test or not k.startswith("test_")
        }


def load_prep_timing(cache: Path, name: str) -> dict | None:
    path = cache / "features" / f"{name}.timing.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_select(args: argparse.Namespace) -> int:
    sources = load_sources()
    datasets = tuple(args.datasets) if args.datasets else sota_core.DATASETS
    protocol_sha = text_sha256(HERE / "protocol.md")
    selected: dict[str, dict] = {}
    with threadpool_limits(limits=BLAS_THREADS):
        for name in datasets:
            data = load_beir_data(args.cache, name, sources, include_test_labels=False)
            feat = load_feat(args.cache, name, include_test=False)
            selected[name] = sota_core.fit_select(feat, data["rels"], data["splits"])

    payload = {
        "protocol_sha256": protocol_sha,
        "grids": {
            "ALPHAS": list(sota_core.ALPHAS),
            "BETAS": list(sota_core.BETAS),
            "TAUS": list(sota_core.TAUS),
            "LAMBDA": sota_core.LAMBDA,
            "RIDGE_C": list(sota_core.RIDGE_C),
        },
        "datasets": selected,
    }
    write_json(args.out / "selection.json", payload)
    return 0


def _compute_anchors(name: str, ndcg10: dict[str, float], anchors_data: dict | None) -> dict | None:
    if name not in ANCHOR_DATASETS or not anchors_data or name not in anchors_data:
        return None
    old = anchors_data[name]["ndcg10"]
    mapping = (
        ("bge", "bge"),
        ("logistic", "logistic"),
        ("minilm", "cross_encoder"),
        ("logistic_knn", "knn"),
        ("logistic_pair", "rma"),
    )
    out = {}
    for new_key, old_key in mapping:
        if new_key in ndcg10 and old_key in old:
            out[new_key] = float(ndcg10[new_key] - old[old_key])
    return out


def cmd_evaluate(args: argparse.Namespace) -> int:
    selection_path = args.out / "selection.json"
    if not selection_path.exists():
        print(f"ERROR: Missing selection file: {selection_path}", file=sys.stderr)
        return 2
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    protocol_sha = text_sha256(HERE / "protocol.md")
    if selection.get("protocol_sha256") != protocol_sha:
        print(
            "ERROR: selection.json protocol_sha256 does not match protocol.md "
            f"({selection.get('protocol_sha256')} != {protocol_sha})",
            file=sys.stderr,
        )
        return 2

    sources = load_sources()
    anchors_path = getattr(args, "anchors", DEFAULT_ANCHORS)
    anchors_data = (
        json.loads(anchors_path.read_text(encoding="utf-8"))
        if anchors_path and anchors_path.exists()
        else None
    )
    datasets = tuple(args.datasets) if args.datasets else sota_core.DATASETS

    per_query_rows: list[list[object]] = []
    rankings_rows: list[list[object]] = []
    qrels_rows: list[list[object]] = []
    splits_rows: list[list[object]] = []
    corrections_rows: list[list[object]] = []
    dataset_blocks: dict[str, dict] = {}
    prep_env: dict | None = None

    with threadpool_limits(limits=BLAS_THREADS):
        for name in datasets:
            data = load_beir_data(args.cache, name, sources, include_labels=True)
            feat = load_feat(args.cache, name, include_test=True)
            prep_timing = load_prep_timing(args.cache, name)
            if prep_env is None and prep_timing and "environment" in prep_timing:
                prep_env = prep_timing["environment"]

            ev = sota_core.evaluate(
                feat,
                data["rels"],
                data["splits"],
                selection["datasets"][name],
                prep_timing=prep_timing,
            )

            margins = ev["margins"]
            atomic_savez(
                args.cache / "features" / f"{name}.margins.npz",
                y_train=np.asarray(margins["y_train"]),
                logistic_train=np.asarray(margins["logistic_train"]),
                logistic_test=np.asarray(margins["logistic_test"]),
                sota_cal_train=np.asarray(margins["sota_cal_train"]),
                sota_cal_test=np.asarray(margins["sota_cal_test"]),
            )

            block = dict(ev["summary"])
            block["archive_sha256"] = sources["archives"][name]["sha256"]
            block["archive_md5"] = sources["archives"][name]["md5"]
            block["removed_overlaps"] = data["removed_overlaps"]
            block["anchors"] = _compute_anchors(name, block["ndcg10"], anchors_data)
            dataset_blocks[name] = block

            doc_ids = data["doc_ids"]
            test_qids = data["splits"]["test"]
            test_ids = feat["test_ids"]
            seen = ev["seen"]
            nn_sim = ev["nn_sim"]
            per_query = ev["per_query"]
            ablations = ev["ablations"]
            scores = ev["scores"]
            corrections = ev["corrections"]
            in_memory = ev["in_memory"]

            for i, qid in enumerate(test_qids):
                row: list[object] = [name, qid, int(bool(seen[i])), fmt_float(nn_sim[i])]
                for arm in sota_core.ARMS:
                    row.append(fmt_float(per_query[arm][i]))
                for col in ABLATION_COLS:
                    row.append(fmt_float(ablations[col][i]))
                per_query_rows.append(row)

            for arm in sota_core.ARMS:
                arm_scores = np.asarray(scores[arm], dtype=np.float64)
                order = np.argsort(-arm_scores, axis=1, kind="stable")[:, :10]
                for i, qid in enumerate(test_qids):
                    top10 = " ".join(doc_ids[int(test_ids[i, j])] for j in order[i])
                    rankings_rows.append([name, arm, qid, top10])

            rels = data["rels"]
            for qid in test_qids:
                q_rels = rels.get(qid, {})
                for doc_id, grade in sorted(
                    ((doc_ids[idx], g) for idx, g in q_rels.items()),
                    key=lambda item: item[0],
                ):
                    qrels_rows.append([name, qid, doc_id, int(grade)])

            queries = data["queries"]
            for split_name in ("train", "dev", "test"):
                for qid in data["splits"][split_name]:
                    norm_hash = hashlib.sha256(
                        sota_core.normalize_text(queries[qid]).encode("utf-8")
                    ).hexdigest()
                    splits_rows.append([name, split_name, qid, norm_hash])

            lf_corr = corrections["logistic_fast"]
            sc_corr = corrections["sota_cal_fast"]
            for i, qid in enumerate(test_qids):
                for rank in range(test_ids.shape[1]):
                    doc_id = doc_ids[int(test_ids[i, rank])]
                    corrections_rows.append(
                        [
                            name,
                            qid,
                            rank,
                            doc_id,
                            int(bool(in_memory[i, rank])),
                            fmt_float(lf_corr[i, rank]),
                            fmt_float(sc_corr[i, rank]),
                        ]
                    )

    env_versions = dict(prep_env.get("versions", {})) if prep_env else {}
    for k, v in collect_versions(include_torch=False).items():
        env_versions.setdefault(k, v)
    environment = {
        "device": prep_env["device"] if prep_env else "cpu",
        "cpu": prep_env["cpu"] if prep_env else platform.processor(),
        "platform": prep_env["platform"] if prep_env else platform.platform(),
        "python": prep_env["python"] if prep_env else platform.python_version(),
        "blas_threads": BLAS_THREADS,
        "torch_threads": prep_env["torch_threads"] if prep_env else TORCH_THREADS,
        "versions": env_versions,
    }

    results_payload = {
        "schema_version": 1,
        "protocol_sha256": protocol_sha,
        "selection_sha256": text_sha256(selection_path),
        "code_sha256": {
            "sota_core.py": text_sha256(HERE / "sota_core.py"),
            "run.py": text_sha256(HERE / "run.py"),
        },
        "sources_sha256": text_sha256(HERE / "sources.json"),
        "environment": environment,
        "models": sources["models"],
        "datasets": dataset_blocks,
    }

    write_json(args.out / "results.json", results_payload)
    write_csv_gz(
        args.out / "per_query.csv.gz",
        ["dataset", "qid", "seen", "nn_sim", *sota_core.ARMS, *ABLATION_COLS],
        per_query_rows,
    )
    write_csv_gz(
        args.out / "rankings.csv.gz",
        ["dataset", "arm", "qid", "top10"],
        rankings_rows,
    )
    write_csv_gz(
        args.out / "test_qrels.csv.gz",
        ["dataset", "qid", "doc_id", "grade"],
        qrels_rows,
    )
    write_csv_gz(
        args.out / "splits.csv.gz",
        ["dataset", "split", "qid", "text_sha256"],
        splits_rows,
    )
    write_csv_gz(
        args.out / "corrections.csv.gz",
        ["dataset", "qid", "rank", "doc_id", "in_memory", "logistic_fast", "sota_cal_fast"],
        corrections_rows,
    )
    return 0


def cmd_anchors(args: argparse.Namespace) -> int:
    sources = load_sources()
    anchors_path = getattr(args, "anchors", DEFAULT_ANCHORS)
    ref = json.loads(anchors_path.read_text(encoding="utf-8"))
    flagged = False
    print("| dataset | arm | new | earlier | diff | status |")
    print("|---|---|---:|---:|---:|---|")
    with threadpool_limits(limits=BLAS_THREADS):
        for name in ANCHOR_DATASETS:
            data = load_beir_data(args.cache, name, sources, include_labels=True)
            feat = load_feat(args.cache, name, include_test=True)
            rels = data["rels"]
            splits = data["splits"]

            train_gains, _ = sota_core.judgments(splits["train"], feat["train_ids"], rels)
            y_train = (train_gains.ravel() > 0).astype(int)
            x_train = sota_core.base_features(feat["train_dense"], feat["train_bm25"])
            head = sota_core.fit_head(x_train, y_train)
            x_test = sota_core.base_features(feat["test_dense"], feat["test_bm25"])
            logistic_scores = head.decision_function(x_test).reshape(feat["test_ids"].shape)

            test_gains, test_ideal = sota_core.judgments(splits["test"], feat["test_ids"], rels)
            arms = (
                ("bge", feat["test_dense"], "bge"),
                ("logistic", logistic_scores, "logistic"),
                ("minilm", feat["test_minilm"], "cross_encoder"),
            )
            for arm_name, scores, old_key in arms:
                new_val = float(sota_core.ndcg_at_10(scores, test_gains, test_ideal).mean())
                old_val = float(ref[name]["ndcg10"][old_key])
                diff = new_val - old_val
                ok = abs(diff) <= ANCHOR_TOLERANCE
                if not ok:
                    flagged = True
                status = "OK" if ok else "FLAG"
                print(
                    f"| {name} | {arm_name} | {new_val:.4f} | {old_val:.4f} | {diff:+.4f} | {status} |"
                )
    return 1 if flagged else 0


def _fmt_num(val: float | None, digits: int = 4, signed: bool = False) -> str:
    if val is None:
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(val)


def _fmt_ci(entry: dict | None) -> str:
    if entry is None:
        return "—"
    return f"{entry['mean']:+.4f} [{entry['lo']:+.4f}, {entry['hi']:+.4f}]"


def _fmt_ratio(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.1f}x"


def _fmt_bool(val: bool | None) -> str:
    if val is None:
        return "—"
    return "yes" if val else "no"


def format_tables(results: dict) -> str:
    datasets = [d for d in sota_core.DATASETS if d in results["datasets"]]
    ds_blocks = results["datasets"]
    sections: list[str] = []

    # 1. Headline nDCG@10
    lines = ["### Headline nDCG@10", ""]
    lines.append("| Arm | " + " | ".join(datasets) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(datasets)) + "|")
    for arm in sota_core.ARMS:
        vals = [_fmt_num(ds_blocks[d]["ndcg10"].get(arm)) for d in datasets]
        lines.append(f"| `{arm}` | " + " | ".join(vals) + " |")
    sections.append("\n".join(lines))

    # 2. Paired intervals
    lines = ["### Paired bootstrap 95% intervals", ""]
    lines.append("| Comparison | " + " | ".join(datasets) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(datasets)) + "|")
    for a, b in sota_core.COMPARISONS:
        key = sota_core.comparison_key(a, b)
        vals = [_fmt_ci(ds_blocks[d]["paired"].get(key, {}).get("all")) for d in datasets]
        lines.append(f"| `{a} - {b}` | " + " | ".join(vals) + " |")
    sections.append("\n".join(lines))

    # 3. Seen and unseen subgroups
    lines = ["### Seen and unseen subgroups", ""]
    lines.append(
        "| Dataset | Group | Queries | `bge` | `minilm` | `sota` | `logistic` | `logistic_fast` | `sota_cal` | `sota_cal_fast` |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    sub_arms = ("bge", "minilm", "sota", "logistic", "logistic_fast", "sota_cal", "sota_cal_fast")
    for d in datasets:
        for grp in ("seen", "unseen"):
            g = ds_blocks[d]["subgroups"][grp]
            q_cnt = g["queries"]
            nd = g["ndcg10"] or {}
            vals = [_fmt_num(nd.get(a)) for a in sub_arms]
            lines.append(f"| {d} | {grp} | {q_cnt} | " + " | ".join(vals) + " |")
    sections.append("\n".join(lines))

    # 4. Win A and Win B status
    lines = ["### Win A and Win B verdicts", ""]
    lines.append(
        "| Dataset | Win A primary | Win A scope | Win A secondary | Win B vs minilm (head alone / with addon) | Win B vs sota (head alone / with addon) | Win B pipeline_pass | Win B addon_pass |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for d in datasets:
        wa_p = ds_blocks[d]["win_a"]["primary"]
        wa_s = ds_blocks[d]["win_a"]["secondary"]
        wb = ds_blocks[d]["win_b"]
        vm = wb["vs_minilm"]
        vs = wb["vs_sota"]
        vm_str = f"{vm['status']} (head={_fmt_bool(vm['head_alone']['general_ok'])}, addon={_fmt_bool(vm['with_addon']['general_ok'])})"
        vs_str = f"{vs['status']} (head={_fmt_bool(vs['head_alone']['general_ok'])}, addon={_fmt_bool(vs['with_addon']['general_ok'])})"
        lines.append(
            f"| {d} | {wa_p['status']} | {wa_p['scope'] or '—'} | {wa_s['status']} | {vm_str} | {vs_str} | {_fmt_bool(wb['pipeline_pass'])} | {_fmt_bool(wb['addon_pass'])} |"
        )
    sections.append("\n".join(lines))

    # 5. Compute and speed-ups
    lines = ["### Compute and speed-ups", ""]
    lines.append(
        "| Dataset | shared (ms/q) | minilm GPU (ms/q) | sota GPU (ms/q) | minilm CPU* (ms/q) | sota CPU* (ms/q) | logistic CPU (ms/q) | logistic_fast CPU (ms/q) | fast vs minilm GPU | fast vs sota GPU | E2E vs minilm GPU | E2E vs sota GPU | fast vs minilm CPU* | fast vs sota CPU* |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for d in datasets:
        comp = ds_blocks[d]["compute"]
        pq = comp["per_query_ms"]
        sp = comp["speedup"]
        lines.append(
            "| "
            + " | ".join(
                [
                    d,
                    _fmt_num(pq.get("shared_first_stage"), 3),
                    _fmt_num(pq.get("minilm_gpu"), 3),
                    _fmt_num(pq.get("sota_gpu"), 3),
                    _fmt_num(pq.get("minilm_cpu"), 2),
                    _fmt_num(pq.get("sota_cpu"), 2),
                    _fmt_num(pq.get("logistic_cpu"), 4),
                    _fmt_num(pq.get("logistic_fast_cpu"), 4),
                    _fmt_ratio(sp.get("logistic_fast_vs_minilm_gpu")),
                    _fmt_ratio(sp.get("logistic_fast_vs_sota_gpu")),
                    _fmt_ratio(sp.get("end_to_end_logistic_fast_vs_minilm_gpu")),
                    _fmt_ratio(sp.get("end_to_end_logistic_fast_vs_sota_gpu")),
                    _fmt_ratio(sp.get("logistic_fast_vs_minilm_cpu")),
                    _fmt_ratio(sp.get("logistic_fast_vs_sota_cpu")),
                ]
            )
            + " |"
        )
    sections.append("\n".join(lines))

    # 6. Selection and activation
    lines = ["### Selection and activation", ""]
    lines.append(
        "| Dataset | Arm | Active | Params | Nonzero candidates | Nonzero queries |"
    )
    lines.append("|---|---|---|---|---:|---:|")
    for d in datasets:
        sel = ds_blocks[d]["selection"]
        act = ds_blocks[d]["activation"]
        for base in ("logistic", "sota_cal"):
            for kind in ("fast", "hybrid"):
                arm = f"{base}_{kind}"
                s_cfg = sel[base][kind]
                a_cfg = act[arm]
                if kind == "fast":
                    p_str = f"alpha={s_cfg['alpha']}, beta={s_cfg['beta']}, tau={s_cfg['tau']}"
                else:
                    p_str = f"gamma={s_cfg['gamma']}, tau_q={s_cfg['tau_q']}"
                lines.append(
                    f"| {d} | `{arm}` | {_fmt_bool(a_cfg['active'])} | {p_str} | "
                    f"{_fmt_num(a_cfg['nonzero_candidate_rate'], 4)} | "
                    f"{_fmt_num(a_cfg['nonzero_query_rate'], 4)} |"
                )
    sections.append("\n".join(lines))

    # 7. Post-hoc signals
    lines = ["### Post-hoc signals", ""]
    lines.append(
        "| Dataset | Arm | Promote-only | Demote-only | Rescued | Lost | Pos cand (rel rate) | Neg cand (rel rate) | Beyond CE (pos corr) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---|---|---|")
    for d in datasets:
        for arm in ("logistic_fast", "sota_cal_fast"):
            sig = ds_blocks[d]["signals"][arm]
            pos = sig["corrections"]["positive"]
            neg = sig["corrections"]["negative"]
            pos_s = f"{pos['candidates']} ({_fmt_num(pos['relevant_rate'], 3)})"
            neg_s = f"{neg['candidates']} ({_fmt_num(neg['relevant_rate'], 3)})"
            bce = sig.get("beyond_cross_encoder")
            bce_s = (
                f"{bce['documents']} ({bce['with_positive_correction']})"
                if bce is not None
                else "—"
            )
            lines.append(
                f"| {d} | `{arm}` | {_fmt_num(sig['promote_only'])} | {_fmt_num(sig['demote_only'])} | "
                f"{sig['rescued']} | {sig['lost']} | {pos_s} | {neg_s} | {bce_s} |"
            )
    sections.append("\n".join(lines))

    return "\n\n".join(sections) + "\n"


def cmd_tables(args: argparse.Namespace) -> int:
    results_path = args.dir / "results" / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    sys.stdout.write(format_tables(results))
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    rc = cmd_prepare(args)
    if rc != 0:
        return rc
    rc = cmd_select(args)
    if rc != 0:
        return rc
    return cmd_evaluate(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Download, encode, score and time datasets (label-free).")
    p_prep.add_argument("--cache", type=Path, required=True)
    p_prep.add_argument("--datasets", nargs="+", choices=sota_core.DATASETS, default=None)
    p_prep.add_argument("--force", action="store_true")
    p_prep.set_defaults(func=cmd_prepare)

    p_sel = sub.add_parser("select", help="Select hyperparameters on train/dev only.")
    p_sel.add_argument("--cache", type=Path, required=True)
    p_sel.add_argument("--out", type=Path, default=HERE / "results")
    p_sel.add_argument("--datasets", nargs="+", choices=sota_core.DATASETS, default=None)
    p_sel.set_defaults(func=cmd_select)

    p_eval = sub.add_parser("evaluate", help="Evaluate frozen selection on test.")
    p_eval.add_argument("--cache", type=Path, required=True)
    p_eval.add_argument("--out", type=Path, default=HERE / "results")
    p_eval.add_argument("--datasets", nargs="+", choices=sota_core.DATASETS, default=None)
    p_eval.add_argument("--anchors", type=Path, default=DEFAULT_ANCHORS)
    p_eval.set_defaults(func=cmd_evaluate)

    p_anc = sub.add_parser("anchors", help="Compare bge/logistic/minilm against earlier results.")
    p_anc.add_argument("--cache", type=Path, required=True)
    p_anc.add_argument("--anchors", type=Path, default=DEFAULT_ANCHORS)
    p_anc.set_defaults(func=cmd_anchors)

    p_all = sub.add_parser("all", help="Run prepare, select and evaluate in order.")
    p_all.add_argument("--cache", type=Path, required=True)
    p_all.add_argument("--out", type=Path, default=HERE / "results")
    p_all.add_argument("--datasets", nargs="+", choices=sota_core.DATASETS, default=None)
    p_all.add_argument("--force", action="store_true")
    p_all.add_argument("--anchors", type=Path, default=DEFAULT_ANCHORS)
    p_all.set_defaults(func=cmd_all)

    p_tab = sub.add_parser("tables", help="Print README tables from results.json without torch.")
    p_tab.add_argument("--dir", type=Path, default=HERE)
    p_tab.set_defaults(func=cmd_tables)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
