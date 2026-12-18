"""Run the two frozen BEIR reranking experiments. See PROTOCOL.md."""

import argparse
import csv
import hashlib
import json
import platform
import sys
import zipfile
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from urllib.request import urlretrieve

import numpy as np
import scipy
import sklearn
import torch
import transformers
from scipy.special import expit, logit
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from residual_memory_adapter import RepresentationAdapter, UniversalExpertSpec

DATA = {
    "nfcorpus": "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b",
    "scifact": "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
}
DENSE = (
    "BAAI/bge-base-en-v1.5",
    "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
    "c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7",
)
CROSS = (
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae",
)
PREFIX = "Represent this sentence for searching relevant passages: "
K = 30
SCALES = (0.25, 0.5, 1.0, 2.0)
DISCOUNT = 1 / np.log2(np.arange(2, 12))


def download(url, path, sha=None):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        tmp = path.with_suffix(".part")
        urlretrieve(url, tmp)
        tmp.replace(path)
    if sha:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"Bad checksum for {path}. Remove and retry.")
    return path


def load_model(cache, spec, device):
    name, revision, sha = spec
    folder = cache / revision
    files = [
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "vocab.txt",
        "model.safetensors",
    ]
    for file in files:
        download(
            f"https://huggingface.co/{name}/resolve/{revision}/{file}",
            folder / file,
            sha if file == "model.safetensors" else None,
        )
    cls = AutoModel if spec == DENSE else AutoModelForSequenceClassification
    model = cls.from_pretrained(folder, use_safetensors=True).eval()
    if device == "cuda":
        model.half()
    return AutoTokenizer.from_pretrained(folder), model.to(device)


@torch.inference_mode()
def encode(encoder, texts, pairs=None):
    tokenizer, model = encoder
    results = []
    for start in range(0, len(texts), 32):
        batch = slice(start, start + 32)
        inputs = tokenizer(
            texts[batch],
            None if pairs is None else pairs[batch],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(model.device)
        out = model(**inputs)
        if pairs is None:
            values = torch.nn.functional.normalize(out.last_hidden_state[:, 0].float())
        else:
            values = out.logits[:, 0].float()
        results.append(values.cpu().numpy())
    return np.concatenate(results)


def load_data(cache, name):
    url = (
        f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
    )
    with zipfile.ZipFile(download(url, cache / f"{name}.zip", DATA[name])) as z:
        corpus = {
            x["_id"]: (x["title"] + " " + x["text"]).strip()
            for x in map(json.loads, z.open(f"{name}/corpus.jsonl"))
        }
        queries = {
            x["_id"]: x["text"]
            for x in map(json.loads, z.open(f"{name}/queries.jsonl"))
        }
        docs = {doc: i for i, doc in enumerate(corpus)}
        rels = {}
        parts = {}
        for part in ("train", "dev", "test"):
            filename = f"{name}/qrels/{part}.tsv"
            if filename not in z.namelist():
                continue
            ids = set()
            rows = csv.reader(z.read(filename).decode().splitlines(), delimiter="\t")
            next(rows)
            for q, d, grade in rows:
                ids.add(q)
                rels.setdefault(q, {})[docs[d]] = int(grade)
            parts[part] = ids

    normalized = {q: " ".join(text.casefold().split()) for q, text in queries.items()}
    if "dev" not in parts:
        parts["dev"] = {
            q
            for q in parts["train"]
            if int(hashlib.sha256(normalized[q].encode()).hexdigest(), 16) % 5 == 0
        }
        parts["train"] -= parts["dev"]
    blocked = set()
    for part in ("test", "dev", "train"):
        parts[part] = sorted(q for q in parts[part] if normalized[q] not in blocked)
        blocked.update(normalized[q] for q in parts[part])
    return list(corpus.values()), queries, rels, parts


class BM25:
    def __init__(self, docs):
        self.vectorizer = CountVectorizer(
            token_pattern=r"(?u)\b\w+\b", dtype=np.float32
        )
        counts = self.vectorizer.fit_transform(docs)
        lengths = counts.sum(axis=1).A1
        df = counts.getnnz(axis=0)
        idf = np.log((len(docs) + 1) / (df + 0.5))
        norm = 1.2 * (0.25 + 0.75 * lengths / lengths.mean())
        counts.data *= 2.2 / (counts.data + np.repeat(norm, np.diff(counts.indptr)))
        self.index = counts.multiply(idf).T.tocsr()

    def score(self, texts, candidates):
        scores = (self.vectorizer.transform(texts) @ self.index).toarray()
        return np.take_along_axis(scores, candidates, axis=1)


def zscore(x):
    return (x - x.mean(axis=1, keepdims=True)) / np.maximum(
        x.std(axis=1, keepdims=True), 1e-8
    )


def features(dense, lexical):
    logrank = np.broadcast_to(np.log(np.arange(1, K + 1)), dense.shape)
    return np.column_stack(
        [
            v.ravel()
            for v in (
                dense,
                lexical,
                zscore(dense),
                zscore(lexical),
                logrank,
                dense[:, :1] - dense,
            )
        ]
    )


def pair_vectors(qvec, dvec, ids):
    return np.column_stack((np.repeat(qvec, K, axis=0), dvec[ids.ravel()]))


def judgments(qids, ids, rels):
    gains = np.array(
        [[rels[q].get(d, 0) for d in row] for q, row in zip(qids, ids, strict=True)]
    )
    ideal = np.array(
        [
            sum(g * w for g, w in zip(sorted(rels[q].values(), reverse=True), DISCOUNT))
            for q in qids
        ]
    )
    return gains, ideal


def ndcg(scores, truth):
    gains, ideal = truth
    order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    return np.take_along_axis(gains, order, axis=1) @ DISCOUNT[: order.shape[1]] / ideal


@contextmanager
def timer(seconds, key):
    start = perf_counter()
    yield
    seconds[key] = round(perf_counter() - start, 6)
    print(key, seconds[key], flush=True)


def summarize(scores, truth, qids, rels):
    gains, _ = truth
    values = {key: ndcg(score, truth) for key, score in scores.items()}
    samples = np.random.default_rng(42).integers(len(qids), size=(10000, len(qids)))
    differences = {}
    for key, baseline in values.items():
        if key == "rma":
            continue
        delta = values["rma"] - baseline
        lo, hi = np.percentile(delta[samples].mean(axis=1), [2.5, 97.5])
        differences[key] = {
            "mean": delta.mean(),
            "lo": lo,
            "hi": hi,
            "wins": int((delta > 0).sum()),
            "losses": int((delta < 0).sum()),
        }
    sizes = np.array([len(rels[q]) for q in qids])
    return {
        "ndcg10": {key: val.mean() for key, val in values.items()},
        "rma_minus": differences,
        "oracle_ndcg10": ndcg(gains, truth).mean(),
        "recall30": (np.count_nonzero(gains, axis=1) / sizes).mean(),
        "no_positive_retrieved": int((gains.max(axis=1) == 0).sum()),
    }


def select(dense, lexical, margin, residual, knn, truth):
    def best(grid, score):
        return max(grid, key=lambda a: ndcg(score(a), truth).mean())

    return {
        "lexical_weight": best(
            [i / 10 for i in range(11)],
            lambda a: (1 - a) * zscore(dense) + a * zscore(lexical),
        ),
        "rma_scale": best(SCALES, lambda a: margin + a * residual),
        "knn_scale": best(SCALES, lambda a: margin + a * knn),
    }


class DocumentHistory:
    """Post-hoc controls restricted to the same document in earlier lists."""

    def __init__(self, ids, qvec, y, base, n_docs):
        flat = ids.ravel()
        self.width = ids.shape[1]
        self.order = flat.argsort(kind="stable")
        self.offsets = np.r_[0, np.bincount(flat, minlength=n_docs).cumsum()]
        self.qvec = qvec
        self.seen = np.bincount(flat, weights=y, minlength=n_docs) > 0
        p = expit(base)
        self.error = y - p
        self.information = p * (1 - p)

    def score(self, ids, qvec):
        docs = ids.ravel()
        starts = self.offsets[docs]
        counts = self.offsets[docs + 1] - starts
        target = np.repeat(np.arange(len(docs)), counts)
        within = np.arange(len(target)) - np.repeat(counts.cumsum() - counts, counts)
        source = self.order[starts[target] + within]
        cosine = qvec @ self.qvec.T
        sim = cosine[target // ids.shape[1], source // self.width]
        weights = np.exp(10 * (np.clip(sim, -1, 1) - 1))

        def total(values):
            return np.bincount(target, weights=values, minlength=len(docs)).reshape(
                ids.shape
            )

        def newton(w):
            return total(w * self.error[source]) / (
                0.5 + total(w * self.information[source])
            )

        return {
            "seen": self.seen[ids].astype(float),
            "document": newton(1.0),
            "similar": newton(weights),
        }


def experiment(name, cache, bge, cross, history_check=False):
    docs, queries, rels, parts = load_data(cache, name)
    seconds = {}
    results = {
        "documents": len(docs),
        "seconds": seconds,
        "queries": {p: len(q) for p, q in parts.items()},
    }
    with timer(seconds, "document_encoding"):
        dvec = encode(bge, docs)
    with timer(seconds, "lexical_index"):
        bm25 = BM25(docs)

    for part in ("train", "dev", "test"):
        qids = parts[part]
        texts = [queries[q] for q in qids]
        with timer(seconds, f"{part}_retrieve"):
            qvec = encode(bge, [PREFIX + t for t in texts])
            cosine = qvec @ dvec.T
            ids = np.argsort(-cosine, axis=1, kind="stable")[:, :K].copy()
            dense = np.take_along_axis(cosine, ids, axis=1)
        with timer(seconds, f"{part}_lexical"):
            lexical = bm25.score(texts, ids)

        if part == "train":
            y = (judgments(qids, ids, rels)[0].ravel() > 0).astype(int)
            results["train_positives"] = int(y.sum())
            with timer(seconds, "fit_logistic"):
                x = features(dense, lexical)
                head = make_pipeline(
                    StandardScaler(), LogisticRegression(C=1, max_iter=500)
                )
                head.fit(x, y)
                base = head.decision_function(x)
            if history_check:
                with timer(seconds, "fit_history"):
                    history = DocumentHistory(ids, qvec, y, base, len(docs))
            with timer(seconds, "fit_rma"):
                local = UniversalExpertSpec("local", "local", kappa=20, lam=0.5)
                adapter = RepresentationAdapter(
                    task="binary", window_size=len(y), k_neighbors=64, experts=(local,)
                )
                adapter.update(
                    pair_vectors(qvec, dvec, ids), base, y, t=0, update_meta=False
                )
                assert adapter.n_stored == len(y)
                results["memory_pairs"] = adapter.n_stored
            continue

        with timer(seconds, f"{part}_logistic"):
            margin = head.decision_function(features(dense, lexical)).reshape(ids.shape)
        with timer(seconds, f"{part}_rma"):
            prob, diag = adapter.predict_with_diagnostics(
                pair_vectors(qvec, dvec, ids), margin.ravel(), t=0
            )
            residual = (
                logit(np.clip(prob, 1e-12, 1 - 1e-12)).reshape(ids.shape) - margin
            )
        # Share the exact neighbor search for a matched non-residual control.
        with timer(seconds, f"{part}_knn_after_search"):
            sim = diag["top_neighbor_sim_or_d2"]
            weights = np.exp(
                np.clip(20 * (sim - sim.max(axis=1, keepdims=True)), -30, 0)
            )
            hits = (weights * y[diag["top_neighbor_idx"]]).sum(axis=1)
            knn = logit((0.5 + hits) / (1 + weights.sum(axis=1))).reshape(ids.shape)

        if history_check:
            with timer(seconds, f"{part}_history"):
                additions = history.score(ids, qvec)
        if part == "dev":
            params = select(
                dense, lexical, margin, residual, knn, judgments(qids, ids, rels)
            )
            if history_check:
                dev_truth = judgments(qids, ids, rels)
                for key, delta in additions.items():
                    params[key] = max(
                        (0.0, *SCALES),
                        key=lambda a: ndcg(margin + a * delta, dev_truth).mean(),
                    )
            results["validation_selection"] = params
            print(params, flush=True)
            continue

        with timer(seconds, "test_cross_encoder"):
            ce = encode(
                cross,
                [t for t in texts for _ in range(K)],
                [docs[d] for d in ids.ravel()],
            ).reshape(ids.shape)
        a = params["lexical_weight"]
        scores = {
            "bge": dense,
            "bm25": lexical,
            "blend": (1 - a) * zscore(dense) + a * zscore(lexical),
            "cross_encoder": ce,
            "logistic": margin,
            "knn": margin + params["knn_scale"] * knn,
            "rma": margin + params["rma_scale"] * residual,
        }
        if history_check:
            scores.update(
                {key: margin + params[key] * d for key, d in additions.items()}
            )
        assert all(np.isfinite(v).all() for v in scores.values())
        truth = judgments(qids, ids, rels)
        results.update(summarize(scores, truth, qids, rels))
        # Post-hoc audit only. Use all train qrels, even those outside top K.
        train_docs = set().union(*(rels[q] for q in parts["train"]))
        shared = np.array([not train_docs.isdisjoint(rels[q]) for q in qids])
        results["posthoc_relevant_doc_overlap"] = {}
        for group, mask in (("any", shared), ("none", ~shared)):
            if mask.any():
                results["posthoc_relevant_doc_overlap"][group] = {
                    "queries": int(mask.sum()),
                    "ndcg10": {
                        key: ndcg(score, truth)[mask].mean()
                        for key, score in scores.items()
                    },
                }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--history-check", action="store_true", help="Add exploratory controls"
    )
    args = parser.parse_args()
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1, 7 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
        )
    report = {
        "protocol_sha256": hashlib.sha256(
            (HERE / "PROTOCOL.md").read_text().encode()
        ).hexdigest(),
        "device": torch.cuda.get_device_name()
        if device == "cuda"
        else platform.processor(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {
            m.__name__: m.__version__ for m in (torch, transformers, np, sklearn, scipy)
        },
        "revisions": {model: rev for model, rev, _ in (DENSE, CROSS)},
    }
    bge, cross = (load_model(args.cache, spec, device) for spec in (DENSE, CROSS))
    for name in DATA:
        print(name, flush=True)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with threadpool_limits(limits=4):
            result = experiment(name, args.cache, bge, cross, args.history_check)
        if device == "cuda":
            result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report[name] = result
        print(result["ndcg10"], flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
