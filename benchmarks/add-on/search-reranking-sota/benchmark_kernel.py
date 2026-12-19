"""Compare original and bounded implementations against identical cached inputs."""

import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

from sota_core import DocMemory, LAMBDA


class Original(DocMemory):
    """Original implementation for numerical and CPU comparisons only."""

    def correction(
        self,
        ids: np.ndarray,
        qvec: np.ndarray,
        beta: float,
        tau: float,
    ) -> np.ndarray:
        ids_arr = np.asarray(ids)
        if ids_arr.ndim != 2 or not np.issubdtype(ids_arr.dtype, np.integer):
            raise ValueError("ids must be a 2D integer array of shape (m, k)")
        m, k_eval = ids_arr.shape
        if ids_arr.size > 0 and (
            int(ids_arr.min()) < 0 or int(ids_arr.max()) >= self.n_docs
        ):
            raise ValueError("ids contains out-of-range document indices")

        q_eval = np.asarray(qvec, dtype=np.float64)
        if q_eval.ndim != 2 or q_eval.shape != (m, self.dim):
            raise ValueError("qvec must have shape (m, d) matching ids and memory dim")
        if not np.isfinite(q_eval).all():
            raise ValueError("qvec must contain only finite values")
        beta_f = float(beta)
        tau_f = float(tau)
        if not (np.isfinite(beta_f) and np.isfinite(tau_f)):
            raise ValueError("beta and tau must be finite")

        if ids_arr.size == 0 or self.qvec.shape[0] == 0:
            return np.zeros(ids_arr.shape, dtype=np.float64)

        docs = ids_arr.ravel()
        starts = self.offsets[docs]
        counts = self.offsets[docs + 1] - starts
        total_edges = int(counts.sum())
        if total_edges == 0:
            return np.zeros(ids_arr.shape, dtype=np.float64)

        target = np.repeat(np.arange(len(docs), dtype=np.int64), counts)
        within = np.arange(total_edges, dtype=np.int64) - np.repeat(
            counts.cumsum() - counts, counts
        )
        pos = starts[target] + within
        q_eval_idx = target // k_eval
        q_train_idx = self.query_idx[pos]

        # Direct edge dot products avoid materialising (m, n_train) for single-query calls.
        if total_edges * 2 < m * self.qvec.shape[0]:
            sim = np.einsum("ij,ij->i", q_eval[q_eval_idx], self.qvec[q_train_idx])
        else:
            cosine = q_eval @ self.qvec.T
            sim = cosine[q_eval_idx, q_train_idx]

        sim = np.clip(sim, -1.0, 1.0)
        mask = sim >= tau_f
        if not mask.any():
            return np.zeros(ids_arr.shape, dtype=np.float64)

        t_m = target[mask]
        p_m = pos[mask]
        w = np.exp(beta_f * (sim[mask] - 1.0))
        num = np.bincount(t_m, weights=w * self.e[p_m], minlength=len(docs))
        den = LAMBDA + np.bincount(t_m, weights=w * self.h[p_m], minlength=len(docs))
        out = np.zeros(len(docs), dtype=np.float64)
        has_hit = np.bincount(t_m, minlength=len(docs)) > 0
        out[has_hit] = num[has_hit] / den[has_hit]
        return out.reshape(ids_arr.shape)


def measure(cache, name, config):
    feat = np.load(cache / "features" / (name + ".npz"))
    margins = np.load(cache / "features" / (name + ".margins.npz"))
    args = (
        feat["train_ids"],
        feat["train_qvec"],
        margins["y_train"],
        margins["sota_cal_train"],
        len(feat["doc_ids"]),
    )
    models = [cls(*args) for cls in (Original, DocMemory)]
    ids = feat["test_ids"]
    q = feat["test_qvec"]
    counts = np.bincount(args[0].ravel(), minlength=args[-1])
    edges = int(counts[ids].sum())
    dots = len(q) * len(args[1])
    assert 2 * edges < dots < 2 * edges * q.shape[1]
    cfg = config[name]["sota_cal"]["fast"]

    def call(i):
        return models[i].correction(ids, q, cfg["beta"], cfg["tau"])

    ref, actual = call(0), call(1)
    np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-9)
    timings = [[], []]
    for r in range(6):
        for i in [r % 2, 1 - r % 2]:
            start = perf_counter()
            result = call(i)
            timings[i].append((perf_counter() - start) * 1000)
            np.testing.assert_allclose(result, ref, rtol=0, atol=1e-9)
    before, after = np.median(timings, axis=1)
    return dict(
        active=cfg["active"],
        max_error=float(np.max(abs(actual - ref))),
        n=len(q),
        temporary_vector_bytes=int(16 * edges * q.shape[1]),
        cosine_matrix_bytes=8 * dots,
        median_batch_ms=[before, after],
        ratio=before / after,
        runs_ms=timings,
    )


if __name__ == "__main__":
    cfg = json.loads(
        Path(__file__).parent.joinpath("results/selection.json").read_text()
    )["datasets"]
    with threadpool_limits(limits=4):
        stats = {name: measure(Path(sys.argv[1]), name, cfg) for name in cfg}
    print(json.dumps(stats, indent=2))
