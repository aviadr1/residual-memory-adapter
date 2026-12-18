"""Create chronological, unadapted Chronos-3 forecasts. No fitting or scoring."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter
import urllib.request

import numpy as np
import pandas as pd

REGIONS = "CISO ERCO ISNE MISO PJM SWPP TVA FPL SOCO BPAT PSCO AZPS".split()
FILES = {
    "2025_Jul_Dec": "1146158b972439db7c7f4cc7d0491e07644ddbf244d03b8ecb44cb2c833d10f1",
    "2026_Jan_Jun": "c4ee108252941b43117f6284bd2aa0d7f9a27cfdc9089ff4e2ba66d553b9beec",
}
REV = "2c852ccdd5ca2d83b88a1d9cdb1a9072010c479e"
START = np.datetime64("2025-09-01")
TEST = np.datetime64("2026-01-01")


def fetch(path, url, digest=None):
    if not path.exists():
        with urllib.request.urlopen(url, timeout=120) as r:
            tmp = path.with_suffix(path.suffix + ".part")
            with tmp.open("wb") as f:
                while chunk := r.read(1024 * 1024):
                    f.write(chunk)
        tmp.replace(path)
    if digest is None:
        return
    with path.open("rb") as f:
        h = hashlib.sha256()
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f"Unexpected bytes for {path}, verify archived version")


def grid(cache, extend=False):
    tables = []
    files = FILES.copy()
    if extend:
        # The December file is still growing. Verify the selected panel below.
        files["2026_Jul_Dec"] = None
    for period, digest in files.items():
        path = cache / f"EIA930_BALANCE_{period}.csv"
        fetch(path, "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/" + path.name, digest)
        frame = pd.read_csv(path, usecols=[0, 4, 5, 6], thousands=",")
        frame.columns = ["region", "end", "operator", "actual"]
        tables.append(frame[frame.region.isin(REGIONS)])
    frame = pd.concat(tables)
    frame["start"] = pd.to_datetime(frame.end, format="%m/%d/%Y %I:%M:%S %p") - pd.Timedelta(hours=1)
    stop = "2026-12-01" if extend else "2026-06-30"
    hours = pd.date_range("2025-07-02", stop, inclusive="left", freq="h")
    days = hours[::24].values.astype("datetime64[D]")

    def matrix(name):
        wide = frame.pivot(index="start", columns="region", values=name).reindex(hours)[REGIONS]
        return wide.to_numpy().reshape(len(days), 24, len(REGIONS)).transpose(0, 2, 1)
    actual, operator = matrix("actual"), matrix("operator")
    if extend:
        panel = np.stack([actual, operator]).astype("<f8")
        digest = hashlib.sha256(panel.tobytes()).hexdigest()
        if digest != "0d30697bcf262cefb4caafecd02ba33f38a2eb68247558193f5da51ef95361f0":
            raise ValueError("The EIA readings or forecasts changed through November 2026")
    return days, actual, operator


def load_pipeline(cache, device):
    from chronos import BaseChronosPipeline

    folder = cache / "chronos-3-base"
    folder.mkdir(exist_ok=True)
    for name, digest in [
        ("config.json", "1ddbfda3e4cdd21e7c00868d15e23a2d4ae7ec2c6afef832cd487518b246322b"),
        ("model.safetensors", "ff8ec0605f8fa6114fa8b9a379a016babb547c7dada91c007ac9bea7643a8ccc"),
    ]:
        fetch(folder / name, f"https://huggingface.co/amazon/chronos-3-base/resolve/{REV}/{name}", digest)
    return BaseChronosPipeline.from_pretrained(str(folder), device_map=device)


def point(model, contexts, horizon, joint):
    _, forecasts = model.predict_quantiles(
        contexts, prediction_length=horizon, quantile_levels=[0.5], cross_learning=joint)
    return np.stack([f[0].float().cpu().numpy() for f in forecasts])


def generate_grid(model, cache, extend=False, covariate=False):
    days, actual, operator = grid(cache, extend)
    forecasts = []
    t = perf_counter()
    for i in np.flatnonzero(days >= START):
        # Joint attention sees the 12 simultaneous histories, never another origin.
        history = actual[i-56:i].transpose(1, 0, 2).reshape(len(REGIONS), 1, -1)
        contexts = history.astype("f4")
        if covariate:
            previous = operator[i-56:i].transpose(1, 0, 2).reshape(len(REGIONS), -1)
            contexts = [dict(target=h[0], past_covariates={"published": past.astype("f4")},
                             future_covariates={"published": future.astype("f4")})
                        for h, past, future in zip(contexts, previous, operator[i], strict=True)]
        forecasts.append(point(model, contexts, 24, True))
        if len(forecasts) % 50 == 1:
            print(days[i], len(forecasts), perf_counter() - t, flush=True)
    name = "grid-covariate" if covariate else "grid-base"
    path = cache / (name + ("-extended" if extend else "") + ".npz")
    np.savez_compressed(path, dates=days[days >= START],
                        base=np.stack(forecasts), seconds=perf_counter() - t)


def generate_series(model, cache):
    # Overlapping contexts from different origins must never attend to each other.
    predictions = {}
    with np.load(cache / "series-contexts.npz") as contexts:
        for name, history in contexts.items():
            horizon = int(name.split("_")[-1])
            predictions[name] = point(model, history, horizon, False)
            print(name, predictions[name].shape, flush=True)
    np.savez_compressed(cache / "series-base.npz", **predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--series", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    pipeline = load_pipeline(args.cache, args.device)
    if args.series:
        generate_series(pipeline, args.cache)
        raise SystemExit
    if args.extend:
        generate_grid(pipeline, args.cache, extend=True, covariate=True)
    generate_grid(pipeline, args.cache, extend=args.extend)
