"""Download and prepare the three municipal service request streams."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
from http.client import HTTPException
import io
import json
from pathlib import Path
import sys
import time
from typing import NamedTuple
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
sys.path[:0] = [str(path) for path in (HERE, STUDIES / "delivery-pending-orders",
                                      STUDIES / "common", STUDIES / "delivery-olist")]

START, STOP = pd.Timestamp("2022-01-01"), pd.Timestamp("2026-01-01")
FIRST = pd.Timestamp("2021-01-01")
FROZEN_END = pd.Timestamp("2021-12-02")
DEFAULT_CACHE = Path.home() / ".cache/rma-forecast/civic"

NYC_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
NYC_COLUMNS = tuple("unique_key created_date closed_date complaint_type descriptor "
                    "location_type incident_zip incident_address borough community_board "
                    "open_data_channel_type latitude longitude".split())
CHICAGO_COLUMNS = tuple("sr_number sr_type origin created_date closed_date street_address "
                        "zip_code ward community_area latitude longitude duplicate "
                        "parent_sr_number".split())
STREAMS = {
    "nyc_hpd": (NYC_URL, "agency='HPD'", NYC_COLUMNS),
    "nyc_dep": (NYC_URL, "agency='DEP'", NYC_COLUMNS),
    "chicago_sanitation": ("https://data.cityofchicago.org/resource/v6vf-nfxy.csv",
                           "owner_department='Streets and Sanitation'", CHICAGO_COLUMNS),
}
NYC_REGIONS = {name: i for i, name in enumerate(
    ("BRONX", "BROOKLYN", "MANHATTAN", "QUEENS", "STATEN ISLAND"))}
NYC_FEATURES = ("complaint_type", "descriptor", "n_rows", "location_type", "incident_zip",
                "borough", "community_board", "open_data_channel_type", "latitude", "longitude")
CHICAGO_FEATURES = ("sr_type", "n_rows", "origin", "zip_code", "ward", "community_area",
                    "latitude", "longitude")
TEXT_FEATURES = {"complaint_type", "descriptor", "location_type", "borough", "community_board",
                 "open_data_channel_type", "sr_type", "origin"}
CAP = pd.Timedelta(days=30)


class Stream(NamedTuple):
    name: str
    data: tuple
    regions: np.ndarray
    n_regions: int
    feature_names: tuple
    n_rows: int


def _windows():
    edges = pd.date_range(FIRST, STOP, freq="MS")
    for left, right in zip(edges[:-1], edges[1:]):
        yield left.strftime("%Y-%m"), left.isoformat(), right.isoformat()


def _query(url, query):
    request = Request(f"{url}?{urlencode({'$query': query})}",
                      headers={"User-Agent": "rma-forecast-research/1.0"})
    with urlopen(request, timeout=180) as response:
        return response.read()


def _csv_rows(raw):
    return csv.reader(io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig", newline=""),
                      strict=True)


def _download_month(stream, month, left, right):
    url, where, columns = STREAMS[stream]
    clause = f"where {where} and created_date >= '{left}' and created_date < '{right}'"
    expected = None
    for attempt in range(5):
        try:
            count_rows = list(_csv_rows(_query(url, f"select count(*) {clause}")))
            expected = int(count_rows[1][0])
            raw = _query(url, f"select {', '.join(columns)} {clause} limit {expected + 1}")
            rows = _csv_rows(raw)
            if tuple(next(rows, ())) != columns:
                raise ValueError("unexpected CSV header")
            count = 0
            for row in rows:
                if len(row) != len(columns):
                    raise ValueError(f"CSV row {count + 1} has {len(row)} columns")
                count += 1
            if count != expected:
                raise ValueError(f"received {count} rows")
            return raw, count
        except (OSError, HTTPException, ValueError, IndexError, csv.Error) as exc:
            detail = f"HTTP {exc.code} {exc.reason}" if isinstance(exc, HTTPError) else str(exc)
            if attempt == 4:
                raise RuntimeError(f"{stream} {month}: {detail} (count seen: {expected})") from exc
            time.sleep(2 ** (attempt + 1))


def _write_json(path, data):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def fetch(stream: str, cache=DEFAULT_CACHE) -> dict:
    """Resume the monthly download and return its manifest."""
    url, where, columns = STREAMS[stream]
    folder = Path(cache) / stream
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "manifest.json"
    manifest = {"stream": stream, "url": url, "where": where, "columns": list(columns),
                "fetched_utc": None, "months": {}, "n_rows": 0}
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
    for month, left, right in _windows():
        if month in manifest["months"]:
            continue
        raw, count = _download_month(stream, month, left, right)
        temp = folder / f"{month}.csv.gz.tmp"
        try:
            with gzip.open(temp, "wb") as output:
                output.write(raw)
            temp.replace(folder / f"{month}.csv.gz")
            manifest["months"][month] = {"rows": count, "sha256": hashlib.sha256(raw).hexdigest()}
            manifest["n_rows"] += count
            manifest["fetched_utc"] = datetime.now(timezone.utc).isoformat()
            _write_json(path, manifest)
        except OSError as exc:
            raise RuntimeError(f"{stream} {month}: {exc} (count seen: {count})") from exc
        print(f"{stream} {month}: {count:,} rows", flush=True)
    return manifest


def load_raw(stream: str, cache=DEFAULT_CACHE) -> pd.DataFrame:
    """Read and verify all 60 cached months before returning raw strings."""
    folder = Path(cache) / stream
    months = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["months"]
    frames = []
    for month, _, _ in _windows():
        if month not in months:
            raise FileNotFoundError(f"{stream} {month}: missing from {folder / 'manifest.json'}")
        try:
            with gzip.open(folder / f"{month}.csv.gz", "rb") as source:
                raw = source.read()
        except (EOFError, gzip.BadGzipFile) as exc:
            raise ValueError(f"{stream} {month}: invalid gzip: {exc}") from exc
        if hashlib.sha256(raw).hexdigest() != months[month]["sha256"]:
            raise ValueError(f"{stream} {month}: SHA-256 hash mismatch")
        frames.append(pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False))
    return pd.concat(frames, ignore_index=True)


def _dates(values):
    return pd.to_datetime(values, format="mixed", errors="coerce", utc=True).dt.tz_localize(None)


def _text(values):
    return values.astype("string").str.strip().str.upper().fillna("")


def group_filings(frame: pd.DataFrame, stream: str) -> pd.DataFrame:
    """Combine same-second requests at the same address and keep the lead row."""
    nyc = STREAMS[stream][0] == NYC_URL
    key = "unique_key" if nyc else "sr_number"
    address = "incident_address" if nyc else "street_address"
    created = _dates(frame["created_date"])
    rows = np.flatnonzero((created.ge(FIRST) & created.lt(STOP)).to_numpy())
    filing_times = created.iloc[rows].dt.floor("s")
    keys = frame[key].iloc[rows]
    closed = _dates(frame["closed_date"].iloc[rows])
    filings = pd.DataFrame({
        "created": filing_times.array,
        "key_order": (keys.map(int) if nyc else keys).array,
        "closed": closed.where(closed.ge(filing_times)).array,
    }, index=rows).sort_values(["created", "key_order"])
    filings["n_rows"] = 1

    address_keys = filings[["created"]].copy()
    for column in (address, "incident_zip") if nyc else (address,):
        address_keys[column] = _text(frame[column].iloc[filings.index]).str.replace(
            r"\s+", " ", regex=True).array
    address_keys = address_keys.loc[address_keys[address].ne("")]
    shared = address_keys.loc[address_keys.duplicated(keep=False)]
    if not shared.empty:
        members = shared.assign(lead=shared.index, closed=filings.loc[shared.index, "closed"])
        merged = members.groupby(list(shared.columns), sort=False).agg(
            lead=("lead", "first"), latest=("closed", "max"),
            closed_rows=("closed", "count"), n_rows=("closed", "size"),
        ).set_index("lead")
        filings = filings.drop(shared.index.difference(merged.index))
        filings.loc[merged.index, "n_rows"] = merged["n_rows"]
        filings.loc[merged.index, "closed"] = merged["latest"].where(
            merged["closed_rows"].eq(merged["n_rows"]))

    lead = frame.iloc[filings.index].reset_index(drop=True)
    deadline = filings["created"] + CAP
    receipt = filings["closed"].where(filings["closed"].lt(deadline), deadline)
    if nyc:
        region = _text(lead["borough"]).map(NYC_REGIONS).fillna(5)
    else:
        ward = pd.to_numeric(lead["ward"], errors="coerce")
        region = ward.where(ward.between(1, 50) & ward.mod(1).eq(0), 0)
    info = pd.DataFrame({
        "key": lead[key].astype(str),
        "created": filings["created"].to_numpy(dtype="datetime64[ns]"),
        "receipt": receipt.to_numpy(dtype="datetime64[ns]"),
        "y": ((receipt - filings["created"]) / pd.Timedelta(days=1)).to_numpy(),
        "n_rows": filings["n_rows"].to_numpy(dtype=np.int64),
        "region": region.to_numpy(dtype=np.int64),
    })
    return pd.concat([info, lead], axis=1)


def prepare(frame: pd.DataFrame, stream: str) -> Stream:
    """Encode filing-time features in first-seen order and cap closing times."""
    filings = group_filings(frame, stream)
    nyc = STREAMS[stream][0] == NYC_URL
    features = NYC_FEATURES if nyc else CHICAGO_FEATURES
    bought = pd.DatetimeIndex(filings["created"])
    receipt = pd.DatetimeIndex(filings["receipt"])
    x = np.empty((len(filings), len(features) + 3), dtype=np.float64)
    for i, feature in enumerate(features):
        values = filings[feature]
        if feature in TEXT_FEATURES:
            normalized = _text(values)
            x[:, i], _ = pd.factorize(normalized.mask(normalized.eq("")), sort=False)
        else:
            numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
            x[:, i] = np.where(np.isfinite(numbers), numbers, -1.0)
    x[:, -3], x[:, -2], x[:, -1] = bought.hour, bought.day_of_week, bought.month
    data = (x, bought, receipt, filings["y"].to_numpy(), np.full(len(filings), np.nan))
    return Stream(stream, data, filings["region"].to_numpy(), 6 if nyc else 51,
                  features + ("hour", "weekday", "month"), int(filings["n_rows"].sum()))


def load(stream: str, cache=DEFAULT_CACHE) -> Stream:
    return prepare(load_raw(stream, cache), stream)


def synthetic(*, days=150, per_day=60, n_regions=4, seed=0, first="2021-01-01") -> Stream:
    import arms

    data, regions, n_regions = arms.synthetic(days=days, per_day=per_day, n_regions=n_regions,
                                             seed=seed, first=first)
    return Stream("synthetic", data, regions, n_regions, ("x0", "x1", "x2", "x3"), len(regions))


def _source_stats(frame, stream):
    filings = group_filings(frame, stream)
    scored = filings["created"].ge(START)
    capped = filings["y"].eq(30)
    closing = filings.loc[scored & ~capped, "receipt"].dt.floor("s")
    shared = closing.value_counts().ge(51)
    n_rows = int(filings["n_rows"].sum())
    stats = {
        "n_rows": n_rows,
        "n_filings": len(filings),
        "n_scored_filings": int(scored.sum()),
        "n_open": int(capped.sum()),
        "n_dropped_created": len(frame) - n_rows,
        "shared_closing_instant_share": float(closing.map(shared).mean()) if len(closing) else 0.0,
    }
    if stream == "chicago_sanitation":
        stats["n_duplicate_flag"] = int(_text(frame["duplicate"]).eq("TRUE").sum())
    return stats


def _write_sources():
    sources = {}
    for stream in STREAMS:
        manifest = DEFAULT_CACHE / stream / "manifest.json"
        sources[stream] = json.loads(manifest.read_text(encoding="utf-8"))
        sources[stream]["stats"] = _source_stats(load_raw(stream), stream)
    path = HERE / "results" / "civic-sources.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("fetch")
    download.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    download.add_argument("--streams", nargs="+", choices=STREAMS, default=tuple(STREAMS))
    commands.add_parser("sources")
    args = parser.parse_args()
    if args.command == "fetch":
        for stream in args.streams:
            fetch(stream, args.cache)
    else:
        _write_sources()


if __name__ == "__main__":
    main()
