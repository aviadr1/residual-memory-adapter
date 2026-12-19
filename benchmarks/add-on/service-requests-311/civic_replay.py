"""Run, time-check, summarize, and tabulate the three 311 service-request replications.

CLI (run from this directory or repo root):
    python civic_replay.py run [--cache DIR] [--workers N] [--streams ...]
    python civic_replay.py timing-check [--cache DIR] [--streams ...]
    python civic_replay.py summarize [--cache DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
ROOT = STUDIES.parent.parent
PO = STUDIES / "delivery-pending-orders"
sys.path[:0] = [str(p) for p in (HERE, PO, STUDIES / "common", STUDIES / "delivery-olist")]

import arms  # noqa: E402
import civic  # noqa: E402
import olist_strong_base  # noqa: E402
import replay  # noqa: E402
import run_experiment  # noqa: E402
import test_civic_leakage  # noqa: E402

STREAMS = tuple(civic.STREAMS)
LAGGED_ARMS = ("arm1_plain", "arm4_regional")
UNITS = [(arm, 0) for arm in arms.ARMS] + [
    (arm, lag) for lag in (1, 3) for arm in LAGGED_ARMS
]
ARM_LABELS = tuple(arm + (f"_lag{lag}" if lag else "") for arm, lag in UNITS)
TIMING_ARMS = ("arm1_plain", "arm0_frozen_regional")
PAIRS = [
    ("arm4_regional", "arm1_plain"),
    ("arm2_bias", "arm1_plain"),
    ("arm3_global", "arm1_plain"),
    ("arm4_regional", "arm2_bias"),
    ("arm4_regional", "arm3_global"),
    ("arm5_strong", "arm1_plain"),
    ("arm4_regional", "arm5_strong"),
    ("arm6_strong_regional", "arm5_strong"),
    ("arm6_strong_regional", "arm4_regional"),
    ("arm0_frozen_regional", "arm1_plain"),
    ("arm0_frozen_regional", "frozen"),
    ("arm4_regional_lag1", "arm1_plain_lag1"),
    ("arm4_regional_lag3", "arm1_plain_lag3"),
]
_CODE_FILES = (
    ("omhc.py", PO / "omhc.py"),
    ("arms.py", PO / "arms.py"),
    ("backlog.py", PO / "backlog.py"),
    ("civic.py", HERE / "civic.py"),
    ("delivery.py", ROOT / "src" / "residual_memory_adapter" / "delivery.py"),
)
_LOSS_COLS = ["stream", "date", "seed", "arm", "n", "sse", "sae", "bias"]


def protocol_sha256(path: Path | str = HERE / "protocol.md") -> str:
    """SHA-256 of the protocol file with CRLF normalized to LF."""
    p = Path(path)
    if not p.exists():
        raise RuntimeError(f"{p.name} is missing; commit the protocol before running")
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _code_hashes() -> dict[str, str]:
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in _CODE_FILES}


def _manifest_sha256(cache: Path, stream: str) -> str:
    path = Path(cache) / stream / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"missing manifest: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _matches(record: dict, proto: str, manifest_sha: str, code: dict[str, str]) -> bool:
    return (
        record.get("protocol_sha256") == proto
        and record.get("manifest_sha256") == manifest_sha
        and record.get("code_hashes") == code
    )


def _label(arm: str, lag_days: int) -> str:
    return arm + (f"_lag{lag_days}" if lag_days else "")


def _stream_pickle(cache: Path, stream_name: str, manifest_sha: str, code: dict[str, str]) -> Path:
    run_dir = Path(cache) / "runs" / stream_name
    run_dir.mkdir(parents=True, exist_ok=True)
    pkl = run_dir / f"stream_{manifest_sha[:12]}_{code['civic.py'][:12]}.pkl"
    if not pkl.exists():
        stream = civic.load(stream_name, cache)
        tmp = pkl.with_suffix(".pkl.tmp")
        with tmp.open("wb") as fh:
            pickle.dump(stream, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(pkl)
    return pkl


def _load_stream_fast(pkl: Path) -> civic.Stream:
    with pkl.open("rb") as fh:
        return pickle.load(fh)


def _run_one_unit(
    pkl_path: str,
    stream_name: str,
    seed: int,
    arm: str,
    lag_days: int,
    workers: int,
    proto: str,
    manifest_sha: str,
    code: dict[str, str],
    out_path: str,
) -> dict:
    stream = _load_stream_fast(Path(pkl_path))
    losses, timing = arms.run_unit(
        stream.data,
        seed,
        arm,
        regions=stream.regions,
        n_regions=stream.n_regions,
        start=civic.START,
        stop=civic.STOP,
        frozen_end=civic.FROZEN_END,
        lag_days=lag_days,
    )
    label = _label(arm, lag_days)
    timing_rec = {
        "stream": stream_name,
        "seed": int(seed),
        "arm": label,
        "seconds": float(timing["seconds"]),
        "cpu_seconds": float(timing["cpu_seconds"]),
        "workers": int(workers),
    }
    payload = {
        "protocol_sha256": proto,
        "manifest_sha256": manifest_sha,
        "code_hashes": code,
        "stream": stream_name,
        "seed": int(seed),
        "arm": label,
        "arm_name": arm,
        "lag_days": int(lag_days),
        "timing": timing_rec,
        "losses": losses.to_dict(orient="records"),
    }
    _write_json(Path(out_path), payload)
    return timing_rec


def _finite(val, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} is not finite: {val!r}")
    return out


def verdict(streams: dict) -> dict:
    """Apply the locked decision rules to the three stream summaries."""
    if not isinstance(streams, dict) or set(streams.keys()) != set(STREAMS):
        raise ValueError(f"streams keys must be exactly {list(STREAMS)}, got {sorted(streams)}")
    g, lo1, lo2, lag1 = {}, {}, {}, {}
    r0, r1, r2, r4, r5, cpu_ratio = {}, {}, {}, {}, {}, {}
    for s in STREAMS:
        block = streams[s]
        c, m = block["contrasts"], block["metrics"]
        g[s] = _finite(c["arm4_regional_vs_arm1_plain"]["rmse_gain_pct"], f"{s}.gain")
        lo1[s] = _finite(c["arm4_regional_vs_arm1_plain"]["rmse_ci95_pct"][0], f"{s}.lo1")
        lo2[s] = _finite(c["arm6_strong_regional_vs_arm5_strong"]["rmse_ci95_pct"][0], f"{s}.lo2")
        lag1[s] = _finite(c["arm4_regional_lag1_vs_arm1_plain_lag1"]["rmse_gain_pct"], f"{s}.lag1")
        r0[s] = _finite(m["arm0_frozen_regional"]["rmse"], f"{s}.arm0")
        r1[s] = _finite(m["arm1_plain"]["rmse"], f"{s}.arm1")
        r2[s] = _finite(m["arm2_bias"]["rmse"], f"{s}.arm2")
        r4[s] = _finite(m["arm4_regional"]["rmse"], f"{s}.arm4")
        r5[s] = _finite(m["arm5_strong"]["rmse"], f"{s}.arm5")
        cpu_ratio[s] = _finite(block["cpu_ratio_frozen_regional_vs_plain"], f"{s}.cpu_ratio")

    mean_gain = sum(g.values()) / len(STREAMS)
    kill = (sum(v <= 0 for v in g.values()) >= 2) or (mean_gain <= 0)
    pass1 = {s: bool(lo1[s] > 0 and r4[s] < r2[s]) for s in STREAMS}
    level_one = bool(
        (not kill)
        and pass1["chicago_sanitation"]
        and sum(pass1.values()) >= 2
        and mean_gain >= 2
    )
    pass2 = {s: bool(lo2[s] > 0) for s in STREAMS}
    level_two = bool(pass2["chicago_sanitation"] and sum(pass2.values()) >= 2)
    features_match = bool(sum(r5[s] <= r4[s] for s in STREAMS) >= 2)
    new_york_only = bool(
        (not kill)
        and pass1["nyc_hpd"]
        and pass1["nyc_dep"]
        and not pass1["chicago_sanitation"]
    )

    if kill:
        outcome = "kill"
        first_sentence = "The effect did not travel beyond Olist."
    elif level_one and level_two:
        outcome = "confirmed_add_on"
        first_sentence = "Confirmed as an add-on to a strong model."
    elif level_one and features_match:
        outcome = "waiting_counts_as_features"
        first_sentence = "Add the counts to the model; the add-on is not needed."
    elif level_one:
        outcome = "add_on_to_plain_only"
        first_sentence = (
            "The correction helps the plain monthly model "
            "but is not confirmed on top of the count features."
        )
    elif new_york_only:
        outcome = "new_york_only"
        first_sentence = "New York only."
    else:
        outcome = "weaker_than_olist"
        first_sentence = f"Weaker than Olist's 4.91%: mean gain {mean_gain:.2f}%."

    same_day_streams = [s for s in STREAMS if g[s] > 0 and lag1[s] <= 0]
    same_day_only = bool(same_day_streams)
    cpu_win_streams = [s for s in STREAMS if cpu_ratio[s] < 1 and r0[s] <= r1[s]]
    sentences = [first_sentence]
    if same_day_only:
        sentences.append("Holds only if closures are reported the same day, which was not verified.")

    return {
        "gain_pct": g,
        "mean_gain_pct": mean_gain,
        "kill": kill,
        "pass1": pass1,
        "level_one": level_one,
        "pass2": pass2,
        "level_two": level_two,
        "features_match": features_match,
        "new_york_only": new_york_only,
        "outcome": outcome,
        "same_day_streams": same_day_streams,
        "same_day_only": same_day_only,
        "cpu_win_streams": cpu_win_streams,
        "sentences": sentences,
    }


def render_tables(results: dict, olist: dict) -> str:
    """Render all Markdown tables strictly from the saved civic and Olist result dicts."""
    lines: list[str] = []
    for s in STREAMS:
        block = results["streams"][s]
        metrics = block["metrics"]
        contrasts = block["contrasts"]
        cpu = block["cpu_seconds_mean"]
        lines += [
            f"### `{s}`",
            "",
            "| Arm | RMSE | MAE | Bias | Mean CPU s |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for label in ARM_LABELS:
            m = metrics[label]
            lines.append(
                f"| {label} | {m['rmse']:.3f} | {m['mae']:.3f} | {m['bias']:+.3f} | {cpu[label]:.2f} |"
            )
        lines += [
            "",
            "| Candidate vs control | RMSE gain, % | RMSE 95% interval | MAE gain, % | Months lower RMSE |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for cand, ctrl in PAIRS:
            c = contrasts[f"{cand}_vs_{ctrl}"]
            lo, hi = c["rmse_ci95_pct"]
            lines.append(
                f"| {cand} vs {ctrl} | {c['rmse_gain_pct']:.2f} | [{lo:.2f}, {hi:.2f}] | "
                f"{c['mae_gain_pct']:.2f} | {c['months_lower_rmse']} of {c['months']} |"
            )
        lines.append("")

    lines += [
        "### Delayed closures",
        "",
        "| Stream | Lag 0 RMSE gain, % | Lag 1 RMSE gain, % | Lag 3 RMSE gain, % |",
        "| --- | ---: | ---: | ---: |",
    ]
    for s in STREAMS:
        c = results["streams"][s]["contrasts"]
        g0 = c["arm4_regional_vs_arm1_plain"]["rmse_gain_pct"]
        g1 = c["arm4_regional_lag1_vs_arm1_plain_lag1"]["rmse_gain_pct"]
        g3 = c["arm4_regional_lag3_vs_arm1_plain_lag3"]["rmse_gain_pct"]
        lines.append(f"| {s} | {g0:.2f} | {g1:.2f} | {g3:.2f} |")
    lines.append("")

    tc = {(row["stream"], row["arm"]): row["cpu_seconds"] for row in results["timing_check"]}
    lines += [
        "### Serial CPU timing (seed 42)",
        "",
        "| Stream | `arm0_frozen_regional` CPU s | `arm1_plain` CPU s | CPU ratio (`arm0` / `arm1`) | `arm0` RMSE | `arm1` RMSE |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in STREAMS:
        block = results["streams"][s]
        c0 = tc[(s, "arm0_frozen_regional")]
        c1 = tc[(s, "arm1_plain")]
        ratio = block["cpu_ratio_frozen_regional_vs_plain"]
        r0 = block["metrics"]["arm0_frozen_regional"]["rmse"]
        r1 = block["metrics"]["arm1_plain"]["rmse"]
        lines.append(f"| {s} | {c0:.2f} | {c1:.2f} | {ratio:.3f} | {r0:.3f} | {r1:.3f} |")
    lines.append("")

    lines += [
        "### Hypothesis read-out (`arm6_strong_regional` vs `arm5_strong`)",
        "",
        "| Stream | Months | Months bias smaller | Months gain > 0 | Rank corr `|bias|` vs gain | Top-third gain, % | Rest gain, % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in STREAMS:
        h = results["streams"][s]["hypothesis"]
        lines.append(
            f"| {s} | {h['months']} | {h['months_bias_smaller']} | {h['months_gain_positive']} | "
            f"{h['rank_corr_absbias_gain']:+.3f} | {h['gain_top_third_pct']:.2f} | {h['gain_rest_pct']:.2f} |"
        )
    lines.append("")

    lines += [
        "### Olist strong-base control",
        "",
        olist_strong_base.render_table(olist),
    ]
    return "\n".join(lines)


def cmd_run(cache: Path, workers: int, streams: tuple[str, ...]) -> None:
    proto = protocol_sha256()
    code = _code_hashes()
    jobs = []
    for s in streams:
        manifest_sha = _manifest_sha256(cache, s)
        run_dir = Path(cache) / "runs" / s
        run_dir.mkdir(parents=True, exist_ok=True)
        pkl = _stream_pickle(cache, s, manifest_sha, code)
        gate_path = run_dir / "gate.json"
        gate_ok = False
        if gate_path.exists():
            saved_gate = json.loads(gate_path.read_text(encoding="utf-8"))
            if _matches(saved_gate, proto, manifest_sha, code) and saved_gate["gate"].get("passed"):
                gate_ok = True
        if not gate_ok:
            stream = _load_stream_fast(pkl)
            gate = test_civic_leakage.check_stream(stream)
            _write_json(
                gate_path,
                {
                    "protocol_sha256": proto,
                    "manifest_sha256": manifest_sha,
                    "code_hashes": code,
                    "stream": s,
                    "gate": gate,
                },
            )
            print(f"gate {s}: {gate}", flush=True)

        for seed in replay.SEEDS:
            for arm, lag_days in UNITS:
                label = _label(arm, lag_days)
                unit_path = run_dir / f"{label}_seed{seed}.json"
                if unit_path.exists():
                    saved = json.loads(unit_path.read_text(encoding="utf-8"))
                    if _matches(saved, proto, manifest_sha, code):
                        continue
                jobs.append((str(pkl), s, seed, arm, lag_days, workers, proto, manifest_sha, code, str(unit_path)))

    if not jobs:
        print("all requested units already cached and valid", flush=True)
        return
    print(f"running {len(jobs)} missing units with {workers} workers", flush=True)
    if workers <= 1:
        for job in jobs:
            t = _run_one_unit(*job)
            print(f"done {t['stream']} {t['arm']} seed {t['seed']} ({t['cpu_seconds']:.1f}s cpu)", flush=True)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run_one_unit, *job): job for job in jobs}
        for future in as_completed(futures):
            t = future.result()
            print(f"done {t['stream']} {t['arm']} seed {t['seed']} ({t['cpu_seconds']:.1f}s cpu)", flush=True)


def cmd_timing_check(cache: Path, streams: tuple[str, ...]) -> None:
    proto = protocol_sha256()
    code = _code_hashes()
    for s in streams:
        manifest_sha = _manifest_sha256(cache, s)
        run_dir = Path(cache) / "runs" / s
        pkl = _stream_pickle(cache, s, manifest_sha, code)
        stream = _load_stream_fast(pkl)
        for arm in TIMING_ARMS:
            unit_path = run_dir / f"{arm}_seed42.json"
            if not unit_path.exists():
                raise RuntimeError(f"missing unit {unit_path}; run `civic_replay.py run` first")
            saved = json.loads(unit_path.read_text(encoding="utf-8"))
            if saved.get("protocol_sha256") != proto:
                raise RuntimeError(f"protocol changed after scoring began ({unit_path})")
            if not _matches(saved, proto, manifest_sha, code):
                raise RuntimeError(f"stale cached unit ({unit_path})")
            losses, timing = arms.run_unit(
                stream.data,
                42,
                arm,
                regions=stream.regions,
                n_regions=stream.n_regions,
                start=civic.START,
                stop=civic.STOP,
                frozen_end=civic.FROZEN_END,
                lag_days=0,
            )
            expected = pd.DataFrame(saved["losses"])
            if list(losses.columns) != list(expected.columns) or len(losses) != len(expected):
                raise ValueError(f"timing-check shape mismatch for {s} {arm}")
            for col in losses.columns:
                a, b = losses[col].to_numpy(), expected[col].to_numpy()
                if a.dtype.kind == "f":
                    if not np.array_equal(a, b):
                        diff = float(np.max(np.abs(a - b)))
                        raise ValueError(f"timing-check mismatch for {s} {arm} col {col}: max diff {diff}")
                elif not np.array_equal(a, b):
                    raise ValueError(f"timing-check mismatch for {s} {arm} col {col}")
            rec = {
                "stream": s,
                "seed": 42,
                "arm": arm,
                "seconds": float(timing["seconds"]),
                "cpu_seconds": float(timing["cpu_seconds"]),
                "workers": 1,
            }
            _write_json(
                run_dir / f"timing_check_{arm}_seed42.json",
                {
                    "protocol_sha256": proto,
                    "manifest_sha256": manifest_sha,
                    "code_hashes": code,
                    "timing": rec,
                },
            )
            print(f"timing-check {s} {arm}: {rec['cpu_seconds']:.2f}s cpu ({rec['seconds']:.2f}s wall)", flush=True)


def cmd_summarize(cache: Path, out: Path) -> None:
    proto = protocol_sha256()
    code = _code_hashes()
    sources_path = HERE / "results" / "civic-sources.json"
    if not sources_path.exists():
        raise RuntimeError(f"missing {sources_path}; run `civic.py sources` first")
    sources = json.loads(sources_path.read_text(encoding="utf-8"))

    loss_frames = []
    leakage_gate = {}
    timings = []
    timing_check = []
    stream_summaries = {}

    for s in STREAMS:
        manifest_sha = _manifest_sha256(cache, s)
        run_dir = Path(cache) / "runs" / s

        gate_path = run_dir / "gate.json"
        if not gate_path.exists():
            raise RuntimeError(f"missing leakage gate result: {gate_path}")
        saved_gate = json.loads(gate_path.read_text(encoding="utf-8"))
        if saved_gate.get("protocol_sha256") != proto:
            raise RuntimeError(f"protocol changed after scoring began ({gate_path})")
        if not _matches(saved_gate, proto, manifest_sha, code) or not saved_gate["gate"].get("passed"):
            raise RuntimeError(f"invalid or failed leakage gate ({gate_path})")
        g = saved_gate["gate"]
        base_arms = list(dict.fromkeys(a.split("_lag")[0] for a in g["arms"]))
        leakage_gate[s] = {
            "passed": bool(g["passed"]),
            "checked_days": int(g["checked_days"]),
            "arms": base_arms,
            "lags": [int(x) for x in g["lags"]],
        }

        s_frames = []
        s_timings = []
        for seed in replay.SEEDS:
            for arm, lag_days in UNITS:
                label = _label(arm, lag_days)
                unit_path = run_dir / f"{label}_seed{seed}.json"
                if not unit_path.exists():
                    raise RuntimeError(f"missing unit: {unit_path}")
                saved = json.loads(unit_path.read_text(encoding="utf-8"))
                if saved.get("protocol_sha256") != proto:
                    raise RuntimeError(f"protocol changed after scoring began ({unit_path})")
                if not _matches(saved, proto, manifest_sha, code):
                    raise RuntimeError(f"stale cached unit ({unit_path})")
                t = saved["timing"]
                t_clean = {
                    "stream": s,
                    "seed": int(seed),
                    "arm": label,
                    "seconds": float(t["seconds"]),
                    "cpu_seconds": float(t["cpu_seconds"]),
                    "workers": int(t["workers"]),
                }
                s_timings.append(t_clean)
                timings.append(t_clean)
                s_frames.append(pd.DataFrame(saved["losses"]))

        s_tc = {}
        for arm in TIMING_ARMS:
            tc_path = run_dir / f"timing_check_{arm}_seed42.json"
            if not tc_path.exists():
                raise RuntimeError(f"missing timing check: {tc_path}")
            saved_tc = json.loads(tc_path.read_text(encoding="utf-8"))
            if saved_tc.get("protocol_sha256") != proto:
                raise RuntimeError(f"protocol changed after scoring began ({tc_path})")
            if not _matches(saved_tc, proto, manifest_sha, code):
                raise RuntimeError(f"stale timing check ({tc_path})")
            rec = saved_tc["timing"]
            tc_clean = {
                "stream": s,
                "seed": 42,
                "arm": arm,
                "seconds": float(rec["seconds"]),
                "cpu_seconds": float(rec["cpu_seconds"]),
                "workers": 1,
            }
            s_tc[arm] = tc_clean["cpu_seconds"]
            timing_check.append(tc_clean)

        s_losses = pd.concat(s_frames, ignore_index=True).sort_values(["date", "seed", "arm"]).reset_index(drop=True)
        summary = arms.summarize(s_losses, PAIRS)
        summary["hypothesis"] = arms.hypothesis_readout(s_losses)
        summary["cpu_seconds_mean"] = {
            label: float(np.mean([t["cpu_seconds"] for t in s_timings if t["arm"] == label]))
            for label in ARM_LABELS
        }
        summary["cpu_ratio_frozen_regional_vs_plain"] = float(s_tc["arm0_frozen_regional"] / s_tc["arm1_plain"])
        stream_summaries[s] = summary

        s_losses.insert(0, "stream", s)
        loss_frames.append(s_losses[_LOSS_COLS])

    out.mkdir(parents=True, exist_ok=True)
    losses_path = out / "civic-losses.csv.gz"
    all_losses = pd.concat(loss_frames, ignore_index=True).sort_values(["stream", "date", "seed", "arm"]).reset_index(drop=True)
    all_losses.to_csv(losses_path, index=False, lineterminator="\n")
    losses_sha = hashlib.sha256(losses_path.read_bytes()).hexdigest()

    result = {
        "protocol_sha256": proto,
        "losses_sha256": losses_sha,
        "parameters": run_experiment.LOCKED_PARAMS,
        "seeds": list(replay.SEEDS),
        "start": str(civic.START.date()),
        "stop": str(civic.STOP.date()),
        "sources": sources,
        "leakage_gate": leakage_gate,
        "streams": stream_summaries,
        "timings": timings,
        "timing_check": timing_check,
        "verdict": verdict(stream_summaries),
    }
    _write_json(out / "civic-results.json", result)
    print(f"wrote {losses_path} ({len(all_losses):,} rows) and {out / 'civic-results.json'}", flush=True)
    print("verdict:", result["verdict"]["outcome"], result["verdict"]["sentences"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--cache", type=Path, default=civic.DEFAULT_CACHE)
    p_run.add_argument("--workers", type=int, default=8)
    p_run.add_argument("--streams", nargs="+", choices=STREAMS, default=STREAMS)

    p_tc = sub.add_parser("timing-check")
    p_tc.add_argument("--cache", type=Path, default=civic.DEFAULT_CACHE)
    p_tc.add_argument("--streams", nargs="+", choices=STREAMS, default=STREAMS)

    p_sum = sub.add_parser("summarize")
    p_sum.add_argument("--cache", type=Path, default=civic.DEFAULT_CACHE)
    p_sum.add_argument("--out", type=Path, default=HERE / "results")

    args = parser.parse_args()
    if args.command == "run":
        cmd_run(args.cache, args.workers, tuple(args.streams))
    elif args.command == "timing-check":
        cmd_timing_check(args.cache, tuple(args.streams))
    else:
        cmd_summarize(args.cache, args.out)


if __name__ == "__main__":
    main()
