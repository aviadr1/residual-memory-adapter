"""Check provenance and arithmetic separately from quality. Exit nonzero on mixed timings."""

import json
import math
import sys
from pathlib import Path


def check(data, cache):
    errors = []
    for ds, block in data["datasets"].items():
        comp = block["compute"]

        def require(condition, message):
            if not condition:
                errors.append(f"{ds}: {message}")

        for base in ["logistic", "sota_cal"]:
            for arm, key in [("fast", "alpha"), ("hybrid", "gamma")]:
                choice = block["selection"][base][arm]
                rates = block["activation"][base + "_" + arm]
                if not choice["active"]:
                    require(
                        choice[key] == 0
                        and not rates["active"]
                        and rates["nonzero_candidate_rate"]
                        == rates["nonzero_query_rate"]
                        == 0,
                        f"invalid inactive {base}_{arm}",
                    )
        p = comp["per_query_ms"]
        med = comp["latency_sample"]["median_ms"]
        stages = comp["stages"]
        saved = json.loads((cache / "features" / f"{ds}.timing.json").read_text())
        for key, value in saved["stages"].items():
            require(stages.get(key) == value, f"stale stage {key}")
        for key, value in saved["memory_bytes"].items():
            require(
                comp["memory_bytes"].get(key) == value,
                f"stale memory measurement {key}",
            )
        n = block["queries"]["test"]

        def ms(stage, count=n):
            return stages[stage]["wall_s"] * 1000 / count

        expected = {
            "shared_first_stage": ms("query_encoding_test") + ms("retrieval_test"),
            "logistic_cpu": ms("bm25_test") + ms("logistic_score_test"),
            "fast_adapter_cpu": ms("fast_score_test_logistic"),
            "pair_cpu": ms("pair_score_test"),
        }
        expected["logistic_fast_cpu"] = (
            expected["logistic_cpu"] + expected["fast_adapter_cpu"]
        )
        for model in ["minilm", "sota"]:
            for device in ["gpu", "cpu"]:
                key = f"{model}_{device}"
                expected[key] = ms(
                    f"{model}_rerank_test_{device}", n if device == "gpu" else 16
                )
        for key, value in expected.items():
            require(
                math.isclose(p[key], value, rel_tol=1e-10), f"invalid arithmetic {key}"
            )
            require(
                isinstance(med.get(key), (float, int)) and 0 < med[key] < math.inf,
                f"missing latency {key}",
            )
        for key, value in saved["latency_sample"]["median_ms"].items():
            if key in expected:
                require(med.get(key) == value, f"stale latency {key}")
    for key in ["weights_minilm", "weights_sota"]:
        sizes = {b["compute"]["memory_bytes"][key] for b in data["datasets"].values()}
        if len(sizes) != 1:
            errors.append(f"inconsistent {key}: {sorted(sizes)}")
    return errors


if __name__ == "__main__":
    issues = check(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
    print(json.dumps(issues, indent=2))
    raise SystemExit(int(bool(issues)))
