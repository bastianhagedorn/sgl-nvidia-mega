"""AgentX P90 interactivity from aiperf's profile_export.jsonl (stdlib only).

Metric: 1000 / P90 of the per-request full_response_inter_token_latency (ms) over the profiling-phase records
(warm-up records excluded), percentiles linearly interpolated. This is the slow end of the per-request token rate,
that is the P10 of per-request tok/s ("P90 interactivity"). The same statistic over aiperf's inter_token_latency is
printed as a variant.

usage: python3 p90.py PROFILE_EXPORT_JSONL [...]
"""

import json
import sys


def value(metrics, key):
    x = metrics.get(key)
    return x.get("value") if isinstance(x, dict) else x


def percentile(values, q):
    s = sorted(values)
    i = (len(s) - 1) * q
    lo = int(i)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def main(paths):
    for path in paths:
        with open(path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        prof = [
            r for r in rows if r.get("metadata", {}).get("benchmark_phase") != "warmup"
        ]
        out = [f"{path}: warm-up records excluded {len(rows) - len(prof)}"]
        for key, name in (
            ("full_response_inter_token_latency", "FR-ITL"),
            ("inter_token_latency", "ITL"),
        ):
            v = [
                float(value(r["metrics"], key))
                for r in prof
                if value(r["metrics"], key)
            ]
            if v:
                out.append(
                    f"{name}: n={len(v)} 1000/P90 {1000 / percentile(v, 0.9):.1f}"
                    f" 1000/P50 {1000 / percentile(v, 0.5):.1f}"
                )
        print("  ".join(out))


if __name__ == "__main__":
    main(sys.argv[1:])
