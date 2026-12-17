"""Turn the Pi benchmark JSON files into the FP32 baseline table for the Sprint 1 report.

    python bench_summary.py results/onnx_fp32_saferoute-pi.json reports/benchmark_api_pi_320_t4.json ...

Checks each row against the proposal's targets: mean <= 100 ms, P95 <= 150 ms, >= 10 FPS,
memory <= 512 MB. Prints Markdown tables; paste them into the report's Benchmarks section.
"""
import json
import sys

SLA = {"mean_ms": 100, "p95_ms": 150, "fps": 10, "mem_mb": 512}


def mark(ok):
    return "meets" if ok else "MISSES"


def main(paths):
    onnx_rows, api_rows = [], []
    for p in paths:
        d = json.load(open(p))
        if "runs" in d:
            onnx_rows += [(d.get("host"), r) for r in d["runs"]]
        elif "round_trip_client" in d:
            api_rows.append(d)
    if onnx_rows:
        print("### In-process ONNX Runtime FP32 on the Pi (20 warm-up + 200 timed)\n")
        print("| Model | Size | Threads | Mean ms | P50 ms | P95 ms | FPS | Peak RSS MB | Temp C | Throttled | Target |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in onnx_rows:
            ok = (r["mean_ms"] <= SLA["mean_ms"] and r["p95_ms"] <= SLA["p95_ms"] and r["fps"] >= SLA["fps"]
                  and r["peak_rss_mb"] <= SLA["mem_mb"])
            s = r["soc_after"]
            print(f"| {r['model']} | {r['input_size']} | {r['threads']} | {r['mean_ms']} | {r['p50_ms']} | "
                  f"{r['p95_ms']} | {r['fps']} | {r['peak_rss_mb']} | {s.get('temp_c')} | {s.get('throttled')} | {mark(ok)} |")
        print()
    if api_rows:
        print("### FastAPI /detect/image from a LAN client (full cascade, JPEG upload)\n")
        print("| Run | Mean ms | P50 ms | P95 ms | Server pipeline mean ms | FPS (sequential) | Target |")
        print("|---|---|---|---|---|---|---|")
        for d in api_rows:
            rt = d["round_trip_client"]
            ok = rt["mean_ms"] <= SLA["mean_ms"] and rt["p95_ms"] <= SLA["p95_ms"] and d["throughput_fps_sequential"] >= SLA["fps"]
            print(f"| {d.get('tag')} | {rt['mean_ms']} | {rt['p50_ms']} | {rt['p95_ms']} | "
                  f"{d['model_pipeline']['mean_ms']} | {d['throughput_fps_sequential']} | {mark(ok)} |")
        print()
    if not (onnx_rows or api_rows):
        sys.exit("no benchmark JSON given")


if __name__ == "__main__":
    main(sys.argv[1:])
