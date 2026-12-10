"""Command-line entry point for alpine shearing crew dispatch alignment."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from alpine_shearing_crew.http_api import create_http_server
from alpine_shearing_crew.pipeline import AlpineShearingPipeline
from alpine_shearing_crew.shearing_replay.service import ShearingReplayVerifier


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser with demo, bench, fault-replay, and serve subcommands."""
    parser = argparse.ArgumentParser(
        prog="alpine_shearing_crew",
        description="Alpine pasture shearing crew dispatch gradient alignment and parity CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end diagnostic demo and print JSON")
    p_demo.add_argument("--dataset", default=None, help="Optional pasture dataset JSON path")
    p_demo.add_argument("--db", default=":memory:", help="SQLite ledger path")

    p_bench = sub.add_parser("bench", help="Benchmark throughput, p95 latency, and memory")
    p_bench.add_argument("--items", type=int, default=240, help="Records per batch")
    p_bench.add_argument("--batches", type=int, default=8, help="Number of epochs to commit")
    p_bench.add_argument("--db", default=":memory:", help="SQLite ledger path")

    p_retry = sub.add_parser(
        "retry-bench",
        help="Burst idempotent timeout retries of one committed batch and report retry P95/memory",
    )
    p_retry.add_argument("--items", type=int, default=240, help="Records in the retried batch")
    p_retry.add_argument("--retries", type=int, default=96, help="Number of retry requests")
    p_retry.add_argument("--concurrency", type=int, default=32, help="Concurrent retry threads")
    p_retry.add_argument("--db", default=":memory:", help="SQLite ledger path")

    p_fault = sub.add_parser(
        "fault-replay",
        help="Verify single/micro/full/shuffled/sharded/padded parity and fault recovery",
    )
    p_fault.add_argument("--dataset", default=None, help="Optional pasture dataset JSON path")

    p_serve = sub.add_parser("serve", help="Start stdlib ThreadingHTTPServer REST API")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind port")
    p_serve.add_argument(
        "--db",
        default=os.environ.get("ALPINE_SHEARING_DB", ":memory:"),
        help="SQLite WAL database path",
    )
    return parser


def _ranking_signature(body: dict) -> list[tuple]:
    return [
        (camp["rank"], camp["camp_id"], camp["crew_id"], camp["ranking_score"])
        for camp in body.get("ranked_camps", [])
    ]


def _run_retry_burst(
    post,
    base_payload: dict,
    expected_rank: list[tuple],
    n_retries: int,
    workers: int,
) -> tuple[list[float], dict[int, int], int]:
    """Run one concurrent retry burst; return latencies, status counts, mismatches."""
    latencies_ms: list[float] = []
    statuses: dict[int, int] = {}
    mismatches = 0
    stats_lock = threading.Lock()

    def one_retry(index: int) -> None:
        nonlocal mismatches
        payload = dict(base_payload)
        if index % 2 == 0:
            # Half the burst carries the original pre-commit version; the
            # other half omits version fields, mirroring the incident.
            payload["expected_epoch"] = 0
            payload["expected_generation"] = 1
        status, body, elapsed_ms = post(payload)
        with stats_lock:
            latencies_ms.append(elapsed_ms)
            statuses[status] = statuses.get(status, 0) + 1
            if status != 200 or _ranking_signature(body) != expected_rank:
                mismatches += 1

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one_retry, range(n_retries)))
    return latencies_ms, statuses, mismatches


def run_retry_bench(
    pipeline: AlpineShearingPipeline,
    items: int = 240,
    retries: int = 96,
    concurrency: int = 32,
) -> dict:
    """Fire a high-load burst of exact timeout retries and measure P95 + memory.

    Latency is measured on an untraced burst so ``tracemalloc`` hooks do not
    inflate the P95; peak traced memory is captured on a second identical
    burst, and peak RSS is reported as a zero-overhead cross-check.
    """
    import resource

    n_items = max(16, int(items))
    n_retries = max(1, int(retries))
    workers = max(1, min(int(concurrency), n_retries))
    verifier = ShearingReplayVerifier()
    records = verifier.synthesize_alpine_records(n_items, cutoff_week=32)
    base_payload = {
        "batch_key": "retry-bench-batch",
        "cutoff_week": 32,
        "micro_batch_size": max(1, n_items // 16),
        "records": [record.to_dict() for record in records],
    }

    server = create_http_server("127.0.0.1", 0, pipeline)
    port = server.server_address[1]
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    def post(payload: dict) -> tuple[int, dict, float]:
        request = Request(
            f"http://127.0.0.1:{port}/api/v1/shearing/commit",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urlopen(request, timeout=30.0) as response:
                status = int(response.status)
                body = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            status = int(exc.code)
            body = json.loads(exc.read().decode("utf-8"))
        return status, body, (time.perf_counter() - started) * 1000.0

    try:
        first_status, first_body, first_ms = post(
            dict(base_payload, expected_epoch=0, expected_generation=1)
        )
        expected_rank = _ranking_signature(first_body)

        # Timed burst without allocation tracing for an honest P95.
        latencies_ms, statuses, mismatches = _run_retry_burst(
            post, base_payload, expected_rank, n_retries, workers
        )
        latencies_ms.sort()
        p95_idx = min(
            len(latencies_ms) - 1,
            max(0, math.ceil(0.95 * len(latencies_ms)) - 1),
        )

        # Memory burst under tracemalloc (latency here is intentionally unused).
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        try:
            _, mem_statuses, mem_mismatches = _run_retry_burst(
                post, base_payload, expected_rank, n_retries, workers
            )
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            if not was_tracing:
                tracemalloc.stop()

        peak_rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        all_ok = (
            mismatches == 0 and mem_mismatches == 0
            and statuses == {200: n_retries} and mem_statuses == {200: n_retries}
        )
        head = pipeline.repo.get_live_head()
        return {
            "items_per_batch": n_items,
            "retries": n_retries,
            "concurrency": workers,
            "first_commit_status": first_status,
            "first_commit_ms": round(first_ms, 3),
            "retry_median_ms": round(statistics.median(latencies_ms), 3),
            "retry_p95_ms": round(latencies_ms[p95_idx], 3),
            "retry_max_ms": round(latencies_ms[-1], 3),
            "peak_traced_memory_kb": round(peak_bytes / 1024.0, 2),
            "peak_rss_kb": peak_rss_kb,
            "statuses": {str(status): count for status, count in sorted(statuses.items())},
            "ranking_mismatches": mismatches + mem_mismatches,
            "all_frozen": bool(all_ok),
            "live_epoch": head.epoch_id,
            "live_fence_generation": head.fence_generation,
        }
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2.0)


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, dict | None]:
    """Execute CLI command and return (exit_code, payload_dict)."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        pipe = AlpineShearingPipeline(db_path=args.db)
        try:
            payload = pipe.run_demo(dataset_path=args.dataset)
        finally:
            pipe.close()
        return 0, payload

    if args.command == "bench":
        pipe = AlpineShearingPipeline(db_path=args.db)
        try:
            payload = pipe.run_bench(items=args.items, batches=args.batches)
        finally:
            pipe.close()
        return 0, payload

    if args.command == "retry-bench":
        pipe = AlpineShearingPipeline(db_path=args.db)
        try:
            payload = run_retry_bench(
                pipe, items=args.items, retries=args.retries, concurrency=args.concurrency
            )
        finally:
            pipe.close()
        return 0 if payload.get("all_frozen") else 1, payload

    if args.command == "fault-replay":
        pipe = AlpineShearingPipeline(db_path=":memory:")
        try:
            payload = pipe.run_fault_replay(dataset_path=args.dataset)
        finally:
            pipe.close()
        exit_code = 0 if payload.get("overall_passed") else 1
        return exit_code, payload

    if args.command == "serve":
        pipe = AlpineShearingPipeline(db_path=args.db)
        server = create_http_server(args.host, args.port, pipe)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipe.close()
        return 0, None

    return 2, {"error": f"Unknown command: {args.command}"}


def main(argv: Sequence[str] | None = None) -> int:
    code, payload = run_cli(argv)
    if payload is not None:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
