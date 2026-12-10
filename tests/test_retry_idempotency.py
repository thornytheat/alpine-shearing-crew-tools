"""Regression tests for timeout-retransmission semantics.

Covers the alpine-pasture retry incident described in the task brief:

* a legitimate retry carrying the *original* pre-commit version must be served
  as an idempotent replay instead of a stale ``409``;
* a retry with the version omitted must return the frozen original receipt and
  the same-version assignment ranking (never a ranking recomputed under the
  current live weights);
* same ``batch_key`` with different content, and new keys carrying stale
  versions, must still be rejected with ``409``;
* micro-batch recomputation matches whole-batch and post-rollback rankings;
* high-load retry latency and memory stay inside generous resource bounds.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import tracemalloc
import unittest
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

from alpine_shearing_crew.flock_pasture_in.contracts import PastureCrewPair
from alpine_shearing_crew.cli import run_cli
from alpine_shearing_crew.http_api import ShearingHTTPRouter, create_http_server
from alpine_shearing_crew.pipeline import AlpineShearingPipeline
from alpine_shearing_crew.pasture_ckpt_repo.contracts import IdempotencyConflictError
from alpine_shearing_crew.shearing_replay.service import ShearingReplayVerifier

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"
ALTai_PATH = SAMPLE_DIR / "altai_ridge_camps.json"


def _sample_payload(batch_key: str = "retry-batch-001") -> dict:
    data = json.loads(ALTai_PATH.read_text(encoding="utf-8"))
    return {
        "batch_key": batch_key,
        "cutoff_week": data["cutoff_week"],
        "micro_batch_size": 2,
        "records": data["records"],
    }


def _ranking_signature(response: dict) -> list[tuple]:
    return [
        (
            camp["rank"], camp["camp_id"], camp["valley_id"], camp["crew_id"],
            camp["migration_week"], camp["ranking_score"], camp["effective_weight"],
        )
        for camp in response["ranked_camps"]
    ]


class TestTimeoutRetryFrozenArtifact(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = AlpineShearingPipeline(db_path=":memory:")
        self.router = ShearingHTTPRouter(self.pipeline)
        self.payload = _sample_payload()
        self.body = json.dumps(self.payload).encode("utf-8")

    def tearDown(self) -> None:
        self.pipeline.close()

    def _commit_raw(self, payload: dict | None = None) -> tuple[int, dict]:
        raw = json.dumps(self.payload if payload is None else payload).encode("utf-8")
        return self.router.dispatch("POST", "/api/v1/shearing/commit", raw)

    def test_version_carrying_retry_returns_original_receipt_and_ranking(self) -> None:
        original_request = dict(self.payload, expected_epoch=0, expected_generation=1)
        status, first = self._commit_raw(original_request)
        self.assertEqual(status, 200, first)
        self.assertFalse(first["receipt"]["idempotent_replay"])
        self.assertEqual(first["receipt"]["committed_epoch"], 1)
        original_rank = _ranking_signature(first)
        original_step = first["step"]
        original_receipt = first["receipt"]

        # The exact timeout retransmission, still carrying the original
        # pre-commit version (0, generation 1), must not be a stale conflict.
        status, retry_versioned = self._commit_raw(original_request)
        self.assertEqual(status, 200, retry_versioned)
        self.assertTrue(retry_versioned["receipt"]["idempotent_replay"])
        self.assertEqual(
            (
                retry_versioned["receipt"]["batch_key"],
                retry_versioned["receipt"]["committed_epoch"],
                retry_versioned["receipt"]["fence_generation"],
                retry_versioned["receipt"]["weights"],
                retry_versioned["receipt"]["storm_holds_recorded"],
            ),
            (
                original_receipt["batch_key"],
                original_receipt["committed_epoch"],
                original_receipt["fence_generation"],
                original_receipt["weights"],
                original_receipt["storm_holds_recorded"],
            ),
        )
        self.assertEqual(_ranking_signature(retry_versioned), original_rank)
        self.assertEqual(retry_versioned["step"], original_step)
        self.assertEqual(
            retry_versioned["exclusion_stats"], first["exclusion_stats"]
        )
        self.assertEqual(retry_versioned["quarantined_camps"], first["quarantined_camps"])
        self.assertEqual(retry_versioned["attenuated_camps"], first["attenuated_camps"])

        # Retrying with the version fields omitted must serve the SAME frozen
        # ranking rather than recomputing under the live (new) weights.
        no_version = {k: v for k, v in original_request.items()
                      if k not in ("expected_epoch", "expected_generation")}
        status, retry_plain = self._commit_raw(no_version)
        self.assertEqual(status, 200, retry_plain)
        self.assertTrue(retry_plain["receipt"]["idempotent_replay"])
        self.assertEqual(_ranking_signature(retry_plain), original_rank)
        self.assertEqual(retry_plain["step"], original_step)
        self.assertEqual(retry_plain["receipt"]["weights"], original_receipt["weights"])

        # A retry with a different micro-batch slicing is the same payload and
        # must still return the topology-stable frozen artifact.
        resliced = dict(no_version, micro_batch_size=7)
        status, retry_resliced = self._commit_raw(resliced)
        self.assertEqual(status, 200, retry_resliced)
        self.assertEqual(_ranking_signature(retry_resliced), original_rank)

        head = self.pipeline.repo.get_live_head()
        self.assertEqual((head.epoch_id, head.fence_generation), (1, 1))
        self.assertEqual([round(w, 10) for w in head.weights], original_receipt["weights"])
        self.assertEqual(len(self.pipeline.repo.list_epochs()), 2)
        self.assertEqual(
            self.pipeline.accumulator.state.epoch_id, head.epoch_id
        )
        self.assertEqual(self.pipeline.accumulator.pending_batch_count, 0)

    def test_retry_after_newer_batch_still_returns_original_version_ranking(self) -> None:
        status, first = self._commit_raw(dict(self.payload, expected_epoch=0, expected_generation=1))
        self.assertEqual(status, 200, first)
        original_rank = _ranking_signature(first)
        original_weights = first["receipt"]["weights"]

        verifier = ShearingReplayVerifier()
        newer_records = verifier.synthesize_alpine_records(40, cutoff_week=self.payload["cutoff_week"])
        newer_payload = {
            "batch_key": "retry-batch-002-new",
            "cutoff_week": self.payload["cutoff_week"],
            "micro_batch_size": 4,
            "records": [r.to_dict() for r in newer_records],
        }
        status, second = self._commit_raw(newer_payload)
        self.assertEqual(status, 200, second)
        self.assertEqual(second["receipt"]["committed_epoch"], 2)
        self.assertEqual(self.pipeline.repo.get_live_head().epoch_id, 2)

        # The original batch is retried long after the ledger advanced; its
        # frozen receipt/ranking must not mix in the current W2 weights.
        status, old_retry = self._commit_raw(
            dict(self.payload, expected_epoch=0, expected_generation=1)
        )
        self.assertEqual(status, 200, old_retry)
        self.assertTrue(old_retry["receipt"]["idempotent_replay"])
        self.assertEqual(old_retry["receipt"]["committed_epoch"], 1)
        self.assertEqual(old_retry["receipt"]["weights"], original_weights)
        self.assertEqual(_ranking_signature(old_retry), original_rank)
        self.assertEqual(self.pipeline.repo.get_live_head().epoch_id, 2)
        self.assertEqual(len(self.pipeline.repo.list_epochs()), 3)

    def test_same_key_different_content_still_returns_409(self) -> None:
        status, first = self._commit_raw(dict(self.payload, expected_epoch=0, expected_generation=1))
        self.assertEqual(status, 200, first)

        mutated = json.loads(json.dumps(self.payload))
        mutated["records"] = [dict(row) for row in self.payload["records"]]
        mutated["records"][0]["priority_label"] = min(
            1.0, float(mutated["records"][0]["priority_label"]) + 0.25
        )
        mutated["expected_epoch"] = 0
        mutated["expected_generation"] = 1
        status, conflict = self._commit_raw(mutated)
        self.assertEqual(status, 409)
        self.assertIn("different payload digest", conflict["error"])

        # Direct pipeline call raises the typed idempotency conflict as well.
        records = tuple(PastureCrewPair.from_dict(row) for row in mutated["records"])
        with self.assertRaises(IdempotencyConflictError):
            self.pipeline.commit_dispatch_batch(
                self.payload["batch_key"], records, self.payload["cutoff_week"],
                micro_batch_size=2, expected_epoch=0, expected_generation=1,
            )

        # The original content still replays cleanly after the rejected attempt.
        status, replay = self._commit_raw(self.payload)
        self.assertEqual(status, 200, replay)
        self.assertTrue(replay["receipt"]["idempotent_replay"])

    def test_new_batch_with_stale_original_version_still_returns_409(self) -> None:
        status, first = self._commit_raw(dict(self.payload, expected_epoch=0, expected_generation=1))
        self.assertEqual(status, 200, first)

        stale_new = {
            "batch_key": "brand-new-stale-key",
            "cutoff_week": self.payload["cutoff_week"],
            "micro_batch_size": 2,
            "records": self.payload["records"],
            "expected_epoch": 0,
            "expected_generation": 1,
        }
        status, conflict = self._commit_raw(stale_new)
        self.assertEqual(status, 409)
        self.assertIn("stale", conflict["error"].lower())
        self.assertIsNone(self.pipeline.repo.get_commit_replay("brand-new-stale-key"))

    def test_retry_after_rollback_still_serves_frozen_original_artifact(self) -> None:
        status, first = self._commit_raw(dict(self.payload, expected_epoch=0, expected_generation=1))
        self.assertEqual(status, 200, first)
        original_rank = _ranking_signature(first)

        rollback = self.pipeline.rollback_epoch(0, reason="test_retry_after_rollback")
        self.assertEqual(rollback["new_fence_generation"], 2)
        self.assertEqual(self.pipeline.repo.get_live_head().fence_generation, 2)

        # The retry carries the batch's original generation (1), which is now
        # stale relative to the rolled-back head (generation 2); exact content
        # replay must still return the immutable original artifact.
        status, retry = self._commit_raw(
            dict(self.payload, expected_epoch=0, expected_generation=1)
        )
        self.assertEqual(status, 200, retry)
        self.assertTrue(retry["receipt"]["idempotent_replay"])
        self.assertEqual(retry["receipt"]["fence_generation"], 1)
        self.assertEqual(_ranking_signature(retry), original_rank)
        # Rolled-back live head is untouched by the retry.
        self.assertEqual(self.pipeline.repo.get_live_head().epoch_id, 0)
        self.assertEqual(self.pipeline.repo.get_live_head().fence_generation, 2)


class TestFileBackedReplayAndSchemaMigration(unittest.TestCase):
    def test_frozen_artifact_survives_pipeline_restart(self) -> None:
        data = json.loads(ALTai_PATH.read_text(encoding="utf-8"))
        records = tuple(PastureCrewPair.from_dict(row) for row in data["records"])
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "pasture.sqlite"
            first_pipe = AlpineShearingPipeline(db_path=str(db_path))
            try:
                first = first_pipe.commit_dispatch_batch(
                    "persisted-retry-key", records, data["cutoff_week"],
                    micro_batch_size=2, expected_epoch=0, expected_generation=1,
                )
                self.assertEqual(first_pipe.repo.journal_mode, "wal")
                original_rank = _ranking_signature(first)
                original_receipt = first["receipt"]
            finally:
                first_pipe.close()

            restarted = AlpineShearingPipeline(db_path=str(db_path))
            try:
                replay = restarted.commit_dispatch_batch(
                    "persisted-retry-key", records, data["cutoff_week"],
                    micro_batch_size=2, expected_epoch=0, expected_generation=1,
                )
                self.assertTrue(replay["receipt"]["idempotent_replay"])
                self.assertEqual(replay["receipt"]["committed_epoch"],
                                 original_receipt["committed_epoch"])
                self.assertEqual(replay["receipt"]["weights"], original_receipt["weights"])
                self.assertEqual(_ranking_signature(replay), original_rank)
            finally:
                restarted.close()

    def test_legacy_commit_schema_is_additively_migrated(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            legacy_db = Path(tmpdir) / "legacy.sqlite"
            conn = sqlite3.connect(str(legacy_db))
            conn.executescript(
                """
                CREATE TABLE ledger_head (id INTEGER PRIMARY KEY CHECK (id = 1),
                    current_epoch INTEGER NOT NULL, fence_generation INTEGER NOT NULL,
                    current_weights_json TEXT NOT NULL, updated_at REAL NOT NULL);
                CREATE TABLE pasture_epochs (epoch_id INTEGER PRIMARY KEY,
                    fence_generation INTEGER NOT NULL, weights_json TEXT NOT NULL,
                    mean_score REAL NOT NULL, total_active INTEGER NOT NULL,
                    reduction_digest TEXT NOT NULL, status TEXT NOT NULL, created_at REAL NOT NULL);
                CREATE TABLE crew_commits (batch_key TEXT PRIMARY KEY, epoch_id INTEGER NOT NULL,
                    fence_generation INTEGER NOT NULL, payload_digest TEXT NOT NULL,
                    weights_json TEXT NOT NULL, gradients_json TEXT NOT NULL,
                    camp_keys_json TEXT NOT NULL, retracted INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL);
                CREATE TABLE storm_holds (hold_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_key TEXT NOT NULL, epoch_id INTEGER NOT NULL, camp_id TEXT NOT NULL,
                    valley_id TEXT NOT NULL, status TEXT NOT NULL,
                    attenuation_weight REAL NOT NULL, reason TEXT NOT NULL, created_at REAL NOT NULL);
                INSERT INTO ledger_head VALUES (1, 1, 1, '[0.45,-0.35,-0.25,-0.3]', 0);
                INSERT INTO pasture_epochs VALUES (0, 1, '[0.45,-0.35,-0.25,-0.3]',
                    0.0, 0, 'genesis', 'active', 0);
                INSERT INTO pasture_epochs VALUES (1, 1, '[0.46,-0.34,-0.24,-0.29]',
                    0.7, 4, 'd1', 'active', 0);
                INSERT INTO crew_commits VALUES ('legacy-key', 1, 1, 'legacy-digest',
                    '[0.46,-0.34,-0.24,-0.29]', '[0.01,-0.01,0.005,-0.005]', '[]', 0, 0);
                """
            )
            conn.commit()
            conn.close()

            pipeline = AlpineShearingPipeline(db_path=str(legacy_db))
            try:
                columns = {
                    row[1]
                    for row in pipeline.repo._conn.execute(
                        "PRAGMA table_info(crew_commits);"
                    ).fetchall()
                }
                self.assertTrue(
                    {"ranked_camps_json", "step_json", "artifacts_json", "holds_recorded"}
                    <= columns
                )
                record = pipeline.repo.get_commit_replay("legacy-key")
                self.assertIsNotNone(record)
                self.assertEqual(record.payload_digest, "legacy-digest")
                self.assertAlmostEqual(record.weights[0], 0.46)
                self.assertEqual(record.ranked_camps, ())
            finally:
                pipeline.close()


class TestBatchWholeAndRollbackRankingConsistency(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = AlpineShearingPipeline(db_path=":memory:")
        data = json.loads(ALTai_PATH.read_text(encoding="utf-8"))
        self.cutoff = data["cutoff_week"]
        self.records = tuple(PastureCrewPair.from_dict(row) for row in data["records"])

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_microbatch_matches_whole_batch_and_post_rollback_recompute(self) -> None:
        split = self.pipeline.commit_dispatch_batch(
            "consistency-split", self.records, self.cutoff, micro_batch_size=2,
            expected_epoch=0, expected_generation=1,
        )
        split_rank = _ranking_signature(split)
        split_weights = split["receipt"]["weights"]

        # Roll the batch effect back to the genesis checkpoint and recompute the
        # same content in micro-batches under the advanced fence generation.
        self.pipeline.rollback_epoch(0, reason="consistency_rollback")
        rebatch = self.pipeline.commit_dispatch_batch(
            "consistency-rebatch", self.records, self.cutoff, micro_batch_size=2
        )
        self.assertEqual(_ranking_signature(rebatch), split_rank)
        self.assertEqual(rebatch["receipt"]["weights"], split_weights)

        # Roll back again to W0 and compute the window as a single whole batch.
        self.pipeline.rollback_epoch(0, reason="consistency_whole")
        whole = self.pipeline.commit_dispatch_batch(
            "consistency-whole", self.records, self.cutoff, micro_batch_size=10_000
        )
        whole_rank = _ranking_signature(whole)
        split_order = [item[1] + ":" + item[3] for item in split_rank]
        whole_order = [item[1] + ":" + item[3] for item in whole_rank]
        self.assertEqual(split_order, whole_order)
        max_score_diff = max(abs(a[5] - b[5]) for a, b in zip(split_rank, whole_rank))
        self.assertLessEqual(max_score_diff, 1e-12)
        # Per-camp scores are computed from the same anchored vectors and W0,
        # so the frozen micro-batch ranking and the whole-batch ranking agree
        # exactly when the scoring version is held fixed.
        self.assertEqual(whole_rank, split_rank)


class TestHighLoadRetryResourceRedlines(unittest.TestCase):
    def test_concurrent_router_retries_all_frozen_with_bounded_p95(self) -> None:
        verifier = ShearingReplayVerifier()
        records = verifier.synthesize_alpine_records(160, cutoff_week=32)
        pipeline = AlpineShearingPipeline(db_path=":memory:")
        router = ShearingHTTPRouter(pipeline)
        try:
            first = pipeline.commit_dispatch_batch(
                "load-key", records, 32, micro_batch_size=16,
                expected_epoch=0, expected_generation=1,
            )
            expected_rank = _ranking_signature(first)
            body = json.dumps({
                "batch_key": "load-key", "cutoff_week": 32, "micro_batch_size": 16,
                "records": [r.to_dict() for r in records],
                "expected_epoch": 0, "expected_generation": 1,
            }).encode("utf-8")

            latencies: list[float] = []
            statuses: dict[int, int] = {}
            mismatches = 0
            lock = threading.Lock()

            def one(_idx: int) -> None:
                nonlocal mismatches
                started = time.perf_counter()
                status, response = router.dispatch(
                    "POST", "/api/v1/shearing/commit", body
                )
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                with lock:
                    latencies.append(elapsed_ms)
                    statuses[status] = statuses.get(status, 0) + 1
                    if status != 200 or _ranking_signature(response) != expected_rank:
                        mismatches += 1

            with ThreadPoolExecutor(max_workers=32) as pool:
                list(pool.map(one, range(128)))

            self.assertEqual(statuses, {200: 128})
            self.assertEqual(mismatches, 0)
            latencies.sort()
            p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]
            # The replay critical path is a digest check plus one indexed read
            # and frozen JSON assembly; a generous ceiling guards regressions.
            self.assertLess(p95, 500.0, f"router retry p95={p95:.2f}ms")
            self.assertEqual(pipeline.repo.get_live_head().epoch_id, 1)
        finally:
            pipeline.close()

    def test_repeated_replays_keep_peak_memory_bounded(self) -> None:
        verifier = ShearingReplayVerifier()
        records = verifier.synthesize_alpine_records(240, cutoff_week=32)
        pipeline = AlpineShearingPipeline(db_path=":memory:")
        try:
            pipeline.commit_dispatch_batch(
                "mem-key", records, 32, micro_batch_size=16,
                expected_epoch=0, expected_generation=1,
            )
            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            tracemalloc.reset_peak()
            try:
                for _ in range(60):
                    replay = pipeline.commit_dispatch_batch("mem-key", records, 32, 16)
                    self.assertTrue(replay["receipt"]["idempotent_replay"])
                    del replay
                _, peak_bytes = tracemalloc.get_traced_memory()
            finally:
                if not was_tracing:
                    tracemalloc.stop()
            self.assertLess(peak_bytes, 128 * 1024 * 1024,
                            f"retry peak memory {peak_bytes / 1024 / 1024:.1f} MiB")
            self.assertEqual(pipeline.accumulator.pending_batch_count, 0)
        finally:
            pipeline.close()

    def test_real_http_burst_retries_return_frozen_rankings(self) -> None:
        verifier = ShearingReplayVerifier()
        records = verifier.synthesize_alpine_records(120, cutoff_week=32)
        payload = {
            "batch_key": "http-load-key", "cutoff_week": 32, "micro_batch_size": 16,
            "records": [r.to_dict() for r in records],
        }
        pipeline = AlpineShearingPipeline(db_path=":memory:")
        server = create_http_server("127.0.0.1", 0, pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            first_body = json.dumps(dict(payload, expected_epoch=0, expected_generation=1)).encode()
            first_request = Request(
                f"http://127.0.0.1:{port}/api/v1/shearing/commit",
                data=first_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(first_request, timeout=10.0) as resp:
                first_status = resp.status
                first = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(first_status, 200)
            expected_rank = _ranking_signature(first)

            latencies: list[float] = []
            failures: list[str] = []
            lock = threading.Lock()

            def http_retry(idx: int) -> None:
                body = json.dumps(
                    dict(payload, **({"expected_epoch": 0, "expected_generation": 1}
                                      if idx % 2 == 0 else {}))
                ).encode("utf-8")
                request = Request(
                    f"http://127.0.0.1:{port}/api/v1/shearing/commit",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                started = time.perf_counter()
                try:
                    with urlopen(request, timeout=15.0) as response:
                        status = response.status
                        body_json = json.loads(response.read().decode("utf-8"))
                    elapsed = (time.perf_counter() - started) * 1000.0
                    with lock:
                        latencies.append(elapsed)
                        if status != 200 or _ranking_signature(body_json) != expected_rank:
                            failures.append(f"idx={idx} status={status}")
                except Exception as exc:  # pragma: no cover - failure diagnostic
                    with lock:
                        failures.append(f"idx={idx} {type(exc).__name__}: {exc}")

            with ThreadPoolExecutor(max_workers=24) as pool:
                list(pool.map(http_retry, range(48)))

            self.assertEqual(failures, [])
            self.assertEqual(len(latencies), 48)
            latencies.sort()
            p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]
            self.assertLess(p95, 2000.0, f"HTTP retry p95={p95:.2f}ms")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            pipeline.close()


class TestRetryBenchCli(unittest.TestCase):
    def test_retry_bench_cli_reports_all_frozen(self) -> None:
        code, payload = run_cli(
            ["retry-bench", "--items", "48", "--retries", "16", "--concurrency", "8"]
        )
        self.assertEqual(code, 0, payload)
        self.assertIsNotNone(payload)
        self.assertTrue(payload["all_frozen"], payload)
        self.assertEqual(payload["ranking_mismatches"], 0)
        self.assertEqual(payload["statuses"], {"200": 16})
        self.assertGreater(payload["retry_p95_ms"], 0.0)
        self.assertGreater(payload["peak_traced_memory_kb"], 0.0)
        self.assertEqual(payload["live_epoch"], 1)


if __name__ == "__main__":
    unittest.main()
