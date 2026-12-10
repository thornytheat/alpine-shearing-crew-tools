# Specification & Data Contracts

## 1. Core Input Record (`PastureCrewPair`)

| Field | Type | Constraints | Description |
| --- | --- | --- | --- |
| `camp_id` | `str` | non-empty | Alpine pasture camp identifier |
| `valley_id` | `str` | non-empty | Transhumance valley shard identifier |
| `crew_id` | `str` | non-empty | Mobile shearing crew identifier |
| `migration_week` | `int` | `<= cutoff_week` | ISO migration week of camp telemetry |
| `flock_headcount` | `int` | `>= 1` | Active sheep headcount |
| `fleece_moisture_pct` | `float` | `[0.0, 100.0]` | Measured fleece surface moisture |
| `pass_elevation_m` | `float` | `>= 0.0` | Mountain pass elevation in meters |
| `transit_hours` | `float` | `>= 0.0` | Estimated crew transit duration |
| `squall_risk_raw` | `float` | finite real | Raw alpine squall severity index |
| `priority_label` | `float` | `[0.0, 1.0]` | Target dispatch priority ground truth |
| `active_mask` | `bool` | default `true` | `false` marks snowbound or closed camp |
| `is_padding` | `bool` | default `false` | `true` marks zero-contribution padding row |
| `retract_flag` | `bool` | default `false` | `true` marks pre-excluded retracted record |

## 2. Numerical & Transactional Invariants

1. **Causal Cutoff**: Records with `migration_week > cutoff_week` never enter normalization, storm baselines, or gradient reduction.
2. **Mask Isolation**: Padding, disabled-mask, retracted, and sentinel rows contribute exact zero (`0.0`) to moments, scores, gradients, and rankings.
3. **Topology Equivalence**: Across `full_batch`, `single_item`, `micro_batch_2`, `shuffled_order`, `multi_valley_sharded`, and `padded_with_future`, mean score, mean gradients, and updated weights match within `1e-12` and rank ordering is identical.
4. **Exact Retraction Cancellation**: Removing a retracted camp from a compensated `(hi, lo)` shard partial matches computing the shard without that camp within `1e-12`, even under high dynamic range.
5. **Transactional Fencing & Frozen Retry Replay**: Commits with stale `expected_epoch` or `expected_generation` fail with `409 Conflict`. Replaying an existing `batch_key` with the same payload digest returns the original receipt (`idempotent_replay=true`) **and the exact frozen ranking/step artifact from the first commit**, even when the retry carries the original pre-commit version after the ledger has advanced (or after rollback); the replay performs no recomputation, creates no epoch, and leaves ledger weights unchanged. Replaying with a different digest fails with `409 Conflict`; a new `batch_key` carrying a stale version is still rejected by the fence. Retry P95 latency and traced peak memory under concurrent retry bursts must remain within the deployment resource red lines (the `cli retry-bench` probe reports them).
6. **Linear Memory Bound**: Peak traced heap growth across increasing camp counts stays proportional to `O(N)`.

## 3. SQLite Schema (`PastureCheckpointRepo`)

- `ledger_head(id, current_epoch, fence_generation, current_weights_json, updated_at)`
- `pasture_epochs(epoch_id, fence_generation, weights_json, mean_score, total_active, reduction_digest, status, created_at)`
- `crew_commits(batch_key, epoch_id, fence_generation, payload_digest, weights_json, gradients_json, camp_keys_json, retracted, created_at, ranked_camps_json, step_json, artifacts_json, holds_recorded)` — the `ranked_camps_json`/`step_json`/`artifacts_json` columns store the frozen original response artifact used by exact timeout-retry replays; legacy databases are upgraded additively with `ALTER TABLE`.
- `storm_holds(hold_id, batch_key, epoch_id, camp_id, valley_id, status, attenuation_weight, reason, created_at)`

## 4. HTTP Endpoints

| Method | Path | Request / Response Contract |
| --- | --- | --- |
| `GET` | `/healthz` | Returns `{"status": "ok", "service": "alpine_shearing_crew", "epoch_id": int, "fence_generation": int}` |
| `GET` | `/routes` | Returns registered route metadata array |
| `GET` | `/api/v1/shearing/epochs` | Returns `live_head`, `journal_mode`, `epochs`, and `storm_holds` |
| `POST` | `/api/v1/shearing/commit` | Body: `{batch_key, cutoff_week, micro_batch_size, expected_epoch?, expected_generation?, records[]}`. Returns `200` with receipt, step, exclusion stats, storm holds, and ranked camps, or `409` on fence/idempotency conflict. An exact retry (same `batch_key` + canonical payload digest) returns the frozen original payload with `receipt.idempotent_replay=true` regardless of the version fields supplied |
| `POST` | `/api/v1/shearing/rollback` | Body: `{target_epoch, reason?}`. Restores checkpoint weights and increments `fence_generation` |
| `POST` | `/api/v1/shearing/retract` | Body: `{batch_key, camp_id, valley_id?, reason?}`. Retracts batch, restores pre-batch epoch, and increments `fence_generation` |

## 5. CLI Interface

- `python3 -m alpine_shearing_crew.cli demo [--dataset PATH] [--db PATH]`
- `python3 -m alpine_shearing_crew.cli bench [--items N] [--batches M] [--db PATH]`
- `python3 -m alpine_shearing_crew.cli retry-bench [--items N] [--retries M] [--concurrency C] [--db PATH]`
- `python3 -m alpine_shearing_crew.cli fault-replay [--dataset PATH]`
- `python3 -m alpine_shearing_crew.cli serve [--host HOST] [--port PORT] [--db PATH]`

## 6. Phase-2 Extension Contracts

- Optional `crew_capacity` map on `POST /api/v1/shearing/commit` for multi-camp crew assignment limits.
- Optional `valley_watermark` field on `PastureWindowSlice` for streaming multi-valley ingest checkpoints.
