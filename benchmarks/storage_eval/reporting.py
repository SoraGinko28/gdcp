"""Result reports shared by the local suite and the stdlib SharedFS controller."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _flatten_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for rec in results:
        if not rec["steps"]:
            rows.append(
                {
                    "case_id": rec["case_id"],
                    "category": rec["category"],
                    "model": rec["model"],
                    "step": "none",
                    "ranks": rec["ranks"],
                    "layout": rec["layout"],
                    "format": rec["checkpoint_format"],
                    "state": rec["state"],
                    "phase": "none",
                    "framework": rec.get("framework", "fsdp2"),
                    "stage_buckets": None,
                    "storage_payload_gib_s": None,
                    "moved_bytes": 0,
                    "delete_seconds": rec.get("delete_seconds"),
                    "status": rec["status"],
                    "bytes": 0,
                    "file_count": 0,
                    "seconds": 0.0,
                    "throughput_gib_s": 0.0,
                    "max_peak_rss_mib": 0.0,
                    "storage_metrics_status": rec.get("storage_metrics", {}).get(
                        "status", "todo"
                    ),
                }
            )
            continue
        for step in rec["steps"]:
            for phase_name, pdata in step.get("phases", {}).items():
                rss_list = pdata.get("peak_rss_bytes") or [0]
                rows.append(
                    {
                        "case_id": rec["case_id"],
                        "category": rec["category"],
                        "model": rec["model"],
                        "step": step["name"],
                        "ranks": step["ranks"],
                        "layout": step["layout"],
                        "format": rec["checkpoint_format"],
                        "state": rec["state"],
                        "phase": phase_name,
                        "framework": rec.get("framework", "fsdp2"),
                        "stage_buckets": (
                            json.dumps(pdata["stage_buckets"], sort_keys=True)
                            if "stage_buckets" in pdata
                            else None
                        ),
                        "storage_payload_gib_s": pdata.get("storage_payload_gib_s"),
                        "moved_bytes": pdata.get("moved_bytes", 0),
                        "delete_seconds": step.get("delete_seconds"),
                        "status": rec["status"],
                        "bytes": step.get("bytes", 0),
                        "file_count": step.get("file_count", 0),
                        "seconds": round(float(pdata.get("seconds", 0.0)), 4),
                        "throughput_gib_s": round(
                            float(pdata.get("throughput_gib_s", 0.0)), 4
                        ),
                        "max_peak_rss_mib": round(max(rss_list) / (1 << 20), 2),
                        "storage_metrics_status": rec.get("storage_metrics", {}).get(
                            "status", "todo"
                        ),
                    }
                )
    return rows


def write_outputs(
    output_dir: Path,
    plan: dict[str, Any],
    results: list[dict[str, Any]],
    total_seconds: float,
) -> dict[str, Any]:
    passed = sum(1 for r in results if r["status"] == "pass")
    failed = sum(1 for r in results if r["status"] == "fail")
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "total_seconds": round(total_seconds, 3),
        "total_cases": len(results),
        "passed": passed,
        "failed": failed,
        "storage_metrics": {
            "status": "todo",
            "note": "Storage-side observation metrics are marked TODO; see benchmarks/storage_eval/storage_hooks.py",
        },
        "preflight": plan.get("preflight"),
        "results": results,
    }
    (output_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n")

    rows = _flatten_rows(results)
    csv_path = output_dir / "results.csv"
    fieldnames = [
        "case_id",
        "category",
        "model",
        "step",
        "ranks",
        "layout",
        "format",
        "state",
        "phase",
        "framework",
        "stage_buckets",
        "storage_payload_gib_s",
        "moved_bytes",
        "delete_seconds",
        "status",
        "bytes",
        "file_count",
        "seconds",
        "throughput_gib_s",
        "max_peak_rss_mib",
        "storage_metrics_status",
    ]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# GDCP Meta-Device Storage Evaluation Report",
        "",
        f"- Generated: `{summary['generated_at']}`",
        f"- Cases: **{passed} passed / {failed} failed** "
        f"(total {len(results)}) in **{total_seconds:.2f}s**",
        "- Storage-side observation metrics: **TODO** (hook in `benchmarks/storage_eval/storage_hooks.py`)",
        "",
        "## Phase Summary",
        "",
        (
            "| Case | Step | Model | Ranks | Layout | Format | State | Phase | "
            "Bytes | Files | Time (s) | GiB/s | Peak RSS (MiB) | Status | Framework | "
            "Moved bytes | Storage GiB/s | Delete (s) | Stage buckets (s) |"
        ),
        "|---|---|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        storage_rate = row["storage_payload_gib_s"]
        delete = row["delete_seconds"]
        storage_cell = f"{storage_rate:.3f}" if storage_rate is not None else "—"
        delete_cell = f"{delete:.3f}" if delete is not None else "—"
        lines.append(
            f"| `{row['case_id']}` | `{row['step']}` | {row['model']} | {row['ranks']} | "
            f"{row['layout']} | {row['format']} | {row['state']} | {row['phase']} | "
            f"{row['bytes']:,} | {row['file_count']} | {row['seconds']:.3f} | "
            f"{row['throughput_gib_s']:.3f} | {row['max_peak_rss_mib']:.1f} | {row['status']} | "
            f"{row['framework']} | {row['moved_bytes']:,} | {storage_cell} | {delete_cell} | "
            f"{row['stage_buckets'] or '—'} |"
        )
    lines.extend(
        [
            "",
            "## Storage-Side Observation Metrics (TODO)",
            "",
            "> TODO: Dedicated storage telemetry colleague to plug in a `StorageMetricsHook` "
            "(`--storage-hook module:Class`) to populate filesystem-specific IOPS, RPC latency, "
            "mountstats/Lustre/GPFS counters, and server-side bandwidth here.",
            "",
        ]
    )
    (output_dir / "report.md").write_text("\n".join(lines))
    return summary
