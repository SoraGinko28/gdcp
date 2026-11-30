#!/usr/bin/env python3
"""CLI entry point for the GDCP meta-device storage evaluation suite.

Examples:
    # 1. Dry-run plan + disk/memory preflight across all model tiers
    python -m benchmarks.storage_eval.run_eval --suite model-scale --ranks 64 \\
        --checkpoint-root /mnt/shared-fs/gdcp-eval --output runs/plan --plan-only

    # 2. Fast local smoke test (all 3 formats + dense/MoE + reshard + byte check)
    python -m benchmarks.storage_eval.run_eval --suite smoke --verify \\
        --checkpoint-root /tmp/gdcp-smoke-ckpt --output runs/smoke

    # 3. Compile the SharedFS reshard suite for the entry-host controller
    python -m benchmarks.storage_eval.run_eval --suite-file benchmarks/storage_eval/configs/suites/05_reshard.json \\
        --run-id reshard --emit-steps runs/reshard/steps.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

SCRIPT_DIR = str(Path(__file__).resolve().parent)
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(SCRIPT_DIR)]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.storage_eval.cluster.transport import load_inventory  # noqa: E402
from benchmarks.storage_eval.suite import (  # noqa: E402
    BUILT_IN_SUITES,
    GIB,
    build_plan,
    build_suite,
    emit_steps,
    filter_cases,
    load_suite_file,
    print_commands,
    run_suite,
)
from benchmarks.storage_eval.backend import FORMATS, LAYOUTS, STATES  # noqa: E402
from benchmarks.storage_eval.models import MODEL_PRESETS  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--suite",
        choices=BUILT_IN_SUITES,
        default="smoke",
        help="Built-in evaluation suite preset",
    )
    parser.add_argument(
        "--suite-file",
        type=Path,
        default=None,
        help="Optional custom JSON suite file (overrides --suite)",
    )
    parser.add_argument(
        "--list-models", action="store_true", help="List built-in offline models"
    )
    parser.add_argument(
        "--list-suites", action="store_true", help="List built-in suite names"
    )
    parser.add_argument(
        "--output", type=Path, help="Directory for plan/results/reports (local disk)"
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        help="Target filesystem directory under test where checkpoints are written",
    )
    # Matrix customization & filtering
    parser.add_argument(
        "--models", nargs="+", default=None, help="Override/filter model presets"
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=FORMATS,
        default=None,
        help="Checkpoint formats to run",
    )
    parser.add_argument(
        "--layouts", nargs="+", choices=LAYOUTS, default=None, help="Filter layouts"
    )
    parser.add_argument(
        "--states", nargs="+", choices=STATES, default=None, help="Filter states"
    )
    parser.add_argument("--default-state", choices=STATES, default="adamw-master")
    parser.add_argument(
        "--ranks", type=int, default=8, help="Default world size for suite matrix"
    )
    parser.add_argument(
        "--rank-ladder",
        type=str,
        default="1,2,4,8,16,32,64",
        help="Comma-separated world sizes for cluster-scale suite",
    )
    parser.add_argument(
        "--max-ranks",
        type=int,
        default=None,
        help="Drop cases exceeding this rank count",
    )
    parser.add_argument(
        "--case-filter", type=str, default=None, help="Substring filter on case_id"
    )
    # Execution controls
    parser.add_argument(
        "--plan-only",
        "--dry-run",
        dest="plan_only",
        action="store_true",
        help="Estimate sizes, run preflight checks, and print matrix without running I/O",
    )
    parser.add_argument(
        "--cluster-mode", choices=("local", "torchrun", "ssh"), default="local"
    )
    parser.add_argument("--stage-profile", action="store_true")
    parser.add_argument("--pattern", choices=("position", "prng"))
    parser.add_argument("--efs-budget-gib", type=float)
    parser.add_argument("--run-id")
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--emit-steps", type=Path, metavar="PATH.jsonl")
    parser.add_argument("--print-commands", action="store_true")
    parser.add_argument("--keep-checkpoints", action="store_true")
    parser.add_argument(
        "--verify", action="store_true", help="Enable byte-level check sink"
    )
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument(
        "--resume", action="store_true", help="Skip already-passed cases in --output"
    )
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--ring-bytes", type=int, default=None)
    parser.add_argument("--block-bytes", type=int, default=None)
    parser.add_argument("--cache-drop-cmd", type=str, default=None)
    # SSH cluster options (SharedFS VM cluster)
    parser.add_argument(
        "--ssh-hosts", type=str, default=None, help="Space-separated SSH host list"
    )
    parser.add_argument("--master-addr", type=str, default=None)
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--ifname", type=str, default=None)
    parser.add_argument("--remote-root", type=str, default=None)
    parser.add_argument("--remote-python", type=str, default=None)
    parser.add_argument("--remote-gdcp", type=str, default=None)
    # Pluggable storage metrics hook (TODO for storage team)
    parser.add_argument("--storage-hook", type=str, default="todo")
    parser.add_argument("--storage-hook-config", type=Path, default=None)
    return parser.parse_args(argv)


def _print_plan_table(plan: dict) -> None:
    print(f"Planned cases: {plan['case_count']}")
    pre = plan["preflight"]
    print(
        f"Peak estimated checkpoint size: {pre['peak_case_estimated_gib']:.3f} GiB | "
        f"fincore: {pre['fincore_available']}"
    )
    if "free_disk_gib" in pre:
        print(
            f"Target FS free space: {pre['free_disk_gib']:.2f} GiB "
            f"(1.5x margin ok: {pre['disk_margin_ok']})"
        )
    if pre["warnings"]:
        print("Warnings:")
        for w in pre["warnings"]:
            print(f"  - {w}")
    print("")
    header = (
        f"{'CASE_ID':<46} {'MODEL':<13} {'W':>3} {'LAYOUT':<14} "
        f"{'FMT':<11} {'STATE':<12} {'EST_GIB':>8} {'TENSORS':>9} {'RESHARD':>7}"
    )
    print(header)
    print("-" * len(header))
    for item in plan["cases"]:
        c = item["case"]
        e = item["estimate"]
        print(
            f"{c['case_id']:<46} {c['model']:<13} {c['ranks']:>3} {c['layout']:<14} "
            f"{c['checkpoint_format']:<11} {c['state']:<12} "
            f"{e['total_logical_bytes'] / GIB:>8.3f} {e['total_tensor_count']:>9,} "
            f"{len(c['reshard_targets']):>7}"
        )


def main(argv=None):
    args = parse_args(argv)
    if args.list_models:
        for name, meta in MODEL_PRESETS.items():
            print(
                f"{name:<14} [{meta['tier']:<11}] {meta['family']:<24} {meta['description']}"
            )
        return
    if args.list_suites:
        print("\n".join(BUILT_IN_SUITES))
        return

    rank_ladder = [int(x.strip()) for x in args.rank_ladder.split(",") if x.strip()]
    if args.suite_file is not None:
        cases = load_suite_file(args.suite_file)
    else:
        cases = build_suite(
            args.suite,
            models=args.models,
            formats=args.formats,
            ranks=args.ranks,
            rank_ladder=rank_ladder,
            state=args.default_state,
        )
    cases = filter_cases(
        cases,
        models=args.models if args.suite_file else None,
        formats=args.formats,
        layouts=args.layouts,
        states=args.states,
        max_ranks=args.max_ranks,
        case_filter=args.case_filter,
    )

    if args.pattern:
        cases = [replace(case, pattern=args.pattern) for case in cases]

    if args.emit_steps or args.print_commands:
        run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S-%fZ")
        remote_root = args.remote_root or f"/root/gdcp-eval-{run_id}"
        inventory = load_inventory(args.inventory)
        steps = emit_steps(
            cases,
            inventory=inventory,
            run_id=run_id,
            remote_root=remote_root,
            checkpoint_root=args.checkpoint_root,
            efs_budget_gib=args.efs_budget_gib,
            stage_profile=args.stage_profile,
            keep_checkpoints=args.keep_checkpoints,
            verify=args.verify,
            timeout=args.timeout,
            storage_hook=args.storage_hook,
            storage_hook_config=args.storage_hook_config,
            cache_drop_cmd=args.cache_drop_cmd,
            ring_bytes=args.ring_bytes,
            block_bytes=args.block_bytes,
        )
        if not steps:
            raise SystemExit("No steps match the requested suite filters")
        if args.print_commands:
            print_commands(steps, inventory)
        if args.emit_steps:
            args.emit_steps.parent.mkdir(parents=True, exist_ok=True)
            args.emit_steps.write_text(
                "".join(json.dumps(step) + "\n" for step in steps)
            )
            print(
                f"Emitted {len(steps)} steps for {run_id} to {args.emit_steps}",
                file=sys.stderr,
            )
        return

    if args.plan_only:
        plan = build_plan(
            cases,
            checkpoint_root=args.checkpoint_root,
            efs_budget_gib=args.efs_budget_gib,
            keep_checkpoints=args.keep_checkpoints,
        )
        _print_plan_table(plan)
        if args.output is not None:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
            print(f"\nSaved plan to {args.output / 'plan.json'}")
        return

    if args.output is None or args.checkpoint_root is None:
        raise SystemExit(
            "--output and --checkpoint-root are required unless --plan-only is set"
        )

    ssh_hosts = args.ssh_hosts.split() if args.ssh_hosts else None
    summary = run_suite(
        cases,
        output_dir=args.output,
        checkpoint_root=args.checkpoint_root,
        cluster_mode=args.cluster_mode,
        stage_profile=args.stage_profile,
        keep_checkpoints=args.keep_checkpoints,
        verify=args.verify,
        continue_on_error=args.continue_on_error,
        resume=args.resume,
        timeout=args.timeout,
        storage_hook=args.storage_hook,
        storage_hook_config=args.storage_hook_config,
        cache_drop_cmd=args.cache_drop_cmd,
        ring_bytes=args.ring_bytes,
        block_bytes=args.block_bytes,
        ssh_hosts=ssh_hosts,
        master_addr=args.master_addr,
        master_port=args.master_port,
        ifname=args.ifname,
        remote_root=args.remote_root,
        remote_python=args.remote_python,
        remote_gdcp=args.remote_gdcp,
        efs_budget_gib=args.efs_budget_gib,
        run_id=args.run_id,
    )
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "passed": summary["passed"],
                "failed": summary["failed"],
                "total_seconds": summary["total_seconds"],
                "report": str((args.output / "report.md").resolve()),
                "csv": str((args.output / "results.csv").resolve()),
            }
        )
    )
    if summary["failed"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
