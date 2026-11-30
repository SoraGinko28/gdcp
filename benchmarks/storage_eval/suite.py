"""Turnkey three-dimensional (Model x Cluster x Parallelism) storage evaluation suite for GDCP."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks.storage_eval.cluster.controller import (
    Controller,
    select_nodes,
    step_hash,
    validate_report,
)
from benchmarks.storage_eval.cluster.guards import assert_allowed_efs_path
from benchmarks.storage_eval.reporting import write_outputs
from benchmarks.storage_eval.frameworks import FRAMEWORKS
from benchmarks.storage_eval.backend import (
    FORMATS,
    LAYOUTS,
    STATES,
    resolve_parallel_spec,
)
from benchmarks.storage_eval.models import (
    MODEL_PRESETS,
    ModelSpec,
    estimate_checkpoint,
    estimate_vm_admission,
    resolve_config_path,
    resolved_model_config,
)
from benchmarks.storage_eval.storage_hooks import (
    StorageHookContext,
    open_storage_hook,
    safe_hook_call,
)

GIB = 1024**3
REPO_ROOT = Path(__file__).resolve().parents[2]
BUILT_IN_SUITES = (
    "smoke",
    "model-scale",
    "parallel-scale",
    "reshard",
    "cluster-scale",
    "efs-4vm",
    "efs-8vm",
    "full",
)


@dataclass
class ReshardTarget:
    """Target topology for cross-layout / cross-world-size reshard evaluation."""

    name: str
    ranks: int
    layout: str = "fsdp"
    dp_replicate: int | None = None
    dp_shard: int | None = None
    tp: int | None = None
    mesh: str | None = None
    tp_style: str = "auto"
    placement_policy: str = "auto"
    phases: list[str] = field(default_factory=lambda: ["cold-load", "warm-load"])


@dataclass
class EvalCase:
    """Single declarative evaluation case in the storage benchmark matrix."""

    case_id: str
    category: str
    model: str
    ranks: int = 4
    layout: str = "fsdp"
    dp_replicate: int | None = None
    dp_shard: int | None = None
    tp: int | None = None
    mesh: str | None = None
    tp_style: str = "auto"
    placement_policy: str = "auto"
    checkpoint_format: str = "safetensors"
    state: str = "adamw-master"
    dtype: str = "bf16"
    device: str = "meta"
    pattern: str = "prng"
    framework: str = "fsdp2"
    max_shard_size: str | int | None = None
    sink: str = "ring"
    extra_state_bytes: int = 0
    num_layers: int | None = None
    hidden_size: int | None = None
    intermediate_size: int | None = None
    num_experts: int | None = None
    tie_word_embeddings: bool | None = None
    phases: list[str] = field(
        default_factory=lambda: ["save", "cold-load", "warm-load"]
    )
    repeats: int = 1
    reshard_targets: list[ReshardTarget] = field(default_factory=list)
    description: str = ""

    def model_spec(self) -> ModelSpec:
        return ModelSpec(
            config=self.model,
            dtype=self.dtype,
            num_layers=self.num_layers,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_experts=self.num_experts,
            tie_word_embeddings=self.tie_word_embeddings,
        )

    def validate(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", self.case_id):
            raise ValueError(f"Unsafe case ID: {self.case_id!r}")
        if self.checkpoint_format not in FORMATS:
            raise ValueError(
                f"{self.case_id}: unknown format {self.checkpoint_format!r}"
            )
        if self.layout not in LAYOUTS:
            raise ValueError(f"{self.case_id}: unknown layout {self.layout!r}")
        if self.state not in STATES:
            raise ValueError(f"{self.case_id}: unknown state {self.state!r}")
        if self.framework not in FRAMEWORKS:
            raise ValueError(f"{self.case_id}: unknown framework {self.framework!r}")
        if self.pattern not in ("prng", "position", "zero", "arange"):
            raise ValueError(f"{self.case_id}: unknown pattern {self.pattern!r}")
        if self.max_shard_size is not None and self.checkpoint_format != "hf":
            raise ValueError(f"{self.case_id}: max_shard_size requires HF")
        if self.repeats < 1:
            raise ValueError(f"{self.case_id}: repeats must be positive")
        if not self.phases or any(
            p not in ("save", "load", "cold-load", "warm-load") for p in self.phases
        ):
            raise ValueError(f"{self.case_id}: invalid phase schedule")
        if len(set(self.phases)) != len(self.phases):
            raise ValueError(f"{self.case_id}: duplicate phases")
        _parallel(self)
        names = set()
        for target in self.reshard_targets:
            if (
                not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", target.name)
                or target.name in names
            ):
                raise ValueError(
                    f"{self.case_id}: invalid or duplicate reshard target {target.name}"
                )
            if not target.phases or any(
                p not in ("load", "cold-load", "warm-load") for p in target.phases
            ):
                raise ValueError(f"{self.case_id}: invalid reshard load phases")
            names.add(target.name)
            _parallel(target)


_TOPOLOGY_FIELDS = (
    "dp_replicate",
    "dp_shard",
    "tp",
    "mesh",
    "tp_style",
    "placement_policy",
)


def _parallel(target):
    return resolve_parallel_spec(
        target.layout,
        target.ranks,
        **{key: getattr(target, key) for key in _TOPOLOGY_FIELDS},
    )


def case_config_hash(case):
    data = asdict(case)
    for key in ("case_id", "category", "description", "layout", *_TOPOLOGY_FIELDS):
        data.pop(key)
    for key in (
        "num_layers",
        "hidden_size",
        "intermediate_size",
        "num_experts",
        "tie_word_embeddings",
    ):
        data.pop(key)
    data["model"] = resolved_model_config(case.model_spec())
    data["topology"] = {
        key: value for key, value in asdict(_parallel(case)).items() if key != "layout"
    }
    data["reshard_targets"] = [
        {
            "topology": {
                key: value
                for key, value in asdict(_parallel(target)).items()
                if key != "layout"
            },
            "phases": target.phases,
        }
        for target in case.reshard_targets
    ]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _slug(*parts: Any) -> str:
    return "_".join(
        str(p).replace("/", "-").replace(" ", "-") for p in parts if p not in (None, "")
    )


def _make_smoke_suite(formats: tuple[str, ...]) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for fmt in formats:
        cases.append(
            EvalCase(
                case_id=_slug("smoke", "tiny", "fsdp", "w4", fmt),
                category="smoke",
                model="tiny",
                ranks=4,
                layout="fsdp",
                checkpoint_format=fmt,
                state="adamw-master",
                sink="check",
                description="Fast dense FSDP full-state round-trip with byte check",
            )
        )
        cases.append(
            EvalCase(
                case_id=_slug("smoke", "tiny", "hsdp-tp-mixed", "w4", fmt),
                category="smoke",
                model="tiny",
                ranks=4,
                layout="hsdp-tp-mixed",
                dp_replicate=2,
                dp_shard=1,
                tp=2,
                checkpoint_format=fmt,
                state="adamw",
                sink="check",
                description="3D HSDP+TP mixed Col/Row parallel with byte check",
            )
        )
        cases.append(
            EvalCase(
                case_id=_slug("smoke", "kimi-k2-tiny", "dp-tp-mixed", "w4", fmt),
                category="smoke",
                model="kimi-k2-tiny",
                ranks=4,
                layout="dp-tp-mixed",
                dp_shard=2,
                tp=2,
                checkpoint_format=fmt,
                state="adamw",
                sink="check",
                description="MoE Kimi-K2 tiny with DPxTP mixed parallel",
            )
        )
        cases.append(
            EvalCase(
                case_id=_slug("smoke", "reshard", "tiny", "w4-to-w3-and-dptp", fmt),
                category="reshard",
                model="tiny",
                ranks=4,
                layout="fsdp",
                checkpoint_format=fmt,
                state="adamw-master",
                sink="check",
                reshard_targets=[
                    ReshardTarget(name="fsdp-w3-uneven", ranks=3, layout="fsdp"),
                    ReshardTarget(
                        name="dptp-mixed-w4",
                        ranks=4,
                        layout="dp-tp-mixed",
                        dp_shard=2,
                        tp=2,
                    ),
                ],
                description="Core reshard smoke: uneven world 4->3 and 1D FSDP -> 2D DPxTP",
            )
        )
    return cases


def _make_model_scale_suite(
    models: list[str] | None,
    formats: tuple[str, ...],
    ranks: int,
    state: str,
) -> list[EvalCase]:
    chosen_models = models or [
        "1b",
        "3b",
        "7b",
        "8b",
        "14b",
        "32b",
        "70b",
        "110b",
        "kimi-k2-tiny",
        "kimi-k2-2l",
        "kimi-k2-4l",
        "kimi-k2",
    ]
    cases: list[EvalCase] = []
    for model in chosen_models:
        for fmt in formats:
            cases.append(
                EvalCase(
                    case_id=_slug("model", model, "fsdp", f"w{ranks}", state, fmt),
                    category="model-scale",
                    model=model,
                    ranks=ranks,
                    layout="fsdp",
                    checkpoint_format=fmt,
                    state=state,
                    description=(
                        f"Model scaling tier {model} "
                        f"({MODEL_PRESETS.get(model, {}).get('family', 'custom')})"
                    ),
                )
            )
    return cases


def _make_parallel_scale_suite(
    models: list[str] | None,
    formats: tuple[str, ...],
    ranks: int,
) -> list[EvalCase]:
    chosen_models = models or ["8b"]
    topologies: list[dict[str, Any]] = [
        {"tag": "fsdp", "layout": "fsdp"},
        {
            "tag": "placement-shard1",
            "layout": "placement",
            "placement_policy": "shard1",
        },
        {
            "tag": "placement-oproj",
            "layout": "placement",
            "placement_policy": "mixed-o-proj",
        },
    ]
    if ranks >= 2 and ranks % 2 == 0:
        topologies.extend(
            [
                {"tag": f"hsdp-2x{ranks // 2}", "layout": "hsdp", "dp_replicate": 2},
                {"tag": f"dptp-same-{ranks // 2}x2", "layout": "dp-tp-same", "tp": 2},
                {
                    "tag": f"dptp-diff-{ranks // 2}x2",
                    "layout": "dp-tp-different",
                    "tp": 2,
                },
                {"tag": f"dptp-mixed-{ranks // 2}x2", "layout": "dp-tp-mixed", "tp": 2},
            ]
        )
    if ranks >= 4 and ranks % 4 == 0:
        topologies.extend(
            [
                {
                    "tag": f"hsdp-tp-2x{ranks // 4}x2",
                    "layout": "hsdp-tp",
                    "dp_replicate": 2,
                    "tp": 2,
                },
                {
                    "tag": f"hsdp-tp-mixed-2x{ranks // 4}x2",
                    "layout": "hsdp-tp-mixed",
                    "dp_replicate": 2,
                    "tp": 2,
                },
                {"tag": f"dptp-mixed-{ranks // 4}x4", "layout": "dp-tp-mixed", "tp": 4},
            ]
        )
    if ranks >= 8 and ranks % 8 == 0:
        topologies.append(
            {
                "tag": f"hsdp-tp-mixed-2x{ranks // 8}x4",
                "layout": "hsdp-tp-mixed",
                "dp_replicate": 2,
                "tp": 4,
            }
        )

    cases: list[EvalCase] = []
    for model in chosen_models:
        for topo in topologies:
            for fmt in formats:
                cases.append(
                    EvalCase(
                        case_id=_slug("parallel", model, topo["tag"], f"w{ranks}", fmt),
                        category="parallel-scale",
                        model=model,
                        ranks=ranks,
                        layout=topo["layout"],
                        dp_replicate=topo.get("dp_replicate"),
                        dp_shard=topo.get("dp_shard"),
                        tp=topo.get("tp"),
                        placement_policy=topo.get("placement_policy", "auto"),
                        checkpoint_format=fmt,
                        state="adamw-master",
                        description=f"Parallelism scaling: {topo['tag']} on W={ranks}",
                    )
                )
        # Cover all optimizer states on 1D FSDP across all 3 formats
        for state in ("model", "sgd", "adamw", "flat"):
            for fmt in formats:
                cases.append(
                    EvalCase(
                        case_id=_slug("state", model, "fsdp", f"w{ranks}", state, fmt),
                        category="parallel-scale",
                        model=model,
                        ranks=ranks,
                        layout="fsdp",
                        checkpoint_format=fmt,
                        state=state,
                        description=f"Optimizer state variant: {state}",
                    )
                )
    return cases


def _make_reshard_suite(
    models: list[str] | None,
    formats: tuple[str, ...],
    ranks: int,
) -> list[EvalCase]:
    chosen_models = models or ["7b", "kimi-k2-2l"]
    w = max(4, ranks)
    cases: list[EvalCase] = []
    for model in chosen_models:
        for fmt in formats:
            targets_from_fsdp: list[ReshardTarget] = []
            if w >= 2 and w % 2 == 0:
                targets_from_fsdp.append(
                    ReshardTarget(name=f"fsdp-w{w // 2}", ranks=w // 2, layout="fsdp")
                )
                targets_from_fsdp.append(
                    ReshardTarget(
                        name=f"hsdp-2x{w // 2}", ranks=w, layout="hsdp", dp_replicate=2
                    )
                )
                targets_from_fsdp.append(
                    ReshardTarget(
                        name=f"dptp-mixed-{w // 2}x2",
                        ranks=w,
                        layout="dp-tp-mixed",
                        tp=2,
                    )
                )
            if w >= 3 and w != 64:
                # W=63 would require nine ranks per VM on the 8-VM inventory.
                uneven = w - 1
                targets_from_fsdp.append(
                    ReshardTarget(
                        name=f"fsdp-w{uneven}-uneven", ranks=uneven, layout="fsdp"
                    )
                )
            if w in (8, 64):
                target = w * 3 // 4
                targets_from_fsdp.append(
                    ReshardTarget(name=f"fsdp-w{target}", ranks=target)
                )
            if w >= 4 and w % 4 == 0:
                targets_from_fsdp.append(
                    ReshardTarget(
                        name=f"hsdp-tp-2x{w // 4}x2",
                        ranks=w,
                        layout="hsdp-tp-mixed",
                        dp_replicate=2,
                        tp=2,
                    )
                )
            cases.append(
                EvalCase(
                    case_id=_slug("reshard", model, f"from-fsdp-w{w}", fmt),
                    category="reshard",
                    model=model,
                    ranks=w,
                    layout="fsdp",
                    checkpoint_format=fmt,
                    state="adamw-master",
                    reshard_targets=targets_from_fsdp,
                    description=(
                        f"Save 1D FSDP W={w} -> load cross-world (incl. uneven) & cross-layout"
                    ),
                )
            )
            if w >= 4 and w % 4 == 0:
                cases.append(
                    EvalCase(
                        case_id=_slug("reshard", model, f"from-dptp-tp2-w{w}", fmt),
                        category="reshard",
                        model=model,
                        ranks=w,
                        layout="dp-tp-mixed",
                        tp=2,
                        checkpoint_format=fmt,
                        state="adamw-master",
                        reshard_targets=[
                            ReshardTarget(
                                name=f"dptp-tp4-w{w}",
                                ranks=w,
                                layout="dp-tp-mixed",
                                tp=4,
                            ),
                            ReshardTarget(
                                name=f"hsdp-tp-2x{w // 4}x2",
                                ranks=w,
                                layout="hsdp-tp-mixed",
                                dp_replicate=2,
                                tp=2,
                            ),
                            ReshardTarget(name=f"fsdp-w{w}", ranks=w, layout="fsdp"),
                        ],
                        description=f"Save DPxTP TP=2 W={w} -> TP=4, 3D HSDP+TP, and 1D FSDP",
                    )
                )
    return cases


def _make_cluster_scale_suite(
    models: list[str] | None,
    formats: tuple[str, ...],
    rank_ladder: list[int],
    state: str,
) -> list[EvalCase]:
    chosen_models = models or ["8b", "32b", "kimi-k2-4l"]
    cases: list[EvalCase] = []
    for model in chosen_models:
        for w in rank_ladder:
            for fmt in formats:
                cases.append(
                    EvalCase(
                        case_id=_slug("cluster", model, "fsdp", f"w{w}", fmt),
                        category="cluster-scale",
                        model=model,
                        ranks=w,
                        layout="fsdp",
                        checkpoint_format=fmt,
                        state=state,
                        description=f"Cluster world-size ladder: {model} FSDP W={w}",
                    )
                )
                if w >= 8 and w % 4 == 0:
                    cases.append(
                        EvalCase(
                            case_id=_slug(
                                "cluster", model, "hsdp-tp-mixed", f"w{w}", fmt
                            ),
                            category="cluster-scale",
                            model=model,
                            ranks=w,
                            layout="hsdp-tp-mixed",
                            dp_replicate=2,
                            tp=2,
                            checkpoint_format=fmt,
                            state=state,
                            description=f"Cluster world-size ladder: {model} 3D HSDP+TP W={w}",
                        )
                    )
    return cases


def _make_efs_4vm_suite(formats: tuple[str, ...]) -> list[EvalCase]:
    """SharedFS 4-VM functional cluster (4 VMs x 1-2 ranks/VM, 7.5 GiB RAM/VM)."""
    cases: list[EvalCase] = []
    for model in ("1b", "3b", "7b", "kimi-k2-tiny"):
        for fmt in formats:
            cases.append(
                EvalCase(
                    case_id=_slug("efs4", model, "fsdp", "w4", fmt),
                    category="efs-4vm",
                    model=model,
                    ranks=4,
                    layout="fsdp",
                    checkpoint_format=fmt,
                    state="adamw-master",
                    description="SharedFS 4-VM (1 rank/VM) FSDP full-state functional test",
                )
            )
    for fmt in formats:
        cases.append(
            EvalCase(
                case_id=_slug("efs4", "3b", "dptp-mixed", "w4", fmt),
                category="efs-4vm",
                model="3b",
                ranks=4,
                layout="dp-tp-mixed",
                dp_shard=2,
                tp=2,
                checkpoint_format=fmt,
                state="adamw-master",
                description="SharedFS 4-VM 2D DPxTP (2x2) functional test",
            )
        )
        cases.append(
            EvalCase(
                case_id=_slug("efs4", "3b", "reshard-w4-to-w4-hsdp-and-w3", fmt),
                category="reshard",
                model="3b",
                ranks=4,
                layout="fsdp",
                checkpoint_format=fmt,
                state="adamw-master",
                reshard_targets=[
                    ReshardTarget(
                        name="hsdp-2x2", ranks=4, layout="hsdp", dp_replicate=2
                    ),
                    ReshardTarget(name="dptp-2x2", ranks=4, layout="dp-tp-mixed", tp=2),
                    ReshardTarget(name="fsdp-w3", ranks=3),
                ],
                description="SharedFS 4-VM cross-layout reshard",
            )
        )
    return cases


def _make_efs_8vm_suite(formats: tuple[str, ...]) -> list[EvalCase]:
    """SharedFS 8-VM scale cluster (8 VMs x 8 ranks/VM = 64 ranks, 125 GiB RAM/VM)."""
    cases: list[EvalCase] = []
    for model in ("8b", "32b", "70b", "110b", "kimi-k2-4l", "kimi-k2"):
        for fmt in formats:
            cases.append(
                EvalCase(
                    case_id=_slug("efs8", model, "fsdp", "w64", fmt),
                    category="efs-8vm",
                    model=model,
                    ranks=64,
                    layout="fsdp",
                    checkpoint_format=fmt,
                    state="adamw-master",
                    description="SharedFS 8-VM x 8 ranks/VM (W=64) FSDP full-state scale test",
                )
            )
    for model in ("32b", "kimi-k2-4l"):
        for fmt in formats:
            cases.append(
                EvalCase(
                    case_id=_slug("efs8", model, "hsdp-tp-2x16x2", "w64", fmt),
                    category="efs-8vm",
                    model=model,
                    ranks=64,
                    layout="hsdp-tp-mixed",
                    dp_replicate=2,
                    dp_shard=16,
                    tp=2,
                    checkpoint_format=fmt,
                    state="adamw-master",
                    description="SharedFS 8-VM 3D HSDP+TP (2x16x2) W=64",
                )
            )
            cases.append(
                EvalCase(
                    case_id=_slug("efs8", model, "reshard-w64-to-dptp-and-w32", fmt),
                    category="reshard",
                    model=model,
                    ranks=64,
                    layout="fsdp",
                    checkpoint_format=fmt,
                    state="adamw-master",
                    reshard_targets=[
                        ReshardTarget(
                            name="hsdp-tp-2x16x2",
                            ranks=64,
                            layout="hsdp-tp-mixed",
                            dp_replicate=2,
                            dp_shard=16,
                            tp=2,
                        ),
                        ReshardTarget(name="fsdp-w32", ranks=32, layout="fsdp"),
                        ReshardTarget(name="fsdp-w48", ranks=48),
                    ],
                    description="SharedFS 8-VM cross-layout & scale-down reshard from W=64",
                )
            )
    return cases


def _make_file_layout_suite(formats):
    layouts = (
        ("hf", "single", None),
        ("hf", "1gb", "1GB"),
        ("safetensors", "per-rank", None),
        ("dcp", "rank-files", None),
    )
    return [
        EvalCase(
            case_id=_slug("file-layout", fmt, label),
            category="file-layout",
            model="1b",
            ranks=8,
            checkpoint_format=fmt,
            state="model",
            max_shard_size=size,
        )
        for fmt, label, size in layouts
        if fmt in formats
    ] + [
        EvalCase(
            case_id=_slug("empty-shard", fmt),
            category="functional",
            model="tiny",
            ranks=64,
            checkpoint_format=fmt,
            state="model",
            sink="check",
        )
        for fmt in formats
    ]


def build_suite(
    suite_name: str,
    *,
    models: list[str] | None = None,
    formats: list[str] | None = None,
    ranks: int = 8,
    rank_ladder: list[int] | None = None,
    state: str = "adamw-master",
) -> list[EvalCase]:
    """Generate a built-in evaluation matrix covering Model, Cluster, and Parallelism."""
    fmt_tuple = tuple(formats) if formats else FORMATS
    ladder = rank_ladder or [1, 2, 4, 8, 16, 32, 64]
    if suite_name == "smoke":
        cases = _make_smoke_suite(fmt_tuple)
    elif suite_name == "model-scale":
        cases = _make_model_scale_suite(models, fmt_tuple, ranks, state)
    elif suite_name == "parallel-scale":
        cases = _make_parallel_scale_suite(models, fmt_tuple, ranks)
    elif suite_name == "reshard":
        cases = _make_reshard_suite(models, fmt_tuple, ranks)
    elif suite_name == "cluster-scale":
        cases = _make_cluster_scale_suite(models, fmt_tuple, ladder, state)
    elif suite_name == "efs-4vm":
        cases = _make_efs_4vm_suite(fmt_tuple)
    elif suite_name == "efs-8vm":
        cases = _make_efs_8vm_suite(fmt_tuple)
    elif suite_name == "full":
        seen = set()
        cases = []
        for group in (
            _make_model_scale_suite(models, fmt_tuple, ranks, state),
            _make_parallel_scale_suite(models, fmt_tuple, ranks),
            _make_reshard_suite(models, fmt_tuple, ranks),
            _make_cluster_scale_suite(models, fmt_tuple, ladder, state),
            _make_file_layout_suite(fmt_tuple),
        ):
            for case in group:
                case_hash = case_config_hash(case)
                if case_hash not in seen:
                    seen.add(case_hash)
                    cases.append(case)
    else:
        raise ValueError(
            f"Unknown suite {suite_name!r}; expected one of {BUILT_IN_SUITES}"
        )
    for case in cases:
        case.validate()
    return cases


def load_suite_file(path: str | Path) -> list[EvalCase]:
    """Load a custom evaluation suite from a JSON file."""
    raw = json.loads(Path(path).read_text())
    items = raw["cases"] if isinstance(raw, dict) and "cases" in raw else raw
    cases = []
    defaults = raw.get("defaults", {}) if isinstance(raw, dict) else {}
    for item in items:
        data = dict(defaults, **item)
        targets = [ReshardTarget(**t) for t in data.pop("reshard_targets", [])]
        case = EvalCase(**data, reshard_targets=targets)
        case.validate()
        cases.append(case)
    return cases


def filter_cases(
    cases: list[EvalCase],
    *,
    models: list[str] | None = None,
    formats: list[str] | None = None,
    layouts: list[str] | None = None,
    states: list[str] | None = None,
    max_ranks: int | None = None,
    case_filter: str | None = None,
) -> list[EvalCase]:
    result = []
    for case in cases:
        if models and case.model not in models:
            continue
        if formats and case.checkpoint_format not in formats:
            continue
        if layouts and case.layout not in layouts:
            continue
        if states and case.state not in states:
            continue
        if max_ranks is not None:
            if case.ranks > max_ranks:
                continue
            if any(t.ranks > max_ranks for t in case.reshard_targets):
                continue
        if case_filter and case_filter not in case.case_id:
            continue
        result.append(case)
    return result


def build_plan(
    cases: list[EvalCase],
    checkpoint_root: Path | None = None,
    *,
    efs_budget_gib: float | None = None,
    inventory: dict | None = None,
    keep_checkpoints: bool = False,
) -> dict[str, Any]:
    """Build a dry-run plan with meta-device byte/tensor estimates and preflight checks."""
    plan_cases = []
    peak_bytes = 0
    all_warnings: list[str] = []
    total_bytes = 0
    case_ids = set()
    for case in cases:
        case.validate()
        if case.case_id in case_ids:
            raise ValueError(f"Duplicate case ID {case.case_id}")
        case_ids.add(case.case_id)
        estimates = []
        for target in (case, *case.reshard_targets):
            topology = _parallel(target)
            est = estimate_checkpoint(
                case.model_spec(),
                state=case.state,
                checkpoint_format=case.checkpoint_format,
                **{
                    name: getattr(topology, name)
                    for name in (
                        "world_size",
                        "dp_replicate",
                        "dp_shard",
                        "tp",
                        "tp_style",
                        "placement_policy",
                    )
                },
            )
            if inventory is not None:
                nodes = select_nodes(inventory, target.ranks)
                admission = estimate_vm_admission(
                    est, target.ranks, target.ranks // len(nodes)
                )
                est["vm_admission"] = admission
                est["warnings"].extend(admission["warnings"])
            estimates.append(est)
            all_warnings.extend(
                f"[{case.case_id}, W={target.ranks}] {w}" for w in est["warnings"]
            )
        est = estimates[0]
        checkpoint_copies = (
            1 if case.reshard_targets or "save" not in case.phases else case.repeats
        )
        extra_bytes = case.extra_state_bytes * case.ranks
        scalar_bytes = (
            est["model_tensor_count"] * 4 if case.state.startswith("adamw") else 0
        )
        checkpoint_payload = est["total_logical_bytes"] + extra_bytes + scalar_bytes
        nbytes = checkpoint_payload * checkpoint_copies
        peak_bytes = max(peak_bytes, nbytes)
        total_bytes += nbytes
        plan_cases.append(
            {
                "case": asdict(case),
                "estimate": est,
                "reshard_estimates": estimates[1:],
                "config_hash": case_config_hash(case),
                "expected_bytes": checkpoint_payload,
            }
        )

    preflight: dict[str, Any] = {
        "python": sys.executable,
        "platform": sys.platform,
        "fincore_available": shutil.which("fincore") is not None,
        "peak_case_estimated_bytes": peak_bytes,
        "peak_case_estimated_gib": round(peak_bytes / GIB, 3),
        "warnings": all_warnings,
    }
    if efs_budget_gib is not None:
        if not 0 < efs_budget_gib < float("inf"):
            raise ValueError("--efs-budget-gib must be a positive finite value")
        budget_bytes = total_bytes if keep_checkpoints else peak_bytes
        preflight.update(
            efs_budget_gib=efs_budget_gib,
            efs_budget_estimated_gib=budget_bytes / GIB,
            efs_budget_ok=budget_bytes <= efs_budget_gib * GIB,
        )
        if not preflight["efs_budget_ok"]:
            all_warnings.append(
                f"Estimated checkpoint occupancy {budget_bytes / GIB:.2f} GiB "
                f"exceeds EFS budget {efs_budget_gib:g} GiB"
            )
    if checkpoint_root is not None and inventory is None:
        probe_dir = checkpoint_root
        while not probe_dir.exists() and probe_dir != probe_dir.parent:
            probe_dir = probe_dir.parent
        usage = shutil.disk_usage(probe_dir)
        preflight["checkpoint_root"] = str(checkpoint_root)
        preflight["free_disk_bytes"] = usage.free
        preflight["free_disk_gib"] = round(usage.free / GIB, 2)
        preflight["disk_margin_ok"] = usage.free >= int(peak_bytes * 1.5)
        if not preflight["disk_margin_ok"]:
            preflight["warnings"].append(
                f"Free disk ({usage.free / GIB:.2f} GiB) is less than 1.5x peak case "
                f"estimate ({peak_bytes * 1.5 / GIB:.2f} GiB)"
            )
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "case_count": len(cases),
        "preflight": preflight,
        "cases": plan_cases,
    }


def _gdcp_cli_args(
    case: EvalCase,
    *,
    output: Path,
    checkpoint: Path,
    ranks: int,
    layout: str,
    dp_replicate: int | None,
    dp_shard: int | None,
    tp: int | None,
    mesh: str | None,
    tp_style: str,
    placement_policy: str,
    phases: list[str],
    keep: bool,
    repeats: int,
    stage_profile: bool,
    storage_hook: str,
    storage_hook_config: Path | None,
    cache_drop_cmd: str | None,
    ring_bytes: int | None,
    block_bytes: int | None,
    verify: bool,
    run_id: str,
    step_name: str,
    source_topology: dict | None = None,
    expected_bytes: int | None = None,
) -> list[str]:
    args = [
        "-m",
        "benchmarks.storage_eval.run",
        "--implementation",
        "gdcp",
        "--config",
        case.model,
        "--framework",
        case.framework,
        "--run-id",
        run_id,
        "--case-id",
        case.case_id,
        "--step-name",
        step_name,
        "--output",
        str(output),
        "--checkpoint-root",
        str(checkpoint),
        "--ranks",
        str(ranks),
        "--layout",
        layout,
        "--tp-style",
        tp_style,
        "--placement-policy",
        placement_policy,
        "--device",
        case.device,
        "--dtype",
        case.dtype,
        "--state",
        case.state,
        "--checkpoint-format",
        case.checkpoint_format,
        "--pattern",
        case.pattern,
        "--sink",
        "check" if (verify or case.sink == "check") else case.sink,
        "--phases",
        ",".join(phases),
        "--repeats",
        str(repeats),
        "--storage-hook",
        storage_hook,
    ]
    if case.max_shard_size is not None:
        args += ["--max-shard-size", str(case.max_shard_size)]
    if source_topology is not None:
        args += [
            "--source-topology-json",
            json.dumps(source_topology, separators=(",", ":")),
        ]
    if expected_bytes is not None:
        args += ["--expected-bytes", str(expected_bytes)]
    if dp_replicate is not None:
        args += ["--dp-replicate", str(dp_replicate)]
    if dp_shard is not None:
        args += ["--dp-shard", str(dp_shard)]
    if tp is not None:
        args += ["--tp", str(tp)]
    if mesh is not None:
        args += ["--mesh", mesh]
    if case.extra_state_bytes > 0:
        args += ["--extra-state-bytes", str(case.extra_state_bytes)]
    if case.num_layers is not None:
        args += ["--num-layers", str(case.num_layers)]
    if case.hidden_size is not None:
        args += ["--hidden-size", str(case.hidden_size)]
    if case.intermediate_size is not None:
        args += ["--intermediate-size", str(case.intermediate_size)]
    if case.num_experts is not None:
        args += ["--num-experts", str(case.num_experts)]
    if case.tie_word_embeddings is True:
        args.append("--tied")
    elif case.tie_word_embeddings is False:
        args.append("--untied")
    if keep:
        args.append("--keep")
    if stage_profile:
        args.append("--stage-profile")
    if storage_hook_config is not None:
        args += ["--storage-hook-config", str(storage_hook_config)]
    if cache_drop_cmd:
        args += ["--cache-drop-cmd", cache_drop_cmd]
    if ring_bytes is not None:
        args += ["--ring-bytes", str(ring_bytes)]
    if block_bytes is not None:
        args += ["--block-bytes", str(block_bytes)]
    if verify and case.device == "cpu":
        args.append("--check")
    return args


def _run_step(
    python_args: list[str],
    *,
    ranks: int,
    cluster_mode: str,
    env: dict[str, str],
    timeout: int,
) -> subprocess.CompletedProcess:
    if cluster_mode == "local":
        cmd = [sys.executable, *python_args]
        return subprocess.run(
            cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=timeout
        )
    if cluster_mode == "torchrun":
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node",
            str(ranks),
            *python_args,
            "--launcher",
            "env",
        ]
        return subprocess.run(
            cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=timeout
        )
    raise ValueError(
        f"Unsupported cluster mode {cluster_mode!r}; use --emit-steps for SSH"
    )


def _case_steps(case):
    if not case.reshard_targets:
        return [("main", case, case.phases, case.repeats, None)]
    source = dict(asdict(_parallel(case)), framework=case.framework, pp=1, ep=1)
    return [
        ("save", case, ["save"], 1, None),
        *(
            (f"load-{t.name}", t, t.phases, case.repeats, source)
            for t in case.reshard_targets
        ),
    ]


def _step_args(case, target, **kwargs):
    return _gdcp_cli_args(
        case,
        ranks=target.ranks,
        layout=target.layout,
        **{key: getattr(target, key) for key in _TOPOLOGY_FIELDS},
        **kwargs,
    )


def emit_steps(
    cases,
    *,
    inventory,
    run_id,
    remote_root,
    checkpoint_root=None,
    efs_budget_gib=None,
    stage_profile=False,
    keep_checkpoints=False,
    verify=False,
    timeout=3600,
    storage_hook="todo",
    storage_hook_config=None,
    cache_drop_cmd=None,
    ring_bytes=None,
    block_bytes=None,
):
    """Compile the model-aware matrix to versioned, stdlib-readable step records."""
    checkpoint_root = (
        checkpoint_root or Path(inventory["mount"]) / f"gdcp-eval-{run_id}"
    )
    if assert_allowed_efs_path(checkpoint_root, inventory["mount"]) != (
        Path(inventory["mount"]) / f"gdcp-eval-{run_id}"
    ):
        raise ValueError("SharedFS checkpoint root must match the mount and run ID")
    plan = build_plan(
        cases,
        efs_budget_gib=efs_budget_gib,
        inventory=inventory,
        keep_checkpoints=keep_checkpoints,
    )
    _assert_budget(plan)
    synchronized_root = Path(remote_root) / "gdcp"

    def synced_path(local_path):
        local = Path(local_path).resolve()
        if not local.is_relative_to(REPO_ROOT) or not local.exists():
            raise ValueError(
                f"Path must exist inside the synced gdcp checkout: {local}"
            )
        return synchronized_root / local.relative_to(REPO_ROOT)

    if storage_hook_config is not None:
        storage_hook_config = synced_path(storage_hook_config)
    rows = []
    for case, entry in zip(cases, plan["cases"], strict=True):
        steps = _case_steps(case)
        for i, (name, target, phases, repeats, source) in enumerate(steps, 1):
            checkpoint = checkpoint_root / case.case_id
            expected_bytes = entry["expected_bytes"]
            config = case.model
            if config not in MODEL_PRESETS:
                config = str(synced_path(resolve_config_path(config)))
            argv = _step_args(
                case,
                target,
                output=Path("/unused"),
                checkpoint=checkpoint,
                phases=phases,
                repeats=repeats,
                keep=True,
                stage_profile=stage_profile,
                storage_hook=storage_hook,
                storage_hook_config=storage_hook_config,
                cache_drop_cmd=cache_drop_cmd,
                ring_bytes=ring_bytes,
                block_bytes=block_bytes,
                verify=verify,
                run_id=run_id,
                step_name=name,
                source_topology=source,
                expected_bytes=expected_bytes,
            )
            output_index = argv.index("--output")
            del argv[output_index : output_index + 2]
            argv[argv.index("--config") + 1] = config
            nodes = select_nodes(inventory, target.ranks)
            estimate = (
                entry["estimate"]
                if source is None
                else entry["reshard_estimates"][i - 2]
            )
            row = {
                "schema_version": 1,
                "run_id": run_id,
                "case_id": case.case_id,
                "category": case.category,
                "name": name,
                "framework": case.framework,
                "format": case.checkpoint_format,
                "model": case.model,
                "state": case.state,
                "checkpoint": str(checkpoint),
                "phases": phases,
                "repeats": repeats,
                "ranks": target.ranks,
                "timeout": timeout,
                "node_ids": [n["id"] for n in nodes],
                "remote_root": str(remote_root),
                "keep": keep_checkpoints or i < len(steps),
                "keep_checkpoints": keep_checkpoints,
                "source_topology": source,
                "topology": dict(
                    asdict(_parallel(target)),
                    framework=case.framework,
                    pp=1,
                    ep=1,
                ),
                "expected_bytes": expected_bytes,
                "python_args": argv,
                "storage_hook": storage_hook,
                "storage_hook_config": str(storage_hook_config)
                if storage_hook_config
                else None,
                "vm_admission": estimate["vm_admission"],
            }
            row["step_hash"] = step_hash(row)
            rows.append(row)
    if rows:
        Controller(rows, inventory, Path("."))
    return rows


def print_commands(steps, inventory):
    if not steps:
        return
    controller = Controller(steps, inventory, Path("."))
    for step in steps:
        nodes = select_nodes(inventory, step["ranks"])
        ctx = controller.step_context(step, nodes)
        for i, node in enumerate(nodes):
            spec = controller._node_spec(step, node, i, nodes, "$MASTER_PORT", ctx)
            env = [f"{key}={value}" for key, value in spec["env"].items()]
            print(f"# {step['case_id']} {step['name']} on {node['ssh_target']}")
            cmd = shlex.join(["env", *env, *spec["command"]]).replace(
                "'$MASTER_PORT'", '"$MASTER_PORT"'
            )
            print(f"(cd {shlex.quote(spec['cwd'])} && {cmd})")


def _assert_budget(plan):
    pre = plan["preflight"]
    if pre.get("efs_budget_ok") is False:
        raise ValueError(
            f"Estimated occupancy {pre['efs_budget_estimated_gib']:.2f} GiB "
            f"exceeds --efs-budget-gib {pre['efs_budget_gib']:g}"
        )


def run_suite(
    cases: list[EvalCase],
    *,
    output_dir: Path,
    checkpoint_root: Path,
    cluster_mode: str = "local",
    stage_profile: bool = False,
    keep_checkpoints: bool = False,
    verify: bool = False,
    continue_on_error: bool = False,
    resume: bool = False,
    timeout: int = 3600,
    storage_hook: str = "todo",
    storage_hook_config: Path | None = None,
    cache_drop_cmd: str | None = None,
    ring_bytes: int | None = None,
    block_bytes: int | None = None,
    ssh_hosts: list[str] | None = None,
    master_addr: str | None = None,
    master_port: int = 29500,
    ifname: str | None = None,
    remote_root: str | None = None,
    remote_python: str | None = None,
    remote_gdcp: str | None = None,
    efs_budget_gib: float | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Execute local cases and emit results.json, results.csv and report.md."""
    if cluster_mode == "ssh":
        raise ValueError(
            "SSH multi-node execution uses --emit-steps and cluster/sharedfs/controller.py"
        )
    output_dir = output_dir.resolve()
    checkpoint_root = checkpoint_root.resolve()
    old_plan = output_dir / "plan.json"
    if resume and run_id is None and old_plan.is_file():
        run_id = json.loads(old_plan.read_text()).get("run_id")
    run_id = run_id or f"local-{time.time_ns()}"
    plan = build_plan(
        cases,
        checkpoint_root=checkpoint_root,
        efs_budget_gib=efs_budget_gib,
        keep_checkpoints=keep_checkpoints,
    )
    _assert_budget(plan)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    plan["run_id"] = run_id
    old_plan.write_text(json.dumps(plan, indent=2) + "\n")
    env = dict(os.environ)
    for name in ("OMP_NUM_THREADS", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        env.setdefault(name, "1")

    results = []
    started_all = time.perf_counter()
    hook, hook_error = open_storage_hook(storage_hook, storage_hook_config)
    for idx, (case, entry) in enumerate(zip(cases, plan["cases"], strict=True), 1):
        case_out = output_dir / "cases" / case.case_id
        case_ckpt = checkpoint_root / case.case_id
        marker = case_out / "case_result.json"
        if resume and marker.is_file():
            existing = json.loads(marker.read_text())
            if (
                existing["status"] == "pass"
                and existing.get("config_hash") == entry["config_hash"]
            ):
                results.append(existing)
                continue
        if case_out.exists():
            shutil.rmtree(case_out)
        case_out.mkdir(parents=True)
        expected_bytes = entry["expected_bytes"]
        ctx = StorageHookContext(
            run_id=run_id,
            case_id=case.case_id,
            checkpoint_dir=case_ckpt,
            output_dir=case_out,
            role="cluster",
            checkpoint_format=case.checkpoint_format,
            model=case.model,
            layout=case.layout,
            state=case.state,
            expected_bytes=expected_bytes,
            world_size=case.ranks,
        )
        case_started = time.perf_counter()
        record = {
            "index": idx,
            "case_id": case.case_id,
            "category": case.category,
            "model": case.model,
            "ranks": case.ranks,
            "layout": case.layout,
            "checkpoint_format": case.checkpoint_format,
            "state": case.state,
            "framework": case.framework,
            "reshard": bool(case.reshard_targets),
            "status": "fail",
            "steps": [],
            "config_hash": entry["config_hash"],
            "storage_metrics": {
                "status": "todo",
                "hook": storage_hook,
                "load_hook": hook_error,
            },
        }
        storage = record["storage_metrics"]
        storage["case_start"] = safe_hook_call(hook.on_case_start, ctx)
        error = None
        try:
            if case_ckpt.exists() and resume:
                _delete_local(case_ckpt, hook, ctx)
            if case_ckpt.exists():
                raise FileExistsError(f"Checkpoint path already exists: {case_ckpt}")
            for name, target, phases, repeats, source in _case_steps(case):
                step_out = case_out / ("run" if name == "main" else name)
                step_ctx = StorageHookContext(
                    **{
                        **vars(ctx),
                        "step": name,
                        "output_dir": step_out,
                        "layout": target.layout,
                        "world_size": target.ranks,
                        "source_topology": source,
                        "target_topology": asdict(_parallel(target)),
                        "source_run_id": run_id if source else None,
                    }
                )
                storage["active_step_start"] = safe_hook_call(
                    hook.on_step_start, step_ctx
                )
                try:
                    args = _step_args(
                        case,
                        target,
                        output=step_out,
                        checkpoint=case_ckpt,
                        phases=phases,
                        keep=True,
                        repeats=repeats,
                        stage_profile=stage_profile,
                        storage_hook=storage_hook,
                        storage_hook_config=storage_hook_config,
                        cache_drop_cmd=cache_drop_cmd,
                        ring_bytes=ring_bytes,
                        block_bytes=block_bytes,
                        verify=verify,
                        run_id=run_id,
                        step_name=name,
                        source_topology=source,
                        expected_bytes=expected_bytes,
                    )
                    proc = _run_step(
                        args,
                        ranks=target.ranks,
                        cluster_mode=cluster_mode,
                        env=env,
                        timeout=timeout,
                    )
                    if proc.returncode != 0:
                        raise RuntimeError(
                            f"{case.case_id} {name} failed (rc={proc.returncode}):\n"
                            f"{proc.stdout}\n{proc.stderr}"
                        )
                    report = validate_report(
                        json.loads((step_out / "report.json").read_text()),
                        {
                            "phases": phases,
                            "repeats": repeats,
                            "run_id": run_id,
                            "case_id": case.case_id,
                            "name": name,
                            "ranks": target.ranks,
                            "framework": case.framework,
                        },
                    )
                    record["steps"].append(
                        {
                            "name": f"reshard:{name[5:]}" if source else name,
                            "ranks": target.ranks,
                            "layout": target.layout,
                            "bytes": report["bytes"],
                            "file_count": report["file_count"],
                            "parallel": report["parallel"],
                            "phases": report["phases"],
                            "storage_metrics": report.get("storage_metrics"),
                            "delete_seconds": None,
                        }
                    )
                finally:
                    storage["active_step_end"] = safe_hook_call(
                        hook.on_step_end, step_ctx
                    )
            record["status"] = "pass"
        except Exception as exc:
            error = exc
            record["error"] = str(exc)
            storage["abort"] = safe_hook_call(hook.on_abort, ctx)
        finally:
            record["delete_seconds"] = None
            if (
                not keep_checkpoints
                and case_ckpt.exists()
                and not isinstance(error, FileExistsError)
            ):
                try:
                    record["delete_seconds"] = _delete_local(case_ckpt, hook, ctx)
                except OSError as exc:
                    error = error or exc
                    record.update(
                        error=str(error), status="fail", cleanup_error=str(exc)
                    )
                if record["steps"]:
                    record["steps"][-1]["delete_seconds"] = record["delete_seconds"]
            storage["case_end"] = safe_hook_call(hook.on_case_end, ctx)
            record["elapsed_seconds"] = round(time.perf_counter() - case_started, 3)
            marker.write_text(json.dumps(record, indent=2) + "\n")
            results.append(record)
        if error and not continue_on_error:
            write_outputs(output_dir, plan, results, time.perf_counter() - started_all)
            raise error

    return write_outputs(output_dir, plan, results, time.perf_counter() - started_all)


def _delete_local(path, hook, ctx):
    safe_hook_call(hook.before_delete, ctx)
    start = time.perf_counter()
    try:
        shutil.rmtree(path)
        return time.perf_counter() - start
    finally:
        safe_hook_call(hook.after_delete, ctx)
