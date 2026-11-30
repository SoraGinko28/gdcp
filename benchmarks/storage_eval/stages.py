"""Partition one rank's phase wall time using exclusive profiler timings."""

STAGES = {
    "cpu-plan": (
        "mapping",
        "gdtensor-planning",
        "gdtensor-validation",
        "storage-layout",
        "tensor-schema",
        "dcp-session-planning",
        "dcp-load-offsets",
    ),
    "collective": ("rank-agreement-digests",),
    "metadata-io": ("metadata-read-decode", "inventory", "manifest"),
    "commit": ("publish-finish",),
}


def stage_buckets(wall, stages, accessor_gen_seconds=0, accessor_check_seconds=0):
    def seconds(name):
        return max(0, stages.get(name, {}).get("seconds", 0))

    accessor = accessor_gen_seconds + accessor_check_seconds
    buckets = {bucket: sum(map(seconds, names)) for bucket, names in STAGES.items()}
    buckets["payload-io"] = max(0, seconds("payload-io") - accessor)
    buckets["accessor"] = accessor
    # Modified libraries can call the accessor outside the probed payload stage.
    # Preserve measured times and expose any over-accounting as a signed residual.
    buckets["unattributed"] = wall - sum(buckets.values())
    return buckets
