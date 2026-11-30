"""Checkpoint framework registry."""

FRAMEWORKS = ("fsdp2", "megatron")


def get_driver(framework):
    if framework == "fsdp2":
        from benchmarks.storage_eval.frameworks.fsdp2 import FSDP2Driver

        return FSDP2Driver()
    if framework == "megatron":
        from benchmarks.storage_eval.frameworks.megatron import MegatronDriver

        return MegatronDriver()
    raise ValueError(f"Unknown framework {framework!r}; choose from {FRAMEWORKS}")
