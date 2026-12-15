"""Resolve reloadable handles for torch APIs that require a native group."""


def unwrap_group(group):
    seen = set()
    while group is not None:
        inner = getattr(group, "group", None)
        if inner is None:
            break
        if id(group) in seen:
            raise ValueError("cyclic process group wrapper")
        seen.add(id(group))
        group = inner
    return group
