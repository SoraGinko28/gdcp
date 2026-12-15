"""Deterministic checkpoint manifests and explicit storage reconstruction."""

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from math import prod
from pathlib import Path
from string import Formatter

from gdtensor.builder import global_tensor_meta_of

from ._storage_spec import (
    array,
    describe_component as describe_component,
    fields,
    integer,
    rebuild_component as rebuild_component,
    safe_relative as _safe_relative,
    shape,
    stream_component,
    rank_recipe,
    stream_rank_component,
    tensor_world,
)

MANIFEST_NAME = "gdcp_manifest.json"
OBJECTS_NAME = "objects.json"
HF_COMMITTED_NAME = ".gdtensor_committed"
PENDING_NAME = ".gdcp_pending"


STEP_DIRECTORY = re.compile(r"global_step_([0-9]+)")


def numbered_generations(entries):
    candidates = []
    for entry in entries:
        match = STEP_DIRECTORY.fullmatch(entry.name)
        if match:
            # Prefer the unpadded spelling when two names represent the same step.
            candidates.append((int(match[1]), -len(entry.name), entry))
    return [entry for _, _, entry in sorted(candidates, reverse=True)]


def checkpoint_path(path):
    raw = os.fspath(path)
    # pathlib collapses the double slash when the caller passes a Path.
    if raw.lower().startswith("hdfs:/"):
        raise ValueError(
            "this local filesystem operation requires a staged path for hdfs://"
        )
    return Path(raw)


@dataclass
class CheckpointDesc:
    manifest: dict
    world_size: int | None = None
    framework: str | None = None
    global_steps: int | None = None
    component_objects: dict = field(default_factory=dict)
    rank_state: dict = field(default_factory=dict)
    logical_shapes: dict = field(default_factory=dict)
    file_bytes: dict = field(default_factory=dict)

    @property
    def storage_view(self):
        return self.manifest["storage_view"]

    def to_dict(self):
        return self.manifest


def _completion_marker(root):
    manifest = (root / MANIFEST_NAME).is_file()
    hf = (root / HF_COMMITTED_NAME).is_file()
    if manifest and hf:
        raise ValueError(
            f"ambiguous checkpoint format: {MANIFEST_NAME} and {HF_COMMITTED_NAME}"
        )
    if manifest:
        return MANIFEST_NAME
    if hf:
        return HF_COMMITTED_NAME
    return None


def _atomic_write(path, emit):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb", buffering=256 * 1024) as file:
            emit(file.write)
            file.flush()
            os.fsync(file.fileno())
            entry = os.fstat(file.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return entry.st_dev, entry.st_ino


def atomic_write(path, data):
    return _atomic_write(path, lambda write: write(data))


def json_bytes(value):
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def compact_json_bytes(value):
    return json.dumps(
        value, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode()


@dataclass
class _StreamingManifest:
    storage_view: dict
    session_configure: dict | None

    def emit(self, write):
        worlds = {name: rank_recipe(*view) for name, view in self.storage_view.items()}
        factored = bool(worlds) and None not in worlds.values()
        version = 2 if factored else 1
        write(b'{"gdcp_version":' + compact_json_bytes(version) + b',"storage_view":{')
        for i, (name, (table, layout)) in enumerate(self.storage_view.items()):
            _safe_relative(name)
            if i:
                write(b",")
            write(compact_json_bytes(name) + b":")
            if factored:
                stream_rank_component(
                    write, compact_json_bytes, table, layout, worlds[name]
                )
            else:
                stream_component(write, compact_json_bytes, table, layout)
        write(b'},"session_configure":' + compact_json_bytes(self.session_configure))
        write(b',"objects":' + compact_json_bytes(OBJECTS_NAME) + b"}")


def write_manifest(path, desc):
    target = Path(path) / MANIFEST_NAME
    if isinstance(desc, _StreamingManifest):
        _atomic_write(target, desc.emit)
    else:
        manifest = desc.manifest if isinstance(desc, CheckpointDesc) else desc
        atomic_write(target, compact_json_bytes(manifest))


def _unique_mapping(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate checkpoint field {key!r}")
        result[key] = value
    return result


def _invalid_number(number):
    raise ValueError(f"invalid JSON number {number}")


def _read_json(path, sources=None):
    data = path.read_bytes()
    if sources is not None:
        sources[path] = (len(data), hashlib.sha256(data).digest())
    return json.loads(
        data,
        object_pairs_hook=_unique_mapping,
        parse_constant=_invalid_number,
    )


def _manifest_header(root, sources=None):
    manifest = _read_json(Path(root) / MANIFEST_NAME, sources)
    fields(manifest, "gdcp_version", "storage_view", "session_configure", "objects")
    if integer(manifest["gdcp_version"]) not in (1, 2):
        raise ValueError(f"unsupported gdcp_version {manifest['gdcp_version']!r}")
    if (
        manifest["objects"] not in (None, OBJECTS_NAME)
        or manifest["session_configure"] is not None
    ):
        raise ValueError("invalid manifest objects or session_configure")
    if type(manifest["storage_view"]) is not dict:
        raise ValueError("invalid storage_view")
    for name, component in manifest["storage_view"].items():
        _safe_relative(name)
        if type(component) is not dict or ("templates" in component) != (
            manifest["gdcp_version"] == 2
        ):
            raise ValueError("component schema differs from gdcp_version")
    return manifest


def _manifest_format(manifest):
    formats = {
        view["physical_layout"]["container_format"]
        for view in manifest["storage_view"].values()
    }
    return "dcp" if "distcp" in formats else "safetensors"


@dataclass
class _LoadDescription:
    manifest: dict
    world_size: int | None
    component_objects: dict
    rank_state: dict
    logical_shapes: dict
    file_bytes: dict


def _matches_fingerprint(path, size, digest):
    with path.open("rb") as file:
        if os.fstat(file.fileno()).st_size != size:
            return False
        # hashlib.file_digest is unavailable on Python 3.10.
        hasher = hashlib.sha256()
        while chunk := file.read(256 * 1024):
            hasher.update(chunk)
        return hasher.digest() == digest


class _ManifestSnapshot:
    """Use exactly the validated agreement inputs for one subsequent load."""

    def __init__(self, path, names):
        self.root = Path(path)
        self.sources = {}
        rebuilt = dict.fromkeys(names)
        description = read_manifest(
            path, _rebuilt_components=rebuilt, _sources=self.sources
        )
        self.format = _manifest_format(description.manifest)
        self.has_storage_view = bool(description.storage_view)
        self._contents: tuple[_LoadDescription, dict] | None = (
            _LoadDescription(
                {
                    key: description.manifest[key]
                    for key in ("session_configure", "gdcp_version")
                },
                description.world_size,
                description.component_objects,
                description.rank_state,
                description.logical_shapes,
                description.file_bytes,
            ),
            rebuilt,
        )

    def read(self):
        if self._contents is None:
            raise RuntimeError("manifest snapshot already consumed")
        return self._contents

    def take(self, path):
        contents = self.read()
        if Path(path) != self.root or any(
            not _matches_fingerprint(src, *fingerprint)
            for src, fingerprint in self.sources.items()
        ):
            raise ValueError("checkpoint metadata changed after load agreement")
        self.sources.clear()
        self._contents = None
        return contents


def read_manifest(path, *, _rebuilt_components=None, _sources=None):
    root = Path(path)
    manifest = _manifest_header(root, _sources)
    saved = CheckpointDesc(manifest)
    if manifest["objects"] is not None:
        from ._hdfs import local_file

        objects = read_checkpoint_objects(
            local_file(root / OBJECTS_NAME), _sources=_sources
        )
        saved = CheckpointDesc(
            manifest,
            world_size=objects["world_size"],
            framework=objects["framework"],
            global_steps=objects["global_steps"],
            component_objects=objects["components"],
            rank_state=objects["rank_state"],
            logical_shapes=objects["logical_shapes"],
            file_bytes=objects["file_bytes"],
        )
        if not (
            saved.component_objects.keys()
            == saved.storage_view.keys()
            == saved.file_bytes.keys()
        ):
            raise ValueError("objects.json component names differ from storage_view")
        if saved.logical_shapes.keys() - saved.storage_view.keys():
            raise ValueError("unknown logical_shapes component")
    for name, spec in saved.storage_view.items():
        table, layout = rebuild_component(spec, saved.world_size)
        if saved.world_size is None and table.named_d_tensors:
            saved.world_size = tensor_world(table.named_d_tensors[0])
        if manifest["objects"] is not None:
            _validate_component_objects(saved, name, table, layout)
        if _rebuilt_components is not None and name in _rebuilt_components:
            _rebuilt_components[name] = table, layout
    return saved


def _validate_component_objects(saved, name, table, layout):
    sizes = saved.file_bytes[name]
    paths = set(layout.file_paths.values())
    # DCP can have a parameter-group record outside the tensor file list.
    allowed = paths | (
        {"__0_0.distcp"} if layout.container_format == "distcp" else set()
    )
    if paths - sizes.keys() or sizes.keys() - allowed:
        raise ValueError(f"{name}: file_bytes disagrees with physical layout")
    logical = saved.logical_shapes.get(name, {})
    if not logical:
        return
    rows = {row.global_tensor_id: row for row in table.named_d_tensors}
    for key, dims in logical.items():
        if key not in rows or prod(shape(dims)) != prod(
            global_tensor_meta_of(rows[key]).global_shape
        ):
            raise ValueError(f"{name}: invalid logical shape for {key}")


def _encode_object(value):
    if isinstance(value, dict):
        # Tagged dictionaries are arrays of pairs. Order their scalar keys here,
        # including mixed key types, without sorting every JSON schema node.
        keys = sorted(value, key=lambda key: (type(key).__name__, key))
        return {"dict": [[key, _encode_object(value[key])] for key in keys]}
    if isinstance(value, tuple):
        return {"tuple": [_encode_object(item) for item in value]}
    if isinstance(value, list):
        return {"list": [_encode_object(item) for item in value]}
    if value is None or type(value) in (str, bool, int, float):
        return value
    raise TypeError(f"non-JSON optimizer object {type(value).__name__}")


def _decode_object(value):
    if value is None or type(value) in (str, bool, int, float):
        return value
    if not isinstance(value, dict) or len(value) != 1:
        raise ValueError("invalid objects.json container")
    tag, items = next(iter(value.items()))
    if tag == "dict":
        pairs = array(items)
        if any(type(pair) is not list or len(pair) != 2 for pair in pairs):
            raise ValueError("invalid objects.json dictionary entry")
        return _unique_mapping((key, _decode_object(item)) for key, item in pairs)
    if tag in ("tuple", "list"):
        values = [_decode_object(item) for item in array(items)]
        return tuple(values) if tag == "tuple" else values
    raise ValueError("invalid objects.json container")


def write_objects(path, objects):
    atomic_write(
        path,
        compact_json_bytes(
            {"gdcp_objects_version": 1, "value": _encode_object(objects)}
        ),
    )


def read_objects(path):
    document = _read_json(Path(path))
    if document["gdcp_objects_version"] != 1:
        raise ValueError("unsupported objects.json version")
    return _decode_object(document["value"])


def write_checkpoint_objects(path, state, world_size, rank_state, file_bytes):
    logical_shapes = {}
    for component in state.components:
        logical = {
            row.global_tensor_id: component.logical_shapes[row.global_tensor_id]
            for row in component.table.named_d_tensors
            if row.global_tensor_id in component.logical_shapes
        }
        if logical:
            logical_shapes[component.name] = logical
    document = {
        "gdcp_objects_version": 1,
        "framework": state.framework,
        "world_size": world_size,
        "global_steps": state.global_steps,
        "components": {c.name: _encode_object(c.objects) for c in state.components},
        "rank_state": rank_state,
        "logical_shapes": logical_shapes,
        "file_bytes": file_bytes,
    }
    atomic_write(path, compact_json_bytes(document))


def _validate_rank_state(inventory, world):
    for name, info in inventory.items():
        _safe_relative(name)
        fields(info, "ranks", "pattern")
        ranks = [integer(rank, 0) for rank in array(info["ranks"])]
        if not ranks or max(ranks) >= world or len(set(ranks)) != len(ranks):
            raise ValueError(f"{name}: invalid rank_state ranks")
        pattern = info["pattern"]
        parts = Formatter().parse(pattern)
        if any(
            key not in (None, "rank") or spec or conversion
            for _, key, spec, conversion in parts
        ):
            raise ValueError(f"{name}: invalid rank_state pattern")
        filenames = {pattern.format(rank=rank) for rank in ranks}
        if len(filenames) != len(ranks):
            raise ValueError(f"{name}: duplicate rank_state filenames")
        for filename in filenames:
            _safe_relative(filename)


def read_checkpoint_objects(path, *, _sources=None):
    document = _read_json(Path(path), _sources)
    fields(
        document,
        "gdcp_objects_version",
        "framework",
        "world_size",
        "global_steps",
        "components",
        "rank_state",
        "logical_shapes",
        "file_bytes",
    )
    if integer(document["gdcp_objects_version"]) != 1:
        raise ValueError("unsupported checkpoint objects version")
    world = integer(document["world_size"], 1)
    if type(document["framework"]) is not str:
        raise ValueError("invalid checkpoint framework")
    if document["global_steps"] is not None:
        integer(document["global_steps"])
    for field_name in ("components", "rank_state", "logical_shapes", "file_bytes"):
        if type(document[field_name]) is not dict:
            raise ValueError(f"invalid objects.json {field_name}")
    _validate_rank_state(document["rank_state"], world)
    for mapping in (document["logical_shapes"], document["file_bytes"]):
        if any(type(value) is not dict for value in mapping.values()):
            raise ValueError("invalid objects.json component mapping")
    for sizes in document["file_bytes"].values():
        for name, size in sizes.items():
            _safe_relative(name)
            integer(size, 0)
    objects = {}
    for name, value in document["components"].items():
        fields(value, "dict")
        objects[name] = _decode_object(value)
    document["components"] = objects
    return document
