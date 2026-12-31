from __future__ import annotations

import atexit
import ctypes as c
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import cast

from .kernel_dataclasses import _Backend, _ParameterField, _ParameterSchema

_LOADED_FILES = ExitStack()
atexit.register(_LOADED_FILES.close)


def _load_library(path: Path) -> c.CDLL:
    # dlopen caches filenames; a private copy permits rebuilding the custom library.
    with ExitStack() as temporary:
        # NFS can retain a mapped file under a hidden name until unload.
        # Avoid a private directory that would still be busy during cleanup.
        target = temporary.enter_context(
            NamedTemporaryFile(
                prefix="redwood-kernel-load-", suffix=path.suffix, delete_on_close=False
            )
        )
        with path.open("rb") as source:
            shutil.copyfileobj(source, target)
        target.close()
        copy = Path(target.name)
        library = c.CDLL(str(copy))
        if sys.platform == "win32":
            release = c.WinDLL("kernel32").FreeLibrary
            release.argtypes, release.restype = [c.c_void_p], c.c_int
            _LOADED_FILES.enter_context(temporary.pop_all())
            _LOADED_FILES.callback(release, library._handle)
        return library


_SOFTWARE_CAPABILITIES = {
    "m": 1 << 32,
    "openblas": 1 << 33,
    "accelerate": 1 << 34,
}
_CAPABILITY_FLAGS: dict[_Backend, dict[str, int]] = {
    "scalar": {**_SOFTWARE_CAPABILITIES},
    "metal": {"metal": 1 << 8, "metal_bf16": 1 << 10},
    "x86": {
        **_SOFTWARE_CAPABILITIES,
        "avx2": 1 << 0,
        "avx512f": 1 << 1,
        "avx512bw": 1 << 2,
        "avx512dq": 1 << 3,
        "avx512vl": 1 << 4,
        "avx_vnni": 1 << 5,
        "avx512_vnni": 1 << 6,
        "fma": 1 << 7,
        "f16c": 1 << 9,
        "amx_bf16": 1 << 11,
        "intel": 1 << 12,
        "amd": 1 << 13,
        "avx512_bf16": 1 << 14,
        "openblas_packed": 1 << 35,
    },
    "neon": {
        **_SOFTWARE_CAPABILITIES,
        "neon": 1 << 0,
        "dotprod": 1 << 1,
        "fp16": 1 << 2,
        "fhm": 1 << 3,
        "bf16": 1 << 4,
        "i8mm": 1 << 5,
    },
}


class _NativeParameter(c.Structure):
    _fields_ = [
        ("name", c.c_char_p),
        ("type", c.c_char_p),
        ("offset", c.c_size_t),
        ("length", c.c_char_p),
    ]


class _NativeSchema(c.Structure):
    _fields_ = [
        ("size", c.c_size_t),
        ("alignment", c.c_size_t),
        ("field_count", c.c_size_t),
        ("fields", c.POINTER(_NativeParameter)),
        ("input_count", c.c_size_t),
        ("output_count", c.c_size_t),
        ("requirements", c.c_void_p),
        ("can_alias", c.c_void_p),
        ("input_alignments", c.POINTER(c.c_size_t)),
        ("output_alignments", c.POINTER(c.c_size_t)),
        ("scratch_alignment", c.c_size_t),
    ]


class _NativeCapabilities(c.Structure):
    _fields_ = [
        ("abi_version", c.c_uint32),
        ("required", c.c_uint64),
    ]


_NATIVE_TYPES: dict[
    str, type[c.c_size_t | c.c_int32 | c.c_uint32 | c.c_int64 | c.c_uint64 | c.c_float]
] = {
    "size_t": c.c_size_t,
    "int32_t": c.c_int32,
    "uint32_t": c.c_uint32,
    "int64_t": c.c_int64,
    "uint64_t": c.c_uint64,
    "float": c.c_float,
}


def _read_features(library: c.CDLL, backend: _Backend) -> int:
    features = library.redwood_features
    features.argtypes, features.restype = [], c.c_uint64
    return int(features()) & sum(_CAPABILITY_FLAGS[backend].values())


def _read_capabilities(library: c.CDLL, name: str) -> int:
    function = getattr(library, f"{name}_capabilities")
    function.argtypes, function.restype = [], c.POINTER(_NativeCapabilities)
    capabilities = cast("c._Pointer[_NativeCapabilities]", function())
    if not capabilities or capabilities.contents.abi_version != 1:
        raise ValueError(f"{name}: incompatible kernel ABI")
    return int(capabilities.contents.required)


def _read_schema(library: c.CDLL, name: str) -> _ParameterSchema:
    native_function = getattr(library, f"{name}_parameters")
    native_function.argtypes, native_function.restype = (
        [],
        c.POINTER(_NativeSchema),
    )
    schema = cast("c._Pointer[_NativeSchema]", native_function())
    if not schema:
        raise ValueError(f"{name}: missing kernel parameter schema")
    native = schema.contents
    if (
        not native.requirements
        or (native.field_count and not native.fields)
        or (native.input_count and not native.input_alignments)
        or (native.output_count and not native.output_alignments)
    ):
        raise ValueError(f"{name}: incomplete parameter schema")
    inputs = tuple(native.input_alignments[i] for i in range(native.input_count))
    outputs = tuple(native.output_alignments[i] for i in range(native.output_count))
    alignments = (*inputs, *outputs, native.scratch_alignment)
    if any(alignment.bit_count() != 1 for alignment in alignments):
        raise ValueError(f"{name}: invalid buffer alignment")

    fields: dict[str, _ParameterField] = {}
    for index in range(native.field_count):
        field = native.fields[index]
        if not field.name or not field.type:
            raise ValueError(f"{name}: invalid schema field")
        key = field.name.decode()
        kind = field.type.decode()
        if key in fields or kind not in _NATIVE_TYPES:
            raise ValueError(f"{name}: invalid schema field {key}")
        fields[key] = _ParameterField(
            key,
            kind,
            field.offset,
            field.length.decode() if field.length is not None else None,
        )
    native_type = cast(
        type[c.Structure],
        type(
            f"{name}Parameters",
            (c.Structure,),
            {
                "_fields_": [
                    (
                        field.name,
                        c.c_void_p
                        if field.length is not None
                        else _NATIVE_TYPES[field.type],
                    )
                    for field in fields.values()
                ]
            },
        ),
    )
    if (
        c.sizeof(native_type) != native.size
        or c.alignment(native_type) != native.alignment
    ):
        raise ValueError(f"{name}: inconsistent parameter schema")
    for field in fields.values():
        if getattr(native_type, field.name).offset != field.offset:
            raise ValueError(f"{name}: inconsistent field offset")
        if field.length is not None:
            length = fields.get(field.length)
            if length is None or length.length is not None or length.type == "float":
                raise ValueError(f"{name}: invalid array length field {field.length}")
    return _ParameterSchema(
        native.size,
        native.alignment,
        tuple(fields.values()),
        native.input_count,
        native.output_count,
        inputs,
        outputs,
        native.scratch_alignment,
        int(native.requirements),
        int(native.can_alias) if native.can_alias else None,
        native_type,
    )
