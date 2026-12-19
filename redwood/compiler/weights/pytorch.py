from __future__ import annotations

import pickletools
import zipfile
from pathlib import Path

import numpy as np
from pydantic import InstanceOf, TypeAdapter

from .weights_dataclasses import _SOURCE_DTYPES, _ScalarDType, _WeightSource
from .weights_pydantic_models import _TorchTensor

_TORCH_DTYPES: dict[str, _ScalarDType] = {
    "torch BoolStorage": "BOOL",
    "torch CharStorage": "I8",
    "torch ByteStorage": "U8",
    "torch ShortStorage": "I16",
    "torch IntStorage": "I32",
    "torch LongStorage": "I64",
    "torch HalfStorage": "F16",
    "torch BFloat16Storage": "BF16",
    "torch FloatStorage": "F32",
    "torch uint16": "U16",
    "torch uint32": "U32",
    "torch uint64": "U64",
    "torch float8_e4m3fn": "F8_E4M3",
}
_STATE_DICT = TypeAdapter(dict[str, InstanceOf[_TorchTensor]])


def _rebuild(function: object, args: object) -> object:
    if function == "collections OrderedDict" and args == ():
        return {}
    if function == "torch._utils _rebuild_qtensor":
        raise ValueError("unsupported PyTorch quantization")
    if not isinstance(args, tuple) or not args:
        raise ValueError("invalid PyTorch tensor arguments")
    if function == "torch._utils _rebuild_parameter" and isinstance(
        args[0], _TorchTensor
    ):
        return args[0]
    if len(args) < 4 or not isinstance(args[0], tuple):
        raise ValueError(f"unsupported PyTorch checkpoint object: {function}")
    storage, offset, shape, stride, *extra = args
    dtype = storage[1]
    match function, extra:
        case "torch._utils _rebuild_tensor_v3", [
            _,
            _,
            str() as element_type,
            *metadata,
        ] if dtype == "torch.storage UntypedStorage":
            dtype = element_type
        case "torch._utils _rebuild_tensor_v2", [_, _, *metadata]:
            pass
        case "torch._utils _rebuild_tensor", []:
            metadata = []
        case _:
            raise ValueError(f"unsupported PyTorch checkpoint object: {function}")
    if any(metadata):
        raise ValueError("unsupported PyTorch tensor metadata")
    if not isinstance(dtype, str) or dtype not in _TORCH_DTYPES:
        raise ValueError(f"unsupported PyTorch dtype: {dtype}")
    return _TorchTensor.model_validate(
        {
            "storage": storage,
            "offset": offset,
            "shape": shape,
            "stride": stride,
            "dtype": _TORCH_DTYPES[dtype],
        }
    )


def _state_dict(data: bytes) -> dict[str, _TorchTensor]:
    # Interpret only state-dict data. Never import or call functions named by a pickle.
    stack: list[object] = []
    marks: list[int] = []
    memo: dict[int, object] = {}
    for opcode, arg, _ in pickletools.genops(data):
        match opcode.name:
            case "PROTO" | "FRAME" | "BINPERSID":
                continue
            case (
                "GLOBAL"
                | "BINUNICODE"
                | "SHORT_BINUNICODE"
                | "BININT"
                | "BININT1"
                | "BININT2"
                | "LONG1"
                | "LONG4"
                | "BINFLOAT"
                | "NONE"
            ):
                stack.append(arg)
            case "STACK_GLOBAL":
                name = stack.pop()
                module = stack.pop()
                if not isinstance(name, str) or not isinstance(module, str):
                    raise TypeError("invalid PyTorch global")
                stack.append(f"{module} {name}")
            case "NEWTRUE" | "NEWFALSE":
                stack.append(opcode.name == "NEWTRUE")
            case "BINPUT" | "LONG_BINPUT" if isinstance(arg, int):
                memo[arg] = stack[-1]
            case "MEMOIZE":
                memo[len(memo)] = stack[-1]
            case "BINGET" | "LONG_BINGET" if isinstance(arg, int):
                stack.append(memo[arg])
            case "MARK":
                marks.append(len(stack))
            case "EMPTY_TUPLE":
                stack.append(())
            case "TUPLE" | "TUPLE1" | "TUPLE2" | "TUPLE3":
                start = marks.pop() if opcode.name == "TUPLE" else -int(opcode.name[-1])
                stack[start:] = [tuple(stack[start:])]
            case "EMPTY_DICT":
                stack.append({})
            case "EMPTY_LIST":
                stack.append([])
            case "APPEND" | "APPENDS":
                start = marks.pop() if opcode.name == "APPENDS" else len(stack) - 1
                items = stack[start - 1]
                if not isinstance(items, list):
                    raise TypeError("invalid PyTorch list")
                items.extend(stack[start:])
                del stack[start:]
            case "SETITEM" | "SETITEMS":
                start = marks.pop() if opcode.name == "SETITEMS" else len(stack) - 2
                mapping = stack[start - 1]
                if not isinstance(mapping, dict):
                    raise TypeError("invalid PyTorch dictionary")
                for key, value in zip(
                    stack[start::2], stack[start + 1 :: 2], strict=True
                ):
                    if key in mapping:
                        raise ValueError(f"duplicate PyTorch checkpoint key: {key}")
                    mapping[key] = value
                del stack[start:]
            case "REDUCE":
                args = stack.pop()
                stack.append(_rebuild(stack.pop(), args))
            case "BUILD":
                # OrderedDict attributes contain per-module version metadata.
                attributes = stack.pop()
                if not isinstance(stack[-1], dict) or not isinstance(attributes, dict):
                    raise TypeError("invalid PyTorch state dictionary metadata")
            case "STOP" if len(stack) == 1 and not marks:
                state = stack.pop()
                if isinstance(state, dict):
                    for key in ("state_dict", "model_state_dict", "model"):
                        if isinstance(state.get(key), dict):
                            state = state[key]
                            break
                return _STATE_DICT.validate_python(state, strict=True)
            case _:
                raise ValueError(f"unsupported PyTorch pickle opcode: {opcode.name}")
    raise ValueError("incomplete PyTorch checkpoint metadata")


def _layout(
    tensor: _TorchTensor, itemsize: int, storage_size: int, key: str
) -> tuple[int, tuple[int, ...] | None]:
    # Logical size and physical extent can differ for slices and expanded views.
    size = extent = itemsize
    contiguous = True
    strides = tuple(step * itemsize for step in tensor.stride)
    for dim, stride in zip(reversed(tensor.shape), reversed(strides), strict=True):
        if dim > 1:
            contiguous &= stride == size
            extent += (dim - 1) * stride
        size *= dim
    if tensor.offset * itemsize + (extent if size else 0) > storage_size:
        raise ValueError(f"invalid PyTorch tensor extent: {key}")
    return size, None if contiguous else strides


def _pytorch_sources(name: str, path: Path) -> dict[str, _WeightSource]:
    path = path.resolve()
    state = path.stat()
    tensors: dict[str, _WeightSource] = {}
    try:
        with path.open("rb") as file, zipfile.ZipFile(file) as archive:
            entries = archive.namelist()
            headers = [key for key in entries if key.endswith("/data.pkl")]
            if len(headers) != 1 or len(set(entries)) != len(entries):
                raise ValueError(f"invalid PyTorch checkpoint directory: {path}")
            header = headers[0]
            prefix = header.removesuffix("data.pkl")
            order = prefix + "byteorder"
            if order in entries and (
                archive.getinfo(order).file_size != 6
                or archive.read(order) != b"little"
            ):
                raise ValueError("only little-endian PyTorch checkpoints are supported")
            if archive.getinfo(header).file_size > 100_000_000:
                raise ValueError(f"oversized PyTorch checkpoint metadata: {path}")
            for key, tensor in _state_dict(archive.read(header)).items():
                _, storage_type, storage_key, _, count = tensor.storage
                info = archive.getinfo(prefix + "data/" + storage_key)
                itemsize = np.dtype(_SOURCE_DTYPES[tensor.dtype]).itemsize
                storage_size = (
                    count
                    if storage_type == "torch.storage UntypedStorage"
                    else count * itemsize
                )
                if (
                    info.compress_type != zipfile.ZIP_STORED
                    or info.compress_size != storage_size
                    or info.file_size != storage_size
                ):
                    raise ValueError(f"invalid or compressed PyTorch storage: {key}")
                # Opening a stored member skips its variable-size ZIP header and padding.
                with archive.open(info):
                    offset = file.tell() + tensor.offset * itemsize
                size, strides = _layout(tensor, itemsize, storage_size, key)
                tensors[key] = _WeightSource(
                    name,
                    key,
                    path,
                    tensor.dtype,
                    tensor.shape,
                    offset,
                    size,
                    state.st_size,
                    state.st_mtime_ns,
                    strides=strides,
                )
    except (
        zipfile.BadZipFile,
        KeyError,
        IndexError,
        TypeError,
        RuntimeError,
        OverflowError,
    ) as error:
        raise ValueError(
            f"invalid or unsupported PyTorch checkpoint: {path}"
        ) from error
    return tensors
