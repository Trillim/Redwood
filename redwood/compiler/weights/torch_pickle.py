from __future__ import annotations

import io
import mmap
import pickletools
from typing import IO, cast

from .weights_dataclasses import _ScalarDType, _TorchGlobal
from .weights_pydantic_models import _TorchStorage, _TorchTensor

_TYPED: dict[str, _ScalarDType] = {
    "torch BoolStorage": "BOOL",
    "torch CharStorage": "I8",
    "torch ByteStorage": "U8",
    "torch ShortStorage": "I16",
    "torch IntStorage": "I32",
    "torch LongStorage": "I64",
    "torch HalfStorage": "F16",
    "torch BFloat16Storage": "BF16",
    "torch FloatStorage": "F32",
}
_UNTYPED: dict[str, _ScalarDType] = {
    "torch bool": "BOOL",
    "torch int8": "I8",
    "torch uint8": "U8",
    "torch int16": "I16",
    "torch uint16": "U16",
    "torch int32": "I32",
    "torch uint32": "U32",
    "torch int64": "I64",
    "torch uint64": "U64",
    "torch float16": "F16",
    "torch bfloat16": "BF16",
    "torch float32": "F32",
    "torch float8_e4m3fn": "F8_E4M3",
}


def _storage(reference: object, legacy: bool) -> _TorchStorage:
    if not isinstance(reference, tuple) or len(reference) != (6 if legacy else 5):
        raise ValueError("invalid PyTorch storage reference")
    tag, kind, key, device, count, *view = reference
    if tag != "storage" or not isinstance(kind, _TorchGlobal):
        raise ValueError("invalid PyTorch storage descriptor")
    dtype = _TYPED.get(kind.name)
    if dtype is None and kind.name != "torch.storage UntypedStorage":
        if kind.name.startswith("torch Q"):
            raise ValueError(f"unsupported PyTorch quantization: {kind.name}")
        raise ValueError(f"unsupported PyTorch dtype: {kind.name}")
    return _TorchStorage(
        key=key, device=device, dtype=dtype, count=count, view=view[0] if view else None
    )


def _rebuild(function: object, args: object) -> object:
    if not isinstance(function, _TorchGlobal) or not isinstance(args, tuple):
        raise TypeError("invalid PyTorch pickle reduction")
    match function.name, args:
        case "collections OrderedDict", ():
            return {}
        case "torch._utils _rebuild_parameter", (_TorchTensor() as tensor, bool(), _):
            return tensor
        case "torch._utils _rebuild_qtensor", _:
            raise ValueError("unsupported PyTorch quantization")
        case "builtins slice" | "__builtin__ slice", (_, _, _):
            # Slice values can occur in training metadata alongside the state dict.
            return slice(*args)
        case _, (_TorchStorage() as storage, offset, shape, stride, *extra):
            pass
        case _:
            raise ValueError(f"unsupported PyTorch checkpoint object: {function.name}")

    dtype = storage.dtype
    match function.name, extra:
        case "torch._utils _rebuild_tensor", []:
            metadata = []
        case "torch._utils _rebuild_tensor_v2", [bool(), _, *metadata]:
            pass
        case "torch._utils _rebuild_tensor_v3", [
            bool(),
            _,
            _TorchGlobal(element),
            *metadata,
        ] if dtype is None:
            dtype = _UNTYPED.get(element)
            if dtype is None:
                raise ValueError(f"unsupported PyTorch dtype: {element}")
        case _:
            raise ValueError(f"invalid or unsupported PyTorch tensor: {function.name}")
    if dtype is None or metadata not in ([], [None], [{}]):
        raise ValueError("unsupported PyTorch tensor representation")
    return _TorchTensor.model_validate(
        {
            "storage": storage,
            "offset": offset,
            "shape": shape,
            "stride": stride,
            "dtype": dtype,
        }
    )


def _read_pickle(
    stream: io.BytesIO | mmap.mmap,
    storages: dict[str, _TorchStorage] | None = None,
    *,
    legacy: bool = False,
) -> object:
    """Interpret data opcodes only. Globals are inert names, never imported or called."""
    stack: list[object] = []
    parents: list[list[object]] = []
    memo: dict[int, object] = {}
    frame_end = 0
    start = stream.tell()
    for opcode, arg, position in pickletools.genops(cast(IO[bytes], stream)):
        if position == frame_end:
            frame_end = 0
        if frame_end and stream.tell() > frame_end:
            raise ValueError("invalid PyTorch pickle frame")
        match opcode.name:
            case "PROTO" if (
                position == start and isinstance(arg, int) and 1 <= arg <= 5
            ):
                continue
            case "FRAME" if not frame_end and isinstance(arg, int):
                frame_end = stream.tell() + arg
            case "GLOBAL" if isinstance(arg, str):
                stack.append(_TorchGlobal(arg))
            case "STACK_GLOBAL":
                name = stack.pop()
                module = stack.pop()
                if not isinstance(name, str) or not isinstance(module, str):
                    raise TypeError("invalid PyTorch global")
                stack.append(_TorchGlobal(f"{module} {name}"))
            case "BINPERSID" if storages is not None:
                storage = _storage(stack.pop(), legacy)
                root = storage
                if storage.view is not None:
                    _, offset, size = storage.view
                    if offset + size > storage.count:
                        raise ValueError(f"invalid PyTorch storage view: {storage.key}")
                    root = storage.model_copy(update={"view": None})
                if storages.setdefault(storage.key, root) != root:
                    raise ValueError(f"conflicting PyTorch storage: {storage.key}")
                stack.append(storage)
            case (
                "BINUNICODE"
                | "SHORT_BINUNICODE"
                | "BINUNICODE8"
                | "BINSTRING"
                | "SHORT_BINSTRING"
                | "BININT"
                | "BININT1"
                | "BININT2"
                | "INT"
                | "LONG"
                | "LONG1"
                | "LONG4"
                | "BINFLOAT"
                | "NONE"
                | "BINBYTES"
                | "SHORT_BINBYTES"
            ):
                stack.append(arg)
            case "NEWTRUE" | "NEWFALSE":
                stack.append(opcode.name == "NEWTRUE")
            case "BINPUT" | "LONG_BINPUT" if isinstance(arg, int):
                memo[arg] = stack[-1]
            case "MEMOIZE":
                memo[len(memo)] = stack[-1]
            case "BINGET" | "LONG_BINGET" if isinstance(arg, int):
                stack.append(memo[arg])
            case "MARK":
                parents.append(stack)
                stack = []
            case "EMPTY_TUPLE":
                stack.append(())
            case "TUPLE":
                values = tuple(stack)
                stack = parents.pop()
                stack.append(values)
            case "TUPLE1" | "TUPLE2" | "TUPLE3":
                count = int(opcode.name[-1])
                if len(stack) < count:
                    raise ValueError("incomplete PyTorch tuple")
                stack[-count:] = [tuple(stack[-count:])]
            case "EMPTY_DICT":
                stack.append({})
            case "EMPTY_LIST":
                stack.append([])
            case "APPEND" | "APPENDS":
                if opcode.name == "APPEND":
                    items = [stack.pop()]
                else:
                    items, stack = stack, parents.pop()
                target = stack[-1]
                if not isinstance(target, list):
                    raise TypeError("invalid PyTorch list")
                target.extend(items)
            case "SETITEM" | "SETITEMS":
                if opcode.name == "SETITEM":
                    value = stack.pop()
                    items = [stack.pop(), value]
                else:
                    items, stack = stack, parents.pop()
                mapping = stack[-1]
                if not isinstance(mapping, dict):
                    raise TypeError("invalid PyTorch dictionary")
                for key, value in zip(items[::2], items[1::2], strict=True):
                    if key in mapping:
                        raise ValueError(f"duplicate PyTorch checkpoint key: {key}")
                    mapping[key] = value
            case "REDUCE":
                args = stack.pop()
                stack.append(_rebuild(stack.pop(), args))
            case "BUILD":
                attributes = stack.pop()
                if not isinstance(stack[-1], dict) or not isinstance(attributes, dict):
                    raise TypeError("invalid PyTorch state dictionary metadata")
            case "STOP":
                if (
                    len(stack) != 1
                    or parents
                    or (frame_end and frame_end != stream.tell())
                ):
                    raise ValueError("invalid PyTorch pickle structure")
                return stack.pop()
            case _:
                raise ValueError(f"unsupported PyTorch pickle opcode: {opcode.name}")
    raise ValueError("incomplete PyTorch checkpoint metadata")
