"""Compile stock C with Clang and inspect the expanded, typed program."""

import ast
import re
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import msgspec
from kernel_blas import check_blas


class _Type(msgspec.Struct):
    qualType: str


class _Node(msgspec.Struct):
    kind: str = ""
    id: str = ""
    name: str = ""
    type: _Type | None = None
    referencedDecl: "_Node | None" = None
    storageClass: str = ""
    opcode: str = ""
    referencedMemberDecl: str = ""
    targetLabelDeclId: str = ""
    declId: str = ""
    value: str | int | None = None
    inner: tuple["_Node", ...] = ()

    @property
    def ctype(self) -> str:
        return self.type.qualType if self.type else ""

    @property
    def ref(self) -> str:
        return self.referencedDecl.name if self.referencedDecl else self.name

    @property
    def base(self) -> "_Node":
        expr = self
        while expr.kind in {"ImplicitCastExpr", "ParenExpr", "CStyleCastExpr"}:
            expr = expr.inner[0]
        return expr

    def walk(self) -> Iterator["_Node"]:
        yield self
        for child in self.inner:
            yield from child.walk()


def _command(root: Path, backend: str) -> list[str]:
    arch = "x86_64" if backend == "x86" else "aarch64"
    system = "apple-macos11" if sys.platform == "darwin" else "linux-gnu"
    return [
        "clang",
        "-target",
        f"{arch}-{system}",
        "-std=gnu11",
        f"-I{root}",
        "-Werror=vla",
        "-Werror=unused-result",
        "-Werror=unused-variable",
        "-Werror=unused-but-set-variable",
        "-Werror=missing-variable-declarations",
        "-Werror=return-type",
        "-Werror=incompatible-function-pointer-types",
    ]


def _compile(command: list[str], source: bytes = b"") -> bytes:
    result = subprocess.run(command, input=source, capture_output=True, check=False)
    if result.returncode:
        raise ValueError(result.stderr.decode().strip())
    return result.stdout


# A macro-generated numeric table can produce over 1 GB of nested JSON. Type
# check the original translation unit, then omit just its constant data from
# the diagnostic AST. Keep the declaration, dimensions and all executable code.
_TABLE = re.compile(
    rb"^(static const (?:u?int\d+_t|float|double) \w+(?:\[\d+\]){2,} = )"
    rb"\{[\w\s,()]+\};",
    re.MULTILINE,
)


def _inspect(path: Path, header: Path) -> list[str]:
    flags = [
        *_command(path.parent.parent, path.parent.name),
        "-include-pch",
        str(header),
        "-fsyntax-only",
    ]
    try:
        source, tables = _TABLE.subn(rb"\g<1>{0};", path.read_bytes())
        if tables:
            _compile([*flags, str(path)])
        data = _compile([*flags, "-Xclang", "-ast-dump=json", "-x", "c", "-"], source)
        tree = msgspec.json.decode(data, type=_Node)
        del data
        issues = set(_rules(path, tree))
        # On Apple CI also check portable BLAS branches without Accelerate.
        if (
            sys.platform == "darwin"
            and b"REDWOOD_CAP_PLATFORM_BLAS" in source
            and b"__APPLE__" in source
        ):
            del tree
            data = _compile(
                [*flags, "-Xclang", "-ast-dump=json", "-x", "c", "-"],
                b"#undef __APPLE__\n" + source,
            )
            portable = msgspec.json.decode(data, type=_Node)
            issues.update(
                f"portable: {msg}" for msg in check_blas(_functions(portable), portable)
            )
        return sorted(issues)
    except (ValueError, msgspec.DecodeError) as error:
        return [str(error)]


def check_hosts(paths: list[Path]) -> Iterator[tuple[Path, str]]:
    # Keep SDK declarations out of each AST. Import only the headers used by that file.
    with TemporaryDirectory() as scratch, ProcessPoolExecutor(max_workers=4) as workers:
        headers: dict[tuple[str, ...], Path] = {}
        inputs = []
        for path in paths:
            backend = path.parent.name
            includes = tuple(
                re.findall(
                    r'^#include (<(?!metal_)[\w./]+>|"common.h")',
                    path.read_text(),
                    re.MULTILINE,
                )
            )
            key = (backend, *includes)
            if key not in headers:
                header = Path(scratch) / f"{len(headers)}.pch"
                source = "".join(
                    f"#include {h}\n"
                    for h in includes
                    if sys.platform == "darwin" or "Accelerate/" not in h
                )
                _compile(
                    [
                        *_command(path.parent.parent, backend),
                        "-x",
                        "c-header",
                        "-",
                        "-o",
                        str(header),
                    ],
                    source.encode(),
                )
                headers[key] = header
            inputs.append(headers[key])
        for path, errors in zip(
            paths, workers.map(_inspect, paths, inputs), strict=True
        ):
            for message in errors:
                yield path, message


# External functions must be reviewed when a new dependency is introduced.
_EXTERNAL = {
    "clock_gettime",
    "clock_gettime_nsec_np",
    "copysignf",
    "cos",
    "cosf",
    "erff",
    "expf",
    "fabsf",
    "floorf",
    "fmaf",
    "fmaxf",
    "fminf",
    "fmodf",
    "frexpf",
    "getenv",
    "ldexpf",
    "log",
    "logf",
    "memchr",
    "memcmp",
    "memcpy",
    "memmove",
    "memset",
    "modff",
    "nearbyintf",
    "sinf",
    "sqrt",
    "sqrtf",
    "tanhf",
    "pthread_cond_broadcast",
    "pthread_cond_destroy",
    "pthread_cond_timedwait_relative_np",
    "pthread_cond_wait",
    "pthread_mutex_destroy",
    "pthread_mutex_lock",
    "pthread_mutex_unlock",
    "pthread_once",
}
_INTRINSIC = re.compile(
    r"__builtin_(?:__(?:memcpy|memset|memmove)_chk|ctz|huge_valf|inff|nanf|object_size|prefetch|"
    r"isfinite|isnan|signbit)|__inline_(?:isfinite|isnan|signbit)[dfl]"
)


def _external(name: str, backend: str) -> bool:
    if name.startswith(("__builtin_ia32_", "__builtin_neon_")):
        return backend in {"x86", "neon"} and not name.endswith(("ldmxcsr", "stmxcsr"))
    if name in _EXTERNAL or _INTRINSIC.fullmatch(name):
        return True
    if backend == "neon":
        return bool(re.fullmatch(r"v\w+_\w+", name))
    return backend == "x86" and name.startswith(("_mm", "_tile_", "_cvtsh_"))


def _following(statement: _Node, parents: dict[str, _Node]) -> Iterator[_Node]:
    while statement.id in parents:
        block = parents[statement.id]
        if block.kind == "CompoundStmt":
            yield from block.inner[block.inner.index(statement) + 1 :]
        elif block.kind in {"ForStmt", "WhileStmt", "DoStmt"}:
            yield block
        statement = block


def _status(call: _Node, parents: dict[str, _Node]) -> bool:
    expr = call
    while parents[expr.id].kind in {
        "ConditionalOperator",
        "ImplicitCastExpr",
        "ParenExpr",
    }:
        parent = parents[expr.id]
        if parent.kind == "ConditionalOperator" and parent.inner[0] is expr:
            return False
        expr = parent
    statement = parents[expr.id]
    if statement.kind == "ReturnStmt":
        return True
    if statement.kind == "VarDecl":
        variable = statement
        statement = parents[statement.id]
    elif statement.opcode == "=":
        target = statement.inner[0].base
        if target.opcode == "*" and target.inner[0].base.ctype == "RedwoodStatus *":
            return (
                target.inner[0].base.referencedDecl is not None
                and target.inner[0].base.referencedDecl.kind == "ParmVarDecl"
            )
        if not target.referencedDecl:
            return False
        variable = target.referencedDecl
    else:
        return False
    if variable.ctype not in {"RedwoodStatus", "const RedwoodStatus"}:
        return False
    checked = False
    for following in _following(statement, parents):
        for node in following.walk():
            if not node.referencedDecl or node.referencedDecl.id != variable.id:
                continue
            use = parents[node.id]
            while use.kind in {"ImplicitCastExpr", "ParenExpr"}:
                use = parents[use.id]
            if use.kind == "ReturnStmt":
                return True
            if not checked:
                if use.opcode not in {"==", "!="} or not any(
                    n.base.ref == "REDWOOD_OK" for n in use.inner
                ):
                    return False
                checked = True
    return False


def _metal_handles(fn: _Node, funcs: dict[str, _Node]) -> Iterator[str]:
    nodes = [n for f in funcs.values() for n in f.walk()]
    parents = {c.id: n for n in nodes for c in n.inner}
    outputs, inputs, scratch = [n.id for n in fn.inner if n.kind == "ParmVarDecl"][:3]
    handles = {outputs, inputs, scratch}
    refs = [n for n in nodes if n.referencedDecl]
    while True:
        before = len(handles)
        for ref in refs:
            if not ref.referencedDecl or ref.referencedDecl.id not in handles:
                continue
            table = ref.referencedDecl.id in {outputs, inputs}
            expr = ref
            while True:
                p = parents[expr.id]
                if p.kind == "CStyleCastExpr" and p.ctype == "void":
                    break
                if (
                    p.kind in {"ImplicitCastExpr", "ParenExpr", "ConditionalOperator"}
                    or (p.kind == "CStyleCastExpr" and "*" in p.ctype)
                    or p.opcode in {"+", "-"}
                ):
                    expr = p
                    continue
                if p.kind == "ArraySubscriptExpr" and table:
                    table = False
                    expr = p
                    continue
                if (
                    p.kind == "CStyleCastExpr"
                    and p.ctype == "uintptr_t"
                    and parents[p.id].opcode in {"|", "&", "%"}
                ):
                    break
                if p.kind == "CallExpr" and p.inner[0].base.ref in funcs:
                    helper = funcs[p.inner[0].base.ref]
                    handles.add(helper.inner[p.inner.index(expr) - 1].id)
                    break
                if p.opcode in {"+=", "-="} and p.inner[0] is expr:
                    break
                if p.kind == "VarDecl":
                    handles.add(p.id)
                    break
                if p.opcode == "=":
                    dest = p.inner[0].base
                    if dest.referencedDecl:
                        handles.add(dest.referencedDecl.id)
                        break
                    if dest.ref == "data":
                        break
                if p.kind == "InitListExpr" and p.ctype == "RedwoodMetalBinding":
                    if p.inner[0] is not expr or p.inner[1].base.value != "0":
                        yield "Metal tensor and scratch bindings must use zero inline bytes"
                    break
                if p.opcode in {"==", "!="} or p.kind == "UnaryExprOrTypeTraitExpr":
                    break
                yield f"Metal host cannot use {ref.ref} as data ({p.kind})"
                break
        if len(handles) == before:
            return


def _schema(node: _Node) -> Iterator[str]:
    if len(node.inner) != 11:
        yield "incomplete parameter schema"
        return
    for label, index in (("input", 4), ("output", 5)):
        count = node.inner[index].base
        array = node.inner[index + 4].base
        if (
            count.kind == "IntegerLiteral"
            and array.kind == "DeclRefExpr"
            and int(array.ctype.split("[")[-1].strip("]")) < int(str(count.value))
        ):
            yield f"{label} alignment count does not match schema"
    if not node.inner[6].base.referencedDecl:
        yield "missing requirements callback"
    if node.inner[10].base.value == "0":
        yield "zero scratch alignment"


def _functions(tree: _Node) -> dict[str, _Node]:
    return {
        f.name: f
        for f in tree.inner
        if f.kind == "FunctionDecl" and any(s.kind == "CompoundStmt" for s in f.inner)
    }


def _rules(path: Path, tree: _Node) -> Iterator[str]:
    backend = path.parent.name
    funcs = _functions(tree)
    blas = False
    exports = [f for f in funcs.values() if f.storageClass != "static"]
    if len(exports) != 4 or any(
        not any(c.kind == "VisibilityAttr" for c in f.inner) for f in exports
    ):
        yield "expected four visible exports and static helpers after preprocessing"
    for var in tree.inner:
        if var.kind != "VarDecl":
            continue
        if var.storageClass != "static" and not var.name.endswith(
            ("_metal_start", "_metal_end")
        ):
            yield f"unexpected global {var.name}"
        if not (
            var.ctype.startswith("const ")
            or re.fullmatch(r"float\[\d+\]|atomic_uint|pthread_once_t", var.ctype)
        ) or ("*" in var.ctype and "*const" not in var.ctype):
            yield f"mutable global {var.name} can retain invocation state"
    common = set(
        re.findall(r"\b(redwood_\w+)\(", (path.parent.parent / "common.h").read_text())
    )
    targets = set()
    edges: dict[str, set[str]] = {}
    baseline = {f.name for f in exports if f.ctype.startswith("const ")}
    for fn in funcs.values():
        nodes = list(fn.walk())
        parents = {c.id: n for n in nodes for c in n.inner}
        edges[fn.name] = set()
        if (
            backend == "metal"
            and fn in exports
            and fn.ctype.startswith("RedwoodStatus")
        ):
            yield from _metal_handles(fn, funcs)
        for node in nodes:
            if node.kind == "TargetAttr":
                targets.add(fn.name)
            if node.kind == "InitListExpr" and node.ctype == "RedwoodParameterSchema":
                yield from _schema(node)
            if (
                node.kind == "VarDecl"
                and node.storageClass in {"static", "extern"}
                and (
                    not node.ctype.startswith("const ")
                    or ("*" in node.ctype and "*const" not in node.ctype)
                )
            ):
                yield f"{fn.name}: mutable static or external storage {node.name}"
            if node.referencedDecl and node.referencedDecl.kind == "FunctionDecl":
                if node.ref in funcs:
                    edges[fn.name].add(node.ref)
                elif node.ref not in common and not _external(node.ref, backend):
                    yield f"{fn.name}: unapproved external function {node.ref}"
            if node.kind == "MemberExpr" and node.name in {
                "sgemm",
                "vector_exp",
                "set_threading",
                "matmul",
                "matmul_workspace",
            }:
                blas = True
            if node.kind == "MemberExpr" and node.name in {"run", "dispatch"}:
                parent = parents[node.id]
                while parent.kind in {"ImplicitCastExpr", "ParenExpr"}:
                    parent = parents[parent.id]
                if parent.kind != "CallExpr" or parent.inner[0].base is not node:
                    yield f"{fn.name}: call {node.name} directly so its status can be checked"
            if node.kind == "CallExpr":
                callee = node.inner[0].base
                if (
                    (callee.kind == "MemberExpr" and callee.ref in {"run", "dispatch"})
                    or callee.ref == "redwood_run_blas"
                ) and not _status(node, parents):
                    yield f"{fn.name}: propagate {callee.ref} status before continuing"
    if backend == "metal":
        yield from _metal_bindings(path, funcs)
    if blas:
        yield from check_blas(funcs, tree)
    yield from _metadata(tree, funcs)
    pending = list(baseline)
    while pending:
        for callee in edges[pending.pop()] - baseline:
            baseline.add(callee)
            pending.append(callee)
    for name in sorted(targets & baseline):
        yield f"metadata or memory callback reaches target-specific {name}"


def _metal_bindings(path: Path, funcs: dict[str, _Node]) -> Iterator[str]:
    source = re.sub(r"^#include .*", "", path.read_text(), flags=re.MULTILINE)
    shader = _compile(
        ["clang", "-E", "-P", "-x", "c++", "-nostdinc", "-D__METAL_VERSION__=310", "-"],
        source.encode(),
    ).decode()
    entries: dict[str, dict[int, str]] = {}
    for name, params in re.findall(
        r"\bkernel\s+void\s+(\w+)\s*\(([^{}]*?)\)\s*\{", shader
    ):
        slots = {}
        for arg in params.split(","):
            match = re.search(r"\[\[\s*buffer\s*\((\d+)\)", arg)
            if not match:
                continue
            index = int(match[1])
            if slots and index <= max(slots):
                yield f"{name}: buffer indices must be unique and increasing"
            slots[index] = arg.strip()
        entries[name] = slots
    for literals, target in re.findall(
        r"host_name\(([^)]+)\)\]\]\s*kernel\s+decltype\((\w+)", shader
    ):
        if target in entries:
            entries[ast.literal_eval(literals)] = entries[target]
    if not entries:
        yield "missing Metal shader entry"
    for fn in funcs.values():
        nodes = list(fn.walk())
        arrays = {
            n.id: n.inner[-1]
            for n in nodes
            if n.kind == "VarDecl" and "RedwoodMetalBinding[" in n.ctype and n.inner
        }
        for call in nodes:
            if call.kind != "CallExpr" or call.inner[0].base.ref != "dispatch":
                continue
            entry = call.inner[4].base
            bindings = call.inner[5].base.referencedDecl
            if not bindings or bindings.id not in arrays:
                yield f"{fn.name}: dispatch needs a fixed array of bindings"
                continue
            values = arrays[bindings.id].inner
            for literal in entry.walk():
                if literal.kind != "StringLiteral":
                    continue
                name = str(literal.value).strip('"')
                if name not in entries:
                    yield f"missing shader {name}"
                    continue
                for i, arg in entries[name].items():
                    if i >= len(values):
                        yield f"{name}: missing binding {i}"
                        continue
                    item = values[i].base
                    if item.kind != "InitListExpr":
                        continue
                    data, size = (n.base for n in item.inner)
                    if size.kind == "IntegerLiteral" and int(str(size.value)) > 4096:
                        yield f"{name}: inline constant {i} exceeds 4096 bytes"
                    if arg.startswith("device ") and size.value != "0":
                        yield f"{name}: device binding {i} needs zero inline bytes"
                    if (
                        re.search(r"atomic_uint\s*\*\s*error\b", arg)
                        and data.value != "0"
                    ):
                        yield f"{name}: bind the error flag at {i} with NULL"


def _metadata(tree: _Node, funcs: dict[str, _Node]) -> Iterator[str]:
    fields = set()
    for fn in tree.inner:
        if fn.kind == "VarDecl" or fn.name.endswith("_parameters"):
            for n in fn.walk():
                if n.kind == "InitListExpr" and n.ctype == "RedwoodParameter":
                    fields.add(str(n.inner[0].base.value).strip('"'))
    for fn in funcs.values():
        if not fn.name.endswith("_rdl") or fn.storageClass == "static":
            continue
        body = next(n for n in fn.inner if n.kind == "CompoundStmt")
        text = body.inner[-1].inner[0].base
        if text.kind != "StringLiteral":
            yield "expected a literal embedded RDL program"
            continue
        program = ast.parse(ast.literal_eval(str(text.value)))
        for f in program.body:
            if not isinstance(f, ast.FunctionDef) or f.name != "bind":
                continue
            for stmt in f.body:
                if not isinstance(stmt, ast.Return):
                    continue
                result = stmt.value
                if isinstance(result, ast.Dict):
                    keys = {
                        k.value
                        for k in result.keys
                        if isinstance(k, ast.Constant) and isinstance(k.value, str)
                    }
                elif (
                    isinstance(result, ast.Call)
                    and isinstance(result.func, ast.Name)
                    and result.func.id == "dict"
                ):
                    keys = {k.arg for k in result.keywords if k.arg}
                else:
                    continue
                complete = (
                    isinstance(result, ast.Dict) and len(keys) == len(result.keys)
                ) or (
                    isinstance(result, ast.Call)
                    and not result.args
                    and len(keys) == len(result.keywords)
                )
                if complete:
                    for key in sorted(fields - keys):
                        yield f"bind omits parameter {key}"
                for key in sorted(keys - fields):
                    yield f"bind returns unknown parameter {key}"
