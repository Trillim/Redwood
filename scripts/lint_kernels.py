"""Check the stock kernel library's source, expanded host C and shader bindings."""

import ast
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import msgspec

_ROOT = Path(__file__).resolve().parents[1] / "redwood" / "kernels"
_KNOWN_CAPS = set(
    re.findall(
        r"^#define (REDWOOD_CAP_\w+)", (_ROOT / "common.h").read_text(), re.MULTILINE
    )
)
_LITERAL = r'"(?:[^"\\]|\\.)*"'
_COMMENTS = re.compile(rf"{_LITERAL}|'(?:[^'\\]|\\.)*'|//[^\n]*|/\*.*?\*/", re.DOTALL)
_FORBIDDEN = re.compile(
    r"\b(?:malloc|calloc|realloc|free|aligned_alloc|posix_memalign|_?alloca|__builtin_alloca\w*|"
    r"mmap|VirtualAlloc|_aligned_malloc|pthread_create|thrd_create|CreateThread|_beginthreadex?|"
    r"dlopen|dlsym|LoadLibrary\w*|GetProcAddress|__builtin_cpu_\w+|__\w*cpuid\w*|"
    r"__(?:aarch64|arm64|arm|x86_64|amd64|i[3-6]86)(?:__)?|_M_(?:X64|AMD64|IX86|ARM\w*)|"
    r"(?:__)?FP_FAST_FMA\w*|__ARM_(?:ARCH|FEATURE|NEON)\w*|__(?:FMA|F16C|AVX|AMX|SSE|SSSE)\w*__|"
    r"getauxval|elf_aux_info|sysctl|sysctlbyname|IsProcessorFeaturePresent|__get_cpuid_count|__builtin_arm_[gs]et_fpscr|fegetround|fesetround|fegetenv|fesetenv|feholdexcept|"
    r"feupdateenv|__builtin_ia32_[ls][dt]mxcsr|_mm_[gs]etcsr|_MM_[GS]ET_\w+_MODE|_controlfp\w*)\b|#\s*pragma\s+omp\b"
)
_EXPORT = re.compile(
    r"\bREDWOOD_KERNEL\s+(?:__attribute__\(\(target\(\s*\)\)\)\s+)?"
    r"(RedwoodStatus|const\s+(?:char|RedwoodParameterSchema|RedwoodCapabilities)\s*\*)"
    r"\s*(\w+)\s*\(([^()]*)\)\s*\{"
)
_COMPUTE = (
    "void*const*",
    "constvoid*const*",
    "void*",
    "constvoid*",
    "constRedwoodKernelContext*",
)
_FEATURES = {
    "avxvnni": "AVX_VNNI",
    "avx512vnni": "AVX512_VNNI",
    "avx512bf16": "AVX512_BF16",
    "amx-tile": "AMX_BF16",
    "amx-bf16": "AMX_BF16",
    "fp16fml": "FHM",
}


def _rdl(source: str, name: str) -> Iterator[str]:
    match = re.search(
        rf"{name}_rdl\(void\)\s*\{{\s*return\s*((?:{_LITERAL}\s*)+);\s*\}}", source
    )
    if not match:
        yield "return the RDL as a string literal"
        return
    try:
        body = ast.parse(ast.literal_eval(f"({match[1]})")).body
    except (SyntaxError, ValueError) as error:
        yield f"invalid embedded RDL ({error})"
        return
    names = {node.name for node in body if isinstance(node, ast.FunctionDef)}
    for node in body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "redwood.compiler.kernels.bindings"
        ):
            names.update(alias.asname or alias.name for alias in node.names)
        if isinstance(node, ast.FunctionDef) and node.name in {"bind", "pattern"}:
            if not isinstance(node.body[-1], ast.Return):
                yield f"end {node.name} with a return"
            if node.name == "bind" and (
                len(node.args.args) != 1 or node.args.vararg or node.args.kwarg
            ):
                yield "bind takes one context"
            result = node.body[-1]
            if isinstance(result, ast.Return) and (
                result.value is None
                or isinstance(result.value, (ast.List, ast.Constant))
                or (node.name == "pattern" and isinstance(result.value, ast.Dict))
                or (node.name == "bind" and isinstance(result.value, ast.Tuple))
            ):
                yield f"invalid {node.name} return form"
    for missing in sorted({"pattern", "bind"} - names):
        yield f"missing RDL {missing}"


def _compute(code: str, name: str, body: str) -> Iterator[str]:
    if name.startswith("redwood_metal_"):
        if re.search(
            r"\b(?:memcpy|memset|memmove|redwood_load|redwood_store)\s*\([^;]*\b(?:inputs|outputs|scratch)\b"
            r"|\b(?:inputs|outputs)\s*\[[^\]]+\]\s*\["
            r"|\b(?:inputs|outputs|scratch)\s*(?:\[[^\]]+\])?\s*\)\s*\[",
            body,
        ):
            yield "do not access Metal buffer contents on the host"
        return
    # A poll in a worker does not cover early exits from the entry point.
    before, _, result = body.partition("return")
    if (
        not re.search(r"\bis_cancelled\s*\(", code)
        or not re.search(
            r"\bif\s*\(\s*(?:\w+\s*->\s*is_cancelled|cancelled)\s*\([^;]*?\)\s*\)\s*\{?\s*$",
            before,
        )
        or not re.match(r"\s+REDWOOD_CANCELLED\s*;", result)
    ):
        yield "the first CPU return must propagate cancellation"


def _exports(code: str, name: str) -> Iterator[str]:
    expected = {
        name: "RedwoodStatus",
        f"{name}_rdl": "constchar*",
        f"{name}_parameters": "constRedwoodParameterSchema*",
        f"{name}_capabilities": "constRedwoodCapabilities*",
    }
    if len(re.findall(r"\bREDWOOD_KERNEL\b", code)) != 4:
        yield "expected exactly four REDWOOD_KERNEL definitions"
    for match in _EXPORT.finditer(code):
        result, symbol, arguments = match.groups()
        if re.sub(r"\s", "", result) != expected.pop(symbol, None):
            yield f"unexpected export or return type for {symbol}"
        if symbol == name:
            yield from _compute(code, name, code[match.end() :].partition("\n}")[0])
            types = tuple(
                re.sub(r"\s", "", re.sub(r"\w+\s*$", "", arg))
                for arg in arguments.split(",")
            )
            if types != _COMPUTE:
                yield f"invalid compute signature for {name}"
        elif arguments.strip() != "void":
            yield f"{symbol} must take (void)"
    for symbol in expected:
        yield f"missing export {symbol}"


# The NEON fallback for older assemblers emits arithmetic instructions by encoding.
_NEON_INSTRUCTIONS = {
    "0x4e809400": "DOTPROD",
    "0x4e80a400": "I8MM",
    "0x4e20ec00": "FHM",
    "0x6e20cc00": "FHM",
    "0x4e79d800": "FP16",
    "0x6e40fc00": "BF16",
    "0x2ec0fc00": "BF16",
    "0x6ec0fc00": "BF16",
    "0xea16800": "BF16",
}


def _assembly(host: str, code: str, backend: str, caps: set[str]) -> Iterator[str]:
    count = len(re.findall(r"\b(?:asm|__asm__?)\b", code))
    if not count:
        return
    statements = re.findall(
        rf"\b__asm__\s*(?:volatile\s*)?\(\s*((?:{_LITERAL}\s*)+)(?=[:)])", host
    )
    if backend != "neon" or len(statements) != count:
        yield "use only reviewed NEON assembly with literal instructions"
        return
    for statement in statements:
        text = ast.literal_eval(f"({statement})")
        if text == "cmtst %0.16b, %1.16b, %2.16b" or re.fullmatch(
            r"\.arch armv8\.6-a\+(?:bf16(?:\+fp16fml)?|dotprod\+i8mm)|\.arch_extension (?:dotprod|fp16fml)",
            text,
        ):
            continue
        if re.fullmatch(r"\.irp reg,[\d,]+\n\.set \w+_v\\reg,\\reg\n\.endr\n", text):
            continue
        match = re.fullmatch(
            r"\.inst (0x[0-9a-f]+) \| (\w+_)%0 \| \(\2%1 << 5\)(?: \| \(\2%2 << 16\))?",
            text,
        )
        if not match or match[1] not in _NEON_INSTRUCTIONS:
            yield "unreviewed inline assembly"
            continue
        cap = "REDWOOD_CAP_NEON_" + _NEON_INSTRUCTIONS[match[1]]
        if cap not in caps:
            yield f"assembly instruction {match[1]} requires {cap}"


def _blas(code: str, caps: set[str]) -> Iterator[str]:
    calls = bool(re.search(r"\bredwood_(?:run_)?blas\s*\(", code))
    if calls != bool(
        caps.intersection({"REDWOOD_CAP_PLATFORM_BLAS", "REDWOOD_CAP_ACCELERATE"})
    ):
        yield "BLAS use and declared library capability disagree"
    for name in (
        "get_threading",
        "set_threading",
        "vector_exp",
        "matmul",
        "matmul_workspace",
    ):
        if re.search(rf"->\s*{name}\s*\(", code) and not re.search(
            rf"->\s*{name}\b(?!\s*\()", code
        ):
            yield f"check optional BLAS callback {name} before use"


def _capabilities(
    backend: str, name: str, source: str, host: str, code: str
) -> Iterator[str]:
    before, _, rest = code.partition(f"{name}_capabilities")
    caps, _, after = rest.partition("\n}")
    if "REDWOOD_CAP_" in before or "REDWOOD_CAP_" in after:
        yield "use capability bits only in the capabilities export"
    if not re.search(r"\bREDWOOD_KERNEL_ABI_VERSION\s*,", caps):
        yield "missing kernel ABI version"
    required = set[str]()
    for target in re.findall(r'\btarget\s*\(\s*"([^"]+)"', host):
        for feature in target.split(","):
            key = feature.strip().lstrip("+")
            required.add(
                f"REDWOOD_CAP_{backend.upper()}_{_FEATURES.get(key, key.upper())}"
            )
    if re.search(
        r"\b(?:(?:__builtin_)?fma[fl]?|_mm\d*_(?:mask\w*_)?fn?m(?:add|sub)\w*)\b",
        code,
    ):
        if backend == "scalar":
            yield "use separate multiplication and addition in scalar kernels"
        if backend == "x86" and "REDWOOD_CAP_X86_FMA" not in required:
            yield "target fma on x86 compute functions that use FMA"
            required.add("REDWOOD_CAP_X86_FMA")
    targets = re.findall(r"#define\s+(\w+)\s+__attribute__\(\(target\(", host)
    for signature in re.findall(
        r"^[^;{}\n]*\b(?:\w+_(?:capabilities|parameters|rdl)|requirements|can_alias)\s*\([^;{}]*\)\s*\{",
        host,
        re.MULTILINE,
    ):
        if "target(" in signature or set(targets).intersection(signature.split()):
            yield "keep metadata and memory callbacks on the baseline architecture"
    if backend == "neon":
        required.add("REDWOOD_CAP_NEON")
    if backend == "metal":
        required.add("REDWOOD_CAP_METAL")
        if re.search(r"\bbfloat(?:[234](?:x[234])?)?\b", source):
            required.add("REDWOOD_CAP_METAL_BF16")
        if (
            f"REDWOOD_METAL_LIBRARY({name})" not in code
            or "REDWOOD_METAL_DISPATCH(" not in code
        ):
            yield "declare the matching Metal library and dispatch through REDWOOD_METAL_DISPATCH"
        if "#if defined(__METAL_VERSION__)" not in source or "#else" not in source:
            yield "missing Metal shader guard"
    if backend == "scalar" and re.search(
        r"\b(?:_mm\w*_|__m(?:128|256|512)|v\w+q?_[fsu]\d+\s*\(|arm_neon\.h|immintrin\.h)",
        code,
    ):
        yield "explicit SIMD in scalar kernel"
    declared = set(re.findall(r"\bREDWOOD_CAP_\w+", caps))
    yield from _assembly(host, code, backend, declared)
    yield from _blas(code, declared)
    for cap in sorted(declared):
        if cap not in _KNOWN_CAPS or (
            cap.startswith(("REDWOOD_CAP_NEON", "REDWOOD_CAP_X86", "REDWOOD_CAP_METAL"))
            and not cap.startswith(f"REDWOOD_CAP_{backend.upper()}")
        ):
            yield f"invalid {backend} capability {cap}"
    for cap in sorted(required - declared):
        yield f"missing {cap}"


def _check(path: Path, symbols: set[str]) -> Iterator[str]:
    backend = path.parent.name
    source = _COMMENTS.sub(
        lambda m: " " if m[0].startswith("/") else m[0],
        path.read_text().replace("\\\n", ""),
    )
    includes = re.findall(r"^\s*#\s*include\s*(.+)", source, re.MULTILINE)
    local = [
        s.strip()
        for s in includes
        if not re.fullmatch(r"<[\w./-]+>\s*", s) or ".." in s
    ]
    if local != ['"common.h"']:
        yield 'include only "common.h" and system headers'
    if re.search(
        r"^\s*#\s*(?:define|undef)\s+REDWOOD_(?:KERNEL|METAL|CAP)", source, re.MULTILINE
    ):
        yield "do not redefine common.h exports, dispatch or capabilities"
    if re.search(
        r'^\s*#\s*(?:include_next|import|embed)\b|\b_Pragma\b(?!\("clang loop unroll\(full\)"\))|#\s*pragma\s+.*diagnostic\s+ignored(?!\s+"-Woverlength-strings")',
        source,
        re.MULTILINE,
    ):
        yield "unsupported preprocessor directive or diagnostic suppression"
    # C and Metal share a file. Inspect C functions without parsing the shader as C.
    host = re.sub(
        r"#if defined\(__METAL_VERSION__\).*?#else", "", source, flags=re.DOTALL
    )
    code = re.sub(_LITERAL, " ", host)
    match = re.search(r"\b(redwood_\w+)_rdl\s*\(", code)
    if not match or not match[1].startswith(f"redwood_{backend}_"):
        yield f"expected a redwood_{backend}_ kernel with an RDL export"
        return
    name = match[1]
    if name in symbols:
        yield f"duplicate kernel symbol {name}"
    symbols.add(name)
    yield from _exports(code, name)
    yield from _rdl(host, name)
    for helper in re.finditer(
        r"^[ \t]*((?:\w+[ \t*]+)+)(\w+)\s*\([^(){};]*\)\s*\{",
        code,
        re.MULTILINE,
    ):
        if not re.search(r"\b(?:static|REDWOOD_KERNEL|else|return)\b", helper[1]):
            yield f"helper {helper[2]} must be static"
    for identifier in sorted(set(_FORBIDDEN.findall(re.sub(_LITERAL, " ", source)))):
        yield f"forbidden kernel facility {identifier}"
    if re.search(r"\b(?:fpcr|fpscr|mxcsr|ldmxcsr|stmxcsr)\b", host, re.IGNORECASE):
        yield "do not access floating-point control registers"
    for call in re.finditer(
        r"\b(?:(?:\w+\s*->\s*)+run|redwood_run_blas|REDWOOD_METAL_DISPATCH)\s*\(", code
    ):
        prefix = code[: call.start()].rstrip()
        if not prefix.endswith(("return", "=", "?", ":")):
            yield f"discarded status from {call[0].rstrip(' (')}"
    yield from _capabilities(backend, name, source, host, code)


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
                f"portable: {msg}"
                for msg in _check_blas(_functions(portable), portable)
            )
        return sorted(issues)
    except (ValueError, msgspec.DecodeError) as error:
        return [str(error)]


def _check_hosts(paths: list[Path]) -> Iterator[tuple[Path, str]]:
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
        yield from _check_blas(funcs, tree)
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


def _call(node: _Node) -> str:
    return node.inner[0].base.ref if node.kind == "CallExpr" else ""


def _expr(node: _Node) -> str:
    """Compact spelling of the operators used by stock threading guards."""
    n = node.base
    if n.kind == "CallExpr":
        return f"{_call(n)}({','.join(_expr(a) for a in n.inner[1:])})"
    if n.kind == "BinaryOperator":
        return f"({_expr(n.inner[0])}{n.opcode}{_expr(n.inner[1])})"
    if n.kind == "UnaryOperator":
        return n.opcode + _expr(n.inner[0])
    if n.kind == "ConditionalOperator":
        a, b, c = n.inner
        return f"{_expr(a)}?{_expr(b)}:{_expr(c)}"
    return n.ref or str(n.value)


def _body(fn: _Node) -> tuple[_Node, ...]:
    return next(n.inner for n in fn.inner if n.kind == "CompoundStmt")


def _previous(stmt: _Node) -> str:
    if stmt.kind != "DeclStmt" or len(stmt.inner) != 1:
        return ""
    var = stmt.inner[0]
    if var.name != "previous" or not var.inner:
        return ""
    return _expr(var.inner[0])


def _restores(stmt: _Node, condition: str) -> bool:
    if stmt.kind == "LabelStmt":
        stmt = stmt.inner[0]
    if (
        stmt.kind != "IfStmt"
        or len(stmt.inner) != 2
        or _expr(stmt.inner[0]) != condition
    ):
        return False
    body = stmt.inner[1]
    return (
        body.kind == "CompoundStmt"
        and len(body.inner) == 1
        and _expr(body.inner[0]) == "set_threading(previous)"
    )


def _guarded(fn: _Node) -> set[str]:
    """Only accept a single-entry region whose only exit runs the restore."""
    body = _body(fn)
    for i, stmt in enumerate(body[:-3]):
        previous = _previous(stmt)
        if not previous:
            continue
        guard = body[i + 1]
        if (
            guard.kind != "IfStmt"
            or len(guard.inner) != 2
            or body[-1].kind != "ReturnStmt"
        ):
            continue
        test, fail = guard.inner
        if fail.kind != "CompoundStmt" or not fail.inner:
            continue
        region = body[i + 2 : -2]
        if (
            previous == "get_threading()"
            and _expr(test) == "((previous!=1)&&(set_threading(1)!=0))"
        ):
            if fail.inner[-1].kind != "ReturnStmt" or not _restores(
                body[-2], "(previous!=1)"
            ):
                continue
        elif (
            previous == "(get_threading&&set_threading)?get_threading():1"
            and _expr(test) == "(previous!=1)"
        ):
            if (
                len(fail.inner) != 1
                or _expr(fail.inner[0]) != "(enabled=(set_threading(1)==0))"
                or not _restores(body[-2], "(enabled&&(previous!=1))")
            ):
                continue
            # A missing threading API is only safe via redwood_run_blas.
            if (
                not region
                or region[0].kind != "IfStmt"
                or _expr(region[0].inner[0]) != "(packed&&!enabled)"
            ):
                continue
            region = region[1:]
            if any(
                n.kind in {"ReturnStmt", "GotoStmt", "IndirectGotoStmt"}
                or (n.opcode == "=" and n.inner[0].ref in {"previous", "enabled"})
                for s in region
                for n in s.walk()
            ):
                continue
            return {
                n.inner[1].base.id
                for s in region
                for n in s.walk()
                if n.kind == "ConditionalOperator" and _expr(n.inner[0]) == "enabled"
            }
        else:
            continue
        contents = [n for s in region for n in s.walk()]
        if any(
            n.kind in {"ReturnStmt", "IndirectGotoStmt"} or n.ref == "previous"
            for n in contents
        ):
            continue
        if any(
            n.kind == "GotoStmt"
            and (not body[-2].declId or n.targetLabelDeclId != body[-2].declId)
            for n in contents
        ):
            continue
        return {n.id for n in contents}
    return set()


def _serial_scope(fn: _Node) -> set[str]:
    # Some kernels also force single-thread mode for a one-worker request.
    for block in fn.walk():
        if (
            block.kind != "CompoundStmt"
            or len(block.inner) < 2
            or _previous(block.inner[0]) != "get_threading()"
        ):
            continue
        branch = block.inner[1]
        if (
            branch.kind != "IfStmt"
            or _expr(branch.inner[0]) != "((previous==1)||(set_threading(1)==0))"
        ):
            continue
        body = branch.inner[1].inner
        if (
            len(body) == 3
            and body[0].kind == "DeclStmt"
            and _restores(body[1], "(previous!=1)")
            and body[2].kind == "ReturnStmt"
        ):
            return {n.id for n in body[0].walk()}
    return set()


def _limited(fn: _Node) -> bool:
    """Accept the stock decimal parser with a fail-closed pool bound."""

    def rejects(stmt: _Node, condition: str) -> bool:
        return (
            stmt.kind == "IfStmt"
            and len(stmt.inner) == 2
            and _expr(stmt.inner[0]) == condition
            and len(stmt.inner[1].inner) == 1
            and stmt.inner[1].inner[0].kind == "ReturnStmt"
            and _expr(stmt.inner[1].inner[0].inner[0]) == "0"
        )

    def initialized(stmt: _Node, name: str, value: str) -> bool:
        return (
            stmt.kind == "DeclStmt"
            and len(stmt.inner) == 1
            and stmt.inner[0].name == name
            and len(stmt.inner[0].inner) == 1
            and _expr(stmt.inner[0].inner[0]) == value
        )

    body = _body(fn)
    minimum = "4"
    invalid = "(((limit==0)||(workers<4))||(workers>32))"
    if len(body) == 7:
        minimum = "Q5_SHARED_MIN_THREADS"
        invalid = "(limit==0)"
        if not initialized(body[0], "workers", "worker_count") or not rejects(
            body[1],
            "((workers<Q5_SHARED_MIN_THREADS)||(workers>Q5_SHARED_MAX_WORKERS))",
        ):
            return False
        body = body[2:]
    if len(body) != 5:
        return False
    limit, guard, threads, loop, result = body
    return (
        initialized(limit, "limit", 'getenv("VECLIB_MAXIMUM_THREADS")')
        and rejects(guard, invalid)
        and initialized(threads, "threads", "0")
        and loop.kind == "ForStmt"
        and not loop.inner[0].kind
        and _expr(loop.inner[2]) == "(*limit!=0)"
        and _expr(loop.inner[3]) == "++limit"
        and len(loop.inner[4].inner) == 3
        and rejects(loop.inner[4].inner[0], "((*limit<48)||(*limit>57))")
        and _expr(loop.inner[4].inner[1]) == "(threads=((threads*10)+(*limit-48)))"
        and rejects(loop.inner[4].inner[2], "(threads>workers)")
        and result.kind == "ReturnStmt"
        and _expr(result.inner[0]) == f"(threads>={minimum})"
    )


def _rejects_excess(test: _Node, limits: set[str]) -> bool:
    test = test.base
    if test.opcode == "||":
        return any(_rejects_excess(term, limits) for term in test.inner)
    if test.kind == "ConditionalOperator" and test.inner[0].base.ref == "compact":
        # The compact arm uses BNNS with an explicit n_threads budget.
        return _rejects_excess(test.inner[2], limits)
    if test.opcode != "!":
        return False
    call = test.inner[0].base
    return _call(call) in limits and _expr(call.inner[1]) in {"worker_count", "workers"}


def _budgeted(
    fn: _Node,
    site: _Node,
    limits: set[str],
    callers: dict[str, list[tuple[str, _Node]]],
    funcs: dict[str, _Node],
) -> bool:
    """Require a rejecting guard before dispatch or a checked opt-in flag."""
    for stmt in _body(fn):
        if any(n is site for n in stmt.walk()):
            break
        if stmt.kind == "IfStmt" and _rejects_excess(stmt.inner[0], limits):
            reject = stmt.inner[1]
            if (
                reject.kind == "CompoundStmt"
                and reject.inner
                and reject.inner[-1].kind == "ReturnStmt"
            ):
                return True

    def checked(owner: _Node, reference: _Node) -> bool:
        if not reference.referencedDecl:
            return False
        var = next(
            (v for v in owner.walk() if v.id == reference.referencedDecl.id), None
        )
        if (
            not var
            or var.kind != "VarDecl"
            or not var.inner
            or var.ctype != "const bool"
        ):
            return False
        rhs = var.inner[0].base
        while rhs.opcode == "&&":
            rhs = rhs.inner[1].base
        return _call(rhs) in limits and _expr(rhs.inner[1]) == "pool"

    for branch in fn.walk():
        if branch.kind != "IfStmt" or not any(
            n is site for n in branch.inner[1].walk()
        ):
            continue
        flag = branch.inner[0].base
        if checked(fn, flag):
            return True
        if not flag.referencedDecl or flag.referencedDecl.kind != "ParmVarDecl":
            continue
        arg = next(
            i for i, p in enumerate(fn.inner, 1) if p.id == flag.referencedDecl.id
        )
        return bool(callers[fn.name]) and all(
            _call(call) == fn.name and checked(funcs[caller], call.inner[arg].base)
            for caller, call in callers[fn.name]
        )
    return False


def _parked(fn: _Node) -> set[str]:
    # Collective calls reserve the entire pool. Only tile zero can pass the wait.
    body = _body(fn)
    for i, stmt in enumerate(body):
        if (
            stmt.kind != "IfStmt"
            or _expr(stmt.inner[0]) != "(tile!=0)"
            or len(stmt.inner) != 2
        ):
            continue
        wait = stmt.inner[1].inner
        if (
            len(wait) != 3
            or wait[0].kind != "WhileStmt"
            or _expr(wait[0].inner[0]) != "!done"
            or wait[2].kind != "ReturnStmt"
        ):
            continue
        if (
            len(wait[0].inner[1].inner) != 1
            or _call(wait[0].inner[1].inner[0]) != "pthread_cond_wait"
        ):
            continue
        if not any(
            _call(n) == "pthread_cond_timedwait_relative_np"
            for s in body[:i]
            for n in s.walk()
        ):
            continue
        if not any(
            n.kind == "WhileStmt"
            and _expr(n.inner[0])
            in {"(!declined&&(arrived<workers))", "(!declined&&(arrived<expected))"}
            for n in body[:i]
        ):
            continue
        if not any(
            s.kind == "IfStmt"
            and _expr(s.inner[0]) == "declined"
            and s.inner[1].inner[-1].kind == "ReturnStmt"
            for s in body[:i]
        ):
            continue
        if (
            i + 3 < len(body)
            and _call(body[i + 1]) == "pthread_mutex_unlock"
            and _call(body[i + 3]) == "pthread_mutex_lock"
        ):
            return {n.id for n in body[i + 2].walk()}
    return set()


def _ancestors(node: _Node, parents: dict[str, _Node]) -> Iterator[tuple[_Node, _Node]]:
    while node.id in parents:
        parent = parents[node.id]
        yield parent, node
        node = parent


def _condition(node: _Node, parents: dict[str, _Node]) -> str:
    for parent, child in _ancestors(node, parents):
        if parent.kind == "IfStmt" and parent.inner[1] is child:
            term = parent.inner[0].base
            while term.opcode == "&&":
                term = term.inner[0].base
            if term.kind == "MemberExpr" or term.opcode == "!":
                attr = term.inner[0].base if term.opcode == "!" else term
                if attr.kind == "MemberExpr":
                    return term.opcode + attr.referencedMemberDecl
            if _expr(term) == "(worker_count==1)":
                return "single"
    return ""


def _exclusive(
    fn: _Node, dispatch: _Node, condition: str, fields: dict[str, int]
) -> bool:
    """Prove that the raw dispatch selects the non-BLAS side of a mixed worker."""
    if (
        not condition
        or _call(dispatch) != "run"
        or len(dispatch.inner) != 5
        or dispatch.inner[4].base.opcode != "&"
    ):
        return False
    data = dispatch.inner[4].base.inner[0].base.referencedDecl
    if not data:
        return False
    nodes = list(fn.walk())
    init = next((n.inner[0] for n in nodes if n.id == data.id and n.inner), None)
    field = condition.removeprefix("!")
    if (
        not init
        or init.kind != "InitListExpr"
        or field not in fields
        or fields[field] >= len(init.inner)
    ):
        return False
    value = init.inner[fields[field]].base
    changes = [
        n
        for n in nodes
        if n.opcode == "=" and n.inner[0].base.referencedMemberDecl == field
    ]
    if condition.startswith("!"):
        if changes or not value.referencedDecl:
            return False
        return any(
            n.kind == "IfStmt"
            and n.inner[0].base.referencedDecl == value.referencedDecl
            and any(s is dispatch for s in n.inner[1].walk())
            for n in nodes
        )
    if value.value != "0" or len(changes) != 1:
        return False
    # The pointer starts null. Its sole assignment is in the branch returning
    # through redwood_run_blas, before the unconditional pool fallback.
    body = _body(fn)
    if not any(n is dispatch for n in body[-1].walk()):
        return False
    for branch in body[:-1]:
        if branch.kind != "IfStmt" or branch.inner[1].kind != "CompoundStmt":
            continue
        block = branch.inner[1].inner
        if (
            not block
            or block[-1].kind != "ReturnStmt"
            or not any(n is changes[0] for n in branch.inner[1].walk())
        ):
            continue
        call = block[-1].inner[0].base
        return (
            _call(call) == "redwood_run_blas"
            and call.inner[3].base.ref == dispatch.inner[3].base.ref
        )
    return False


def _bnns(
    nodes: list[_Node], name: str, teams: set[str], parents: dict[str, _Node]
) -> Iterator[str]:
    # BNNS chooses its own team, independently of the BLAS threading mode.
    callbacks = set[str]()
    for n in nodes:
        if n.kind != "MemberExpr" or n.name not in {"matmul", "matmul_workspace"}:
            continue
        for owner, _ in _ancestors(n, parents):
            if owner.kind in {"CStyleCastExpr", "ImplicitCastExpr", "ParenExpr"}:
                continue
            if owner.kind == "VarDecl":
                callbacks.add(owner.id)
            elif (
                owner.opcode not in {"!", "&&", "||", "==", "!="}
                and owner.kind != "IfStmt"
            ):
                yield f"{name}: bind BNNS callbacks locally before use"
            break
    options = [
        n
        for n in nodes
        if n.kind == "VarDecl"
        and n.ctype.removeprefix("const ") == "BNNSFilterParameters"
    ]
    if not options:
        if callbacks:
            yield f"{name}: BNNS requires explicit bounded thread options"
        return
    if (
        len(options) != 1
        or not options[0].inner
        or options[0].inner[0].kind != "InitListExpr"
    ):
        yield f"{name}: initialize BNNS options locally"
        return
    threads = options[0].inner[0].inner[1].base
    if _expr(threads) != "1":
        teams.add(name)
    if threads.ref == "threads":
        var = next(
            (n for n in nodes if n.kind == "VarDecl" and n.name == "threads"), None
        )
        if (
            not var
            or not var.inner
            or _expr(var.inner[0]) not in {"worker_count", "(lanes==1)?worker_count:1"}
        ):
            yield f"{name}: BNNS thread count must respect the pool budget"
        for n in nodes:
            if (
                n.opcode in {"++", "--", "&"} or n.kind == "CompoundAssignOperator"
            ) and n.inner[0].base.ref == "threads":
                yield f"{name}: do not modify or alias the BNNS thread count"
            if (
                n.opcode == "="
                and n.inner[0].base.ref == "threads"
                and not any(
                    s.kind == "IfStmt"
                    and _expr(s.inner[0]) == "(threads>10)"
                    and _expr(n.inner[1]) == "10"
                    and any(c is n for c in s.inner[1].walk())
                    for s in nodes
                )
            ):
                yield f"{name}: do not increase the BNNS thread count"
    elif _expr(threads) not in {"1", "worker_count"}:
        yield f"{name}: bound BNNS threads by the pool size"
    for n in nodes:
        if n.opcode == "=" and n.inner[0].base.ref == options[0].name:
            yield f"{name}: do not replace the BNNS options"
        if n.kind == "MemberExpr" and n.ref == "n_threads":
            yield f"{name}: do not override BNNS threading after initialization"
        if n.referencedDecl and n.referencedDecl.id in callbacks:
            call = next(
                (
                    a
                    for a, _ in _ancestors(n, parents)
                    if a.kind not in {"ImplicitCastExpr", "ParenExpr"}
                ),
                None,
            )
            if not call or call.kind != "CallExpr" or call.inner[0].base is not n:
                yield f"{name}: call the checked BNNS binding directly"
                continue
            arg = call.inner[-1].base
            if (
                arg.opcode != "&"
                or not arg.inner[0].base.referencedDecl
                or arg.inner[0].base.referencedDecl.id != options[0].id
            ):
                yield f"{name}: pass the checked BNNS thread budget"


def _check_blas(funcs: dict[str, _Node], tree: _Node) -> Iterator[str]:
    # Walk backwards from every BLAS operation. A helper inherits its callee's
    # threading requirement until the call crosses a checked dispatch boundary.
    fields = {
        field.id: i
        for record in tree.inner
        if record.kind == "RecordDecl"
        for i, field in enumerate(record.inner)
        if field.kind == "FieldDecl"
    }
    conditions: dict[str, str] = {}
    callers: dict[str, list[tuple[str, _Node]]] = defaultdict(list)
    pending: list[tuple[str, _Node]] = []
    guarded: dict[str, set[str]] = {}
    parked: dict[str, set[str]] = {}
    teams = set[str]()
    conditional = set[str]()
    fallback = set[str]()
    launches = set[str]()
    pools = set[str]()
    trusted: dict[str, list[_Node]] = defaultdict(list)
    for name, fn in funcs.items():
        nodes = list(fn.walk())
        calls = [(n, n.inner[0].base) for n in nodes if n.kind == "CallExpr"]
        if any(
            target.kind == "MemberExpr" and target.ref == "run" for _, target in calls
        ):
            pools.add(name)
        if any(target.ref == "redwood_run_blas" for _, target in calls):
            launches.add(name)
        parents = {c.id: n for n in nodes for c in n.inner}
        yield from _bnns(nodes, name, teams, parents)
        setters = [n for n, target in calls if target.ref == "set_threading"]
        if setters:
            if any(
                _previous(s) == "(get_threading&&set_threading)?get_threading():1"
                for s in _body(fn)
            ):
                conditional.add(name)
            scope = _guarded(fn) or _serial_scope(fn)
            if len(setters) != 2 or not scope:
                yield f"{name}: use redwood_run_blas or guard single-thread entry and restore on every exit"
            else:
                guarded[name] = scope
        if any(target.ref == "pthread_cond_wait" for _, target in calls):
            parked[name] = _parked(fn)
        for n in nodes:
            if n.kind == "MemberExpr" and n.name in {
                "sgemm",
                "set_threading",
                "vector_exp",
                "get_threading",
            }:
                parent = parents[n.id]
                while parent.kind in {"ImplicitCastExpr", "ParenExpr"}:
                    parent = parents[parent.id]
                direct = parent.kind == "CallExpr" and parent.inner[0].base is n
                probe = (
                    parent.opcode in {"!", "&&", "||", "==", "!="}
                    or parent.kind == "IfStmt"
                )
                if not direct and not probe:
                    yield f"{name}: do not alias BLAS callback {n.name}"
            if (
                not n.referencedDecl
                or n.referencedDecl.kind != "FunctionDecl"
                or n.ref not in funcs
            ):
                continue
            parent = parents[n.id]
            while parent.kind in {"ImplicitCastExpr", "ParenExpr"}:
                parent = parents[parent.id]
            if (
                _call(parent) == "run"
                and len(parent.inner) == 5
                and parent.inner[3].base is n
            ):
                branch = parents[parent.id]
                if (
                    branch.kind == "ConditionalOperator"
                    and branch.inner[1].base is parent
                ):
                    flag, _, other = branch.inner
                    binding = flag.base.referencedDecl
                    if (
                        binding
                        and _call(other.base) == "redwood_run_blas"
                        and other.base.inner[3].base.ref == n.ref
                        and any(
                            v.id == binding.id
                            and v.inner
                            and _expr(v.inner[0]) == "(get_threading&&set_threading)"
                            for v in nodes
                        )
                    ):
                        fallback.add(parent.id)
            if _call(parent) == "redwood_run_blas" and parent.inner[3].base is n:
                trusted[n.ref].append(parent)
                continue
            callers[n.ref].append((name, parent))
            if _call(parent) == n.ref:
                conditions[parent.id] = _condition(parent, parents)
        for call, target in calls:
            if target.kind == "MemberExpr" and target.ref in {"sgemm", "vector_exp"}:
                pending.append((name, call))
                conditions[call.id] = _condition(call, parents)
    for node in tree.inner:
        if node.kind == "VarDecl":
            for ref in node.walk():
                if ref.referencedDecl and ref.ref in funcs:
                    callers[ref.ref].append((node.name, ref))
    for name in conditional:
        if any(site.id not in fallback for _, site in callers[name]):
            yield f"{name}: missing threading controls must fall back to redwood_run_blas"
    limits = (
        {
            name
            for name, fn in funcs.items()
            if fn.ctype.startswith("bool ") and _limited(fn)
        }
        if parked
        else set()
    )
    for name, region in parked.items():
        if not region:
            yield f"{name}: only one leader may call BLAS while the other workers wait"
        for caller, ref in callers[name]:
            if (
                _call(ref) != "run"
                or len(ref.inner) != 5
                or _expr(ref.inner[2]) != "worker_count"
                or ref.inner[3].base.ref != name
            ):
                yield f"{caller}: a shared BLAS dispatch must reserve the entire pool"
            if not callers[caller] or not all(
                _call(site) == caller
                and _budgeted(funcs[parent], site, limits, callers, funcs)
                for parent, site in callers[caller]
            ):
                yield f"{name}: bound VECLIB_MAXIMUM_THREADS by the pool size"
        if not callers[name] or trusted[name]:
            yield f"{name}: dispatch collective BLAS directly to a reserved pool"
    visited = set()
    work = [(name, site, "") for name, site in pending]
    while work:
        name, site, condition = work.pop()
        if site.id in guarded.get(name, ()) or site.id in parked.get(name, ()):
            continue
        condition = condition or conditions.get(site.id, "")
        if (name, condition) in visited:
            continue
        visited.add((name, condition))
        if (
            not callers[name]
            and not trusted[name]
            or funcs[name].storageClass != "static"
        ) and condition != "single":
            yield f"{name}: unprotected BLAS call"
        for caller, ref in callers[name]:
            if _call(ref) == name:
                work.append((caller, ref, condition))
            elif caller not in funcs or not _exclusive(
                funcs[caller], ref, condition, fields
            ):
                yield f"{caller}: {name} can call BLAS, dispatch it through redwood_run_blas"
    # A pool task must never start another team, even via an intermediate helper.
    checked = set()
    queue = [(n, n in launches or n in teams) for n in launches | teams | pools]
    while queue:
        name, nested = queue.pop()
        if (name, nested) in checked:
            continue
        checked.add((name, nested))
        for dispatch in trusted[name]:
            if (
                name not in teams
                or _expr(dispatch.inner[2]) != "lanes"
                or not any(
                    n.kind == "VarDecl"
                    and n.name == "threads"
                    and n.inner
                    and _expr(n.inner[0]) == "(lanes==1)?worker_count:1"
                    for n in funcs[name].walk()
                )
            ):
                yield f"{name}: nested BLAS team or thread pool"
        for caller, ref in callers[name]:
            if ref.id in parked.get(caller, ()):
                continue
            if _call(ref) == name:
                queue.append((caller, nested))
            elif nested:
                yield f"{caller}: {name} could launch a second team inside a worker"


def main() -> None:
    failed = False
    symbols = set[str]()
    backends = {"neon", "scalar", "x86", "metal"}
    paths = sorted(_ROOT.rglob("*.c"))
    if {path.parent for path in paths} != {_ROOT / name for name in backends}:
        raise SystemExit("expected stock .c kernels in each backend directory")
    for path in _ROOT.rglob("*"):
        if path.is_symlink() or (
            path.is_file()
            and path != _ROOT / "common.h"
            and path.suffix.lower()
            in {".h", ".cc", ".cpp", ".cxx", ".metal", ".inc", ".s", ".m", ".mm"}
        ):
            raise SystemExit(f"keep stock kernels self-contained in .c files: {path}")
    for path in paths:
        for message in _check(path, symbols):
            print(f"{path.relative_to(_ROOT.parents[1])}: {message}", file=sys.stderr)
            failed = True
    if failed:
        raise SystemExit(1)
    try:
        for path, message in _check_hosts(paths):
            print(f"{path.relative_to(_ROOT.parents[1])}: {message}", file=sys.stderr)
            failed = True
    except (OSError, ValueError) as error:
        raise SystemExit(f"Clang kernel analysis failed: {error}") from error
    if failed:
        raise SystemExit(1)
    print(f"Checked {len(paths)} stock kernels")


if __name__ == "__main__":
    main()
