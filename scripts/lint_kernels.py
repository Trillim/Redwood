"""Check the source conventions of the stock kernel library on any host."""

import ast
import re
import sys
from collections.abc import Iterator
from pathlib import Path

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
    r"getauxval|sysctlbyname|IsProcessorFeaturePresent|__get_cpuid_count|__builtin_arm_[gs]et_fpscr|fegetround|fesetround|fegetenv|fesetenv|feholdexcept|"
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


def _capabilities(
    backend: str, name: str, source: str, host: str, code: str
) -> Iterator[str]:
    caps = code.partition(f"{name}_capabilities")[2].partition("\n}")[0]
    if not re.search(r"\bREDWOOD_KERNEL_ABI_VERSION\s*,", caps):
        yield "missing kernel ABI version"
    required = set[str]()
    for target in re.findall(r'\btarget\s*\(\s*"([^"]+)"', host):
        for feature in target.split(","):
            key = feature.strip().lstrip("+")
            required.add(
                f"REDWOOD_CAP_{backend.upper()}_{_FEATURES.get(key, key.upper())}"
            )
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
    for cap in sorted(declared):
        if cap not in _KNOWN_CAPS or (
            cap.startswith(("REDWOOD_CAP_NEON", "REDWOOD_CAP_X86", "REDWOOD_CAP_METAL"))
            and not cap.startswith(f"REDWOOD_CAP_{backend.upper()}")
        ):
            yield f"invalid {backend} capability {cap}"
    for cap in sorted(required - declared):
        yield f"missing {cap}"


def _arrays(code: str) -> Iterator[str]:
    # Stock C bounds use integer literals, enum constants or compile-time macros.
    constants = set(re.findall(r"^#define\s+(\w+)", code, re.MULTILINE))
    for enum in re.findall(r"\benum\s*(?:\w+)?\s*\{([^{}]*)\}", code):
        constants.update(re.findall(r"(?:^|,)\s*(\w+)", enum))
    for size in re.findall(
        r"^[ \t]*(?!return\b|else\b)(?:(?:static|const|unsigned|struct|volatile)\s+)*"
        r"\w+[ \t]+\**\w+[ \t]*((?:\[[^\]\n]*\])+)",
        code,
        re.MULTILINE,
    ):
        for symbol in re.findall(r"\b[a-zA-Z_]\w*", size):
            if symbol not in constants and not re.fullmatch(
                r"U?INT(8|16|32|64)_MAX", symbol
            ):
                yield f"expected a constant array bound, found {size}"
                break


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
    for identifier in sorted(set(_FORBIDDEN.findall(code))):
        yield f"forbidden kernel facility {identifier}"
    if re.search(r"\b(?:fpcr|fpscr|mxcsr|ldmxcsr|stmxcsr)\b", host, re.IGNORECASE):
        yield "do not access floating-point control registers"
    for call in re.finditer(
        r"\b(?:(?:\w+\s*->\s*)+run|redwood_run_blas|REDWOOD_METAL_DISPATCH)\s*\(", code
    ):
        prefix = code[: call.start()].rstrip()
        if not prefix.endswith(("return", "=", "?", ":")):
            yield f"discarded status from {call[0].rstrip(' (')}"
    yield from _arrays(code)
    yield from _capabilities(backend, name, source, host, code)


def main() -> None:
    failed = False
    symbols = set[str]()
    for path in sorted(_ROOT.rglob("*.c")):
        for message in _check(path, symbols):
            print(f"{path.relative_to(_ROOT.parents[1])}: {message}", file=sys.stderr)
            failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
