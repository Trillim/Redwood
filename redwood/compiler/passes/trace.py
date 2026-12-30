from __future__ import annotations

from typing import cast

from pydantic import ConfigDict, JsonValue, TypeAdapter

from ...rdl.core import Graph
from ..compiler_pydantic_models import _CompileRequest
from ..weights.prepare import _Recipe


def _trace(request: _CompileRequest) -> tuple[Graph, _Recipe | None]:
    filename = str(request.rdl_path)
    namespace: dict[str, object] = {"__name__": "__rdl__", "__file__": filename}
    try:
        code = compile(
            request.rdl_path.read_bytes(), filename, "exec", dont_inherit=True
        )
        exec(code, namespace)  # noqa: S102 - RDL programs execute to construct their graphs.
    except Exception as error:
        error.add_note(f"While tracing RDL file {filename!r}")
        raise
    graph = namespace.get("graph")
    if not isinstance(graph, Graph):
        raise TypeError(f"{filename}: RDL file must define 'graph' as a Graph")
    if graph._region is None:
        raise ValueError(
            f"{filename}: RDL graph must be completed using its context manager"
        )
    processing = namespace.get("processing")
    if processing is not None:
        graph._processing = TypeAdapter(
            dict[str, JsonValue], config=ConfigDict(strict=True)
        ).validate_python(processing)
    prepare = namespace.get("prepare")
    if prepare is not None and not callable(prepare):
        raise TypeError(f"{filename}: prepare must be callable")
    return graph, cast(_Recipe | None, prepare)
