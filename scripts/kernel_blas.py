"""Verify how stock CPU work reaches the BLAS service."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

    from kernel_ast import _Node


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


def check_blas(funcs: dict[str, _Node], tree: _Node) -> Iterator[str]:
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
