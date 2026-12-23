"""Extract functions, classes, imports and calls from Python source with the ast module.

Parsing has two passes. `parse_module` records what each file defines and imports. `Resolver`
then works out what each call refers to, following imports, re-exports, `self`, base classes,
annotations and simple assignments. Calls it cannot resolve are dropped rather than guessed.
"""

import ast
import warnings
from dataclasses import dataclass, field
from pathlib import PurePosixPath

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass
class Symbol:
    id: str
    kind: str  # function | method | class
    name: str
    qualname: str
    path: str
    start: int
    end: int
    signature: str
    doc: str
    node: ast.AST = field(repr=False)
    owner: str | None = None  # id of the enclosing class


@dataclass
class ClassInfo:
    symbol: Symbol
    methods: dict[str, str] = field(default_factory=dict)
    bases: list[ast.expr] = field(default_factory=list)
    attrs: dict[str, tuple[ast.expr, "Scope"]] = field(default_factory=dict)


@dataclass
class Module:
    path: str
    tree: ast.Module = field(repr=False)
    doc: str = ""
    symbols: list[Symbol] = field(default_factory=list)
    names: dict[str, str] = field(default_factory=dict)  # top-level name -> symbol id
    classes: dict[str, ClassInfo] = field(default_factory=dict)  # symbol id -> info
    imports: dict[str, tuple[str, int, str | None]] = field(default_factory=dict)
    import_list: list[tuple[str, int, str | None]] = field(default_factory=list)
    stars: list[tuple[str, int]] = field(default_factory=list)
    assigns: dict[str, ast.expr] = field(default_factory=dict)


def _statements(body):
    """Yield statements, looking inside if/try/with/loops but not inside definitions."""
    for stmt in body:
        yield stmt
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for attr in ("body", "orelse", "finalbody"):
            yield from _statements(getattr(stmt, attr, None) or [])
        for handler in getattr(stmt, "handlers", None) or []:
            yield from _statements(handler.body)


def _signature(node: FunctionNode | ast.ClassDef) -> str:
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(b) for b in node.bases)
        return f"class {node.name}({bases})" if bases else f"class {node.name}"
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{prefix} {node.name}({ast.unparse(node.args)}){returns}"


def _is_overload(node: FunctionNode) -> bool:
    return any(ast.unparse(d).split(".")[-1] == "overload" for d in node.decorator_list)


def parse_module(path: str, source: str) -> Module | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return None
    mod = Module(path=path, tree=tree, doc=ast.get_docstring(tree) or "")
    seen: set[str] = set()

    def add(node, kind: str, prefix: str, owner: str | None) -> Symbol:
        qualname = f"{prefix}.{node.name}" if prefix else node.name
        sid = f"{path}::{qualname}"
        if sid in seen:  # property setters, conditional redefinitions
            sid = f"{sid}@{node.lineno}"
        seen.add(sid)
        start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        sym = Symbol(sid, kind, node.name, qualname, path, start, node.end_lineno or node.lineno,
                     _signature(node), ast.get_docstring(node) or "", node, owner)
        mod.symbols.append(sym)
        return sym

    def visit_class(node: ast.ClassDef, prefix: str, owner: str | None) -> Symbol:
        sym = add(node, "class", prefix, owner)
        info = mod.classes[sym.id] = ClassInfo(sym, bases=node.bases)
        for stmt in _statements(node.body):
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and not _is_overload(stmt):
                info.methods.setdefault(stmt.name, add(stmt, "method", sym.qualname, sym.id).id)
            elif isinstance(stmt, ast.ClassDef):
                info.methods.setdefault(stmt.name, visit_class(stmt, sym.qualname, sym.id).id)
        return sym

    for stmt in _statements(tree.body):
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not _is_overload(stmt):
                mod.names.setdefault(stmt.name, add(stmt, "function", "", None).id)
        elif isinstance(stmt, ast.ClassDef):
            mod.names.setdefault(stmt.name, visit_class(stmt, "", None).id)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    mod.assigns.setdefault(target.id, stmt.value)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            mod.assigns.setdefault(stmt.target.id, stmt.annotation)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod.import_list.append((alias.name, 0, None))
                bound = alias.name if alias.asname else alias.name.split(".")[0]
                mod.imports.setdefault(alias.asname or bound, (bound, 0, None))
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            for alias in node.names:
                mod.import_list.append((base, node.level, alias.name))
                if alias.name == "*":
                    mod.stars.append((base, node.level))
                else:
                    mod.imports.setdefault(alias.asname or alias.name, (base, node.level, alias.name))
    return mod


# A resolved target is ("file", path), ("package", dotted) or ("symbol", id).
Target = tuple[str, str]


@dataclass
class Scope:
    module: Module
    cls: str | None = None
    # Local names. A None value means "a local we know nothing about", which hides outer names.
    local: dict[str, Target | None] = field(default_factory=dict)


class Resolver:
    MAX_DEPTH = 12

    def __init__(self, modules: dict[str, Module]):
        self.modules = modules
        self.symbols = {s.id: s for m in modules.values() for s in m.symbols}
        self.classes = {cid: c for m in modules.values() for cid, c in m.classes.items()}
        self.index: dict[str, str] = {}
        self.packages: set[str] = set()
        self._build_index()
        for info in self.classes.values():
            self._collect_attributes(info)

    # -- modules -----------------------------------------------------------

    def _build_index(self) -> None:
        for path in self.modules:
            parts = list(PurePosixPath(path).with_suffix("").parts)
            if parts[-1] == "__init__":
                parts.pop()
            folder = PurePosixPath(path).parent
            depth = len(folder.parts)
            while depth and f"{'/'.join(folder.parts[:depth])}/__init__.py" in self.modules:
                depth -= 1
            names = [parts, parts[depth:]]
            if parts and parts[0] in {"src", "lib"}:
                names.append(parts[1:])
            for name in names:
                if name:
                    self.index.setdefault(".".join(name), path)
                    for i in range(1, len(name)):
                        self.packages.add(".".join(name[:i]))

    def _at(self, parts: tuple[str, ...]) -> str | None:
        base = "/".join(parts)
        candidates = (f"{base}.py", f"{base}/__init__.py") if base else ("__init__.py",)
        return next((c for c in candidates if c in self.modules), None)

    def find_module(self, dotted: str, level: int, origin: str) -> Target | None:
        parts = tuple(dotted.split(".")) if dotted else ()
        folder = PurePosixPath(origin).parent.parts
        if level:
            up = level - 1
            if up > len(folder):
                return None
            full = folder[: len(folder) - up] + parts
            path = self._at(full)
            return ("file", path) if path else ("package", ".".join(full))
        if dotted in self.index:
            return ("file", self.index[dotted])
        sibling = self._at(folder + parts)  # scripts importing their neighbours
        if sibling and sibling != origin:
            return ("file", sibling)
        return ("package", dotted) if dotted in self.packages else None

    def import_target(self, base: str, level: int, name: str | None, origin: str) -> Target | None:
        """The file an import statement refers to: a submodule if it names one, else the module."""
        module = self.find_module(base, level, origin)
        if name and name != "*" and module:
            sub = self._submodule(module, name)
            if sub and not (module[0] == "file" and name in self.modules[module[1]].names):
                return sub
        return module

    def _submodule(self, module: Target, name: str) -> Target | None:
        kind, value = module
        if kind == "file":
            p = PurePosixPath(value)
            path = self._at((*p.parent.parts, name)) if p.name == "__init__.py" else None
            return ("file", path) if path else None
        dotted = f"{value}.{name}"
        if dotted in self.index:
            return ("file", self.index[dotted])
        path = self._at(tuple(dotted.split(".")))
        if path:
            return ("file", path)
        return ("package", dotted) if dotted in self.packages else None

    # -- names and expressions ----------------------------------------------

    def lookup(self, path: str, name: str, depth: int = 0) -> Target | None:
        """Resolve a module-level name, following imports and re-exports."""
        mod = self.modules.get(path)
        if not mod or depth > self.MAX_DEPTH:
            return None
        if name in mod.names:
            return ("symbol", mod.names[name])
        if name in mod.imports:
            base, level, member = mod.imports[name]
            target = self.find_module(base, level, path)
            if member is None or target is None:
                return target
            return self._member(target, member, depth + 1)
        if name in mod.assigns:
            return self.resolve(mod.assigns[name], Scope(mod), depth + 1)
        for base, level in mod.stars:
            target = self.find_module(base, level, path)
            if target and target[0] == "file" and target[1] != path:
                found = self.lookup(target[1], name, depth + 1)
                if found:
                    return found
        return None

    def _member(self, target: Target, name: str, depth: int) -> Target | None:
        if depth > self.MAX_DEPTH:
            return None
        kind, value = target
        if kind == "file":
            return self.lookup(value, name, depth + 1) or self._submodule(target, name)
        if kind == "package":
            return self._submodule(target, name)
        if value in self.classes:
            return self._class_member(value, name, depth + 1, set())
        return None

    def _class_member(self, cid: str, name: str, depth: int, seen: set[str]) -> Target | None:
        if cid in seen or depth > self.MAX_DEPTH:
            return None
        seen.add(cid)
        info = self.classes[cid]
        if name in info.methods:
            return ("symbol", info.methods[name])
        if name in info.attrs:
            expr, scope = info.attrs[name]
            return self.resolve(expr, scope, depth + 1)
        for base in self.base_ids(cid, depth):
            found = self._class_member(base, name, depth + 1, seen)
            if found:
                return found
        return None

    def base_ids(self, cid: str, depth: int = 0) -> list[str]:
        info = self.classes[cid]
        scope = Scope(self.modules[info.symbol.path])
        targets = (self.resolve(b, scope, depth + 1) for b in info.bases)
        return [t[1] for t in targets if t and t[1] in self.classes and t[1] != cid]

    def resolve(self, expr: ast.expr | None, scope: Scope, depth: int = 0) -> Target | None:
        """Resolve an expression to a definition. An instance resolves to its class."""
        if expr is None or depth > self.MAX_DEPTH:
            return None
        if isinstance(expr, ast.Name):
            if expr.id in scope.local:
                return scope.local[expr.id]
            return self.lookup(scope.module.path, expr.id, depth + 1)
        if isinstance(expr, ast.Attribute):
            if self._is_super(expr.value) and scope.cls:
                for base in self.base_ids(scope.cls, depth):
                    found = self._class_member(base, expr.attr, depth + 1, set())
                    if found:
                        return found
                return None
            target = self.resolve(expr.value, scope, depth + 1)
            return self._member(target, expr.attr, depth + 1) if target else None
        if isinstance(expr, ast.Call):
            target = self.resolve(expr.func, scope, depth + 1)
            if not target or target[0] != "symbol" or target[1] in self.classes:
                return target
            sym = self.symbols[target[1]]
            found = self.annotation(sym.node.returns, Scope(self.modules[sym.path], sym.owner), depth + 1)
            return found
        if isinstance(expr, ast.Await):
            return self.resolve(expr.value, scope, depth + 1)
        if isinstance(expr, (ast.Constant, ast.Subscript, ast.BinOp)):
            return self.annotation(expr, scope, depth + 1)
        return None

    def annotation(self, expr: ast.expr | None, scope: Scope, depth: int = 0) -> Target | None:
        """Resolve a type annotation: X, "X", X | None, Optional[X], Annotated[X, ...]."""
        if expr is None or depth > self.MAX_DEPTH:
            return None
        found = None
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            if not expr.value.replace(".", "").replace("_", "").isalnum():
                return None
            try:
                found = self.resolve(ast.parse(expr.value, mode="eval").body, scope, depth + 1)
            except SyntaxError:
                return None
        elif isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
            return self.annotation(expr.left, scope, depth + 1) or self.annotation(expr.right, scope, depth + 1)
        elif isinstance(expr, ast.Subscript):
            if ast.unparse(expr.value).split(".")[-1] in {"Optional", "Annotated"}:
                inner = expr.slice.elts[0] if isinstance(expr.slice, ast.Tuple) else expr.slice
                return self.annotation(inner, scope, depth + 1)
        elif isinstance(expr, ast.Name) and expr.id == "Self" and scope.cls:
            return ("symbol", scope.cls)
        elif isinstance(expr, (ast.Name, ast.Attribute)):
            found = self.resolve(expr, scope, depth + 1)
        return found if found and found[1] in self.classes else None

    def _element(self, iterable: ast.expr, scope: Scope) -> Target | None:
        """What a loop over `f()` yields, when f is annotated as returning Iterator[X], list[X] and so on."""
        target = self.resolve(iterable.func, scope) if isinstance(iterable, ast.Call) else None
        if not target or target[0] != "symbol" or target[1] in self.classes:
            return None
        sym = self.symbols[target[1]]
        returns = sym.node.returns
        if not isinstance(returns, ast.Subscript) or ast.unparse(returns.value).split(".")[-1].lower() not in {
                "iterator", "iterable", "generator", "asynciterator", "asyncgenerator", "list", "sequence", "set"}:
            return None
        inner = returns.slice.elts[0] if isinstance(returns.slice, ast.Tuple) else returns.slice
        return self.annotation(inner, Scope(self.modules[sym.path], sym.owner))

    @staticmethod
    def _is_super(expr: ast.expr) -> bool:
        return isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "super"

    # -- scopes --------------------------------------------------------------

    def function_scope(self, sym: Symbol) -> Scope:
        scope = Scope(self.modules[sym.path], sym.owner)
        node: FunctionNode = sym.node
        static = any(ast.unparse(d) == "staticmethod" for d in node.decorator_list)
        args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        for extra in (node.args.vararg, node.args.kwarg):
            if extra:
                scope.local[extra.arg] = None
        for i, arg in enumerate(args):
            if i == 0 and sym.owner and not static:
                scope.local[arg.arg] = ("symbol", sym.owner)
            else:
                scope.local[arg.arg] = self.annotation(arg.annotation, Scope(scope.module, sym.owner))
        for child in ast.walk(node):
            if child is node:
                continue
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                scope.local[child.name] = None  # nested definitions belong to this function
            elif isinstance(child, ast.Assign):
                value = self.resolve(child.value, scope) if isinstance(child.value, (ast.Call, ast.Await)) else None
                for target in child.targets:
                    if isinstance(target, ast.Name):
                        scope.local[target.id] = value or scope.local.get(target.id)
            elif isinstance(child, ast.AnnAssign) and isinstance(child.target, ast.Name):
                scope.local[child.target.id] = self.annotation(child.annotation, scope)
            elif isinstance(child, (ast.For, ast.AsyncFor, ast.comprehension)) and isinstance(child.target, ast.Name):
                scope.local[child.target.id] = self._element(child.iter, scope)
            elif isinstance(child, ast.withitem) and isinstance(child.optional_vars, ast.Name):
                scope.local[child.optional_vars.id] = self.resolve(child.context_expr, scope)
        return scope

    def _collect_attributes(self, info: ClassInfo) -> None:
        """Learn `self.x` types from class annotations and assignments in methods."""
        mod = self.modules[info.symbol.path]
        for stmt in info.symbol.node.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                info.attrs.setdefault(stmt.target.id, (stmt.annotation, Scope(mod, info.symbol.id)))
        for mid in info.methods.values():
            sym = self.symbols[mid]
            if sym.kind != "method" or not sym.node.args.args:
                continue
            me = sym.node.args.args[0].arg
            notes = {a.arg: a.annotation for a in sym.node.args.args + sym.node.args.kwonlyargs}
            for child in ast.walk(sym.node):
                targets = child.targets if isinstance(child, ast.Assign) else (
                    [child.target] if isinstance(child, ast.AnnAssign) else [])
                for target in targets:
                    if not (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                            and target.value.id == me):
                        continue
                    value = child.annotation if isinstance(child, ast.AnnAssign) else child.value
                    if isinstance(value, ast.Name) and value.id in notes:
                        value = notes[value.id]
                    elif not isinstance(child, ast.AnnAssign) and not isinstance(value, ast.Call):
                        continue
                    if value is not None:
                        info.attrs.setdefault(target.attr, (value, Scope(mod, info.symbol.id)))

    # -- relationships -------------------------------------------------------

    def uses(self, body: list[ast.AST], scope: Scope) -> tuple[dict[str, int], set[str]]:
        """Return ({called symbol id: first line}, {symbol ids passed around by name})."""
        calls: dict[str, int] = {}
        refs: set[str] = set()
        for root in body:
            for node in ast.walk(root):
                if not isinstance(node, ast.Call):
                    continue
                target = self.resolve(node.func, scope)
                if target and target[0] == "symbol":
                    calls.setdefault(target[1], node.lineno)
                for arg in [*node.args, *(k.value for k in node.keywords)]:
                    if isinstance(arg, (ast.Name, ast.Attribute)):
                        ref = self.resolve(arg, scope)
                        # An instance passed as an argument is not a reference to its class.
                        if ref and ref[0] == "symbol" and self.symbols[ref[1]].name == ast.unparse(arg).split(".")[-1]:
                            refs.add(ref[1])
        return calls, refs - calls.keys()
