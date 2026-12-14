"""The package's layers, as the Architecture wiki page draws them: the core imports neither the application layer nor
the GUI, and the application layer doesn't import the GUI, not even inside a function. And the modules' own imports,
the ones run when a module loads, form no cycle: each cycle the package has is broken by an import inside a function,
which says why in a comment."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import tessellatum

PACKAGE = Path(tessellatum.__file__).resolve().parent


def _modules() -> dict[str, Path]:
    found = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        parts = ["tessellatum", *path.relative_to(PACKAGE).with_suffix("").parts]
        if parts[-1] == "__init__":
            parts.pop()
        found[".".join(parts)] = path
    return found


MODULES = _modules()


def _targets(node: ast.AST) -> list[str]:
    if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
        return [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    return []


def _imports(name: str, *, on_load_only: bool) -> set[str]:
    """The package's modules ``name`` imports: all of them, or only those imported as it loads (not inside a function
    or a class's methods)."""
    tree = ast.parse(MODULES[name].read_text(encoding="utf-8"))
    found = set()
    pending = list(tree.body) if on_load_only else list(ast.walk(tree))
    while pending:
        node = pending.pop()
        if on_load_only and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        found.update(target for target in _targets(node) if target in MODULES and target != name)
        if on_load_only:
            pending.extend(ast.iter_child_nodes(node))
    return found


def _layer(name: str) -> str:
    parts = name.split(".")
    return parts[1] if len(parts) > 2 else "top"


@pytest.mark.parametrize(("layer", "never"), [("core", {"app", "gui"}), ("app", {"gui"})])
def test_a_layer_never_imports_the_layers_above_it(layer, never):
    reaches = sorted(
        f"{name} imports {target}"
        for name in MODULES
        if _layer(name) == layer
        for target in _imports(name, on_load_only=False)
        if _layer(target) in never
    )
    assert reaches == []


def test_the_imports_run_as_the_modules_load_form_no_cycle():
    edges = {name: _imports(name, on_load_only=True) for name in MODULES}
    done: set[str] = set()
    path: list[str] = []

    def visit(name: str) -> list[str] | None:
        if name in path:
            return [*path[path.index(name):], name]
        if name in done:
            return None
        path.append(name)
        for target in sorted(edges[name]):
            cycle = visit(target)
            if cycle:
                return cycle
        path.pop()
        done.add(name)
        return None

    for name in sorted(MODULES):
        cycle = visit(name)
        assert cycle is None, " -> ".join(cycle)


def test_the_checks_see_the_whole_package():
    layers = {_layer(name) for name in MODULES}
    assert {"core", "app", "gui", "top"} <= layers
    assert "tessellatum.core.pipeline" in MODULES and "tessellatum.gui.main_window" in MODULES
    assert "tessellatum.core.stages" in _imports("tessellatum.core.pipeline", on_load_only=True)
