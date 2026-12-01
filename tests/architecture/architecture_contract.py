"""The architecture contract, in one machine readable place.

This module says which package may import which other package, and which
framework each package is allowed to speak to.  It is the single source of
truth for the architecture: ``test_architecture_rules.py`` enforces it, and
a change to the architecture is a change to this file.

Keeping the contract in code rather than in prose is deliberate.  A written
rule is reviewed once and then drifts; a rule that a test checks cannot.

The rules describe the architecture the code base actually has.  They do
not describe an ideal that the code has not reached yet, because a gate
that fails on the current tree trains people to ignore it.
"""
from __future__ import annotations

import ast
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, Iterator, List, Optional, Sequence, Set, Tuple

#: The root of the repository.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

#: Directories that hold no Python of ours and must not be walked.
IGNORED_DIRECTORIES = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "data",
        "lib",
        "models",
        "node_modules",
        "reports",
        "saves",
        "venv",
    }
)

#: The top level names that belong to this project rather than to a
#: third party package.
FIRST_PARTY_ROOTS = frozenset(
    {
        "alembic",
        "app",
        "apps",
        "config",
        "scripts",
        "src",
        "tests",
        "training",
    }
)

#: Every package that the architecture consists of, with the packages it is
#: allowed to import.  A package that is missing from this table is a
#: package the architecture does not know, and the gate rejects it: a new
#: package has to be placed in the architecture on purpose.
ALLOWED_PACKAGE_IMPORTS: Dict[str, FrozenSet[str]] = {
    # Shared infrastructure.  It depends on nothing of ours, so every
    # other package may depend on it.
    "src.utils": frozenset({"config"}),
    # The domain vocabularies of the game.
    "src.nlg": frozenset({"src.utils", "config"}),
    "src.nlu": frozenset({"src.utils", "config"}),
    "src.knowledge_graph": frozenset({"src.utils", "config"}),
    # The narrative engine, and the evaluation that measures it.
    "src.engine": frozenset({"src.knowledge_graph", "src.nlg", "src.nlu", "src.utils", "config"}),
    "src.evaluation": frozenset({"src.knowledge_graph", "src.utils", "config"}),
    # The agent runtime.  It reads and writes the world through the
    # gateway of the engine, never through the store.
    "src.agent": frozenset({"src.engine", "src.utils"}),
    # The storage adapters and the retrieval adapters.  Both speak the
    # contracts of the agent; neither may reach into the other, and the
    # agent may not reach into either.
    "src.persistence": frozenset({"src.agent", "src.utils"}),
    "src.retrieval": frozenset({"src.agent", "src.persistence", "src.utils"}),
    # The use cases.  They depend on the agent, the world gateway and the
    # storage ports, never on a web framework and never on a concrete
    # store: the retrieval package is not on this list on purpose.
    "src.application": frozenset({"src.agent", "src.engine", "src.persistence", "src.utils"}),
    # The interactive surface.
    "src.ui": frozenset({"src.engine", "src.evaluation", "src.utils", "config"}),
    # The boundaries that the outside world talks to.
    "apps.api": frozenset(
        {
            "src.agent",
            "src.application",
            "src.persistence",
            "src.retrieval",
            "src.utils",
        }
    ),
    "app": frozenset({"src.engine", "src.evaluation", "src.ui", "src.utils"}),
    # The settings of the traditional entry point.  It is a leaf: it reads
    # the environment and hands the values out, and it depends on nothing
    # of ours.  The API entry point has its own contract and does not use
    # it, which ``docs/design/model-and-configuration-contract.md`` records.
    "config": frozenset(),
}

#: The packages that carry the architecture.  The tooling around them --
#: the scripts, the tests, the migrations and the training jobs -- is
#: outside: a test may use the framework it exercises, and a migration may
#: use the ORM it migrates.
ARCHITECTURE_PACKAGES: FrozenSet[str] = frozenset(ALLOWED_PACKAGE_IMPORTS)

#: The frameworks and vendor SDKs that must not leak into the packages
#: that do not own them.  A framework is a boundary: the package that owns
#: it adapts it, and the packages above it stay free of it.
FRAMEWORK_OWNERS: Dict[str, FrozenSet[str]] = {
    "fastapi": frozenset({"apps.api"}),
    "streamlit": frozenset({"src.ui", "app"}),
    "sqlalchemy": frozenset({"src.persistence"}),
    "qdrant_client": frozenset({"src.retrieval"}),
    "openai": frozenset({"apps.api", "src.evaluation", "src.utils"}),
    "httpx": frozenset({"src.utils"}),
    "pydantic_settings": frozenset({"config"}),
    "torch": frozenset({"src.nlu"}),
    "transformers": frozenset({"src.nlu"}),
    "fastcoref": frozenset({"src.nlu"}),
    "networkx": frozenset({"src.knowledge_graph"}),
    "pyvis": frozenset({"src.knowledge_graph"}),
    "nltk": frozenset({"src.evaluation"}),
}

#: The packages that the domain may not import.  The boundaries are entered
#: from the outside, never from the inside.
FORBIDDEN_INSIDE_ARCHITECTURE: FrozenSet[str] = frozenset({"apps", "app", "scripts", "tests", "training", "alembic"})

#: Dependencies that must not exist.  The agent runtime is the core of the
#: platform and the retrieval and persistence packages are adapters; the
#: core may not reach for an adapter.  The legacy engine sits below the
#: new platform and may not reach for it either.
FORBIDDEN_DEPENDENCIES: Tuple[Tuple[str, str], ...] = (
    ("src.agent", "src.retrieval"),
    ("src.agent", "src.persistence"),
    ("src.engine", "src.persistence"),
    ("src.engine", "src.retrieval"),
    ("src.engine", "src.application"),
    ("src.engine", "src.ui"),
    ("src.utils", "src.agent"),
    ("src.utils", "src.application"),
    ("src.utils", "src.engine"),
    ("src.utils", "src.persistence"),
    ("src.utils", "src.retrieval"),
)

#: A function whose body is shorter than this is too small to be a second
#: implementation of anything: two lines that assign an attribute are not
#: a parallel implementation.
DUPLICATE_IMPLEMENTATION_MIN_STATEMENTS = 3


@dataclass(frozen=True)
class SourceFile:
    """One Python file of the repository."""

    path: Path
    module: str
    package: str
    tree: ast.Module


def module_name(path: Path, root: Optional[Path] = None) -> str:
    """Return the dotted module name of a file."""
    relative = path.relative_to(root or REPOSITORY_ROOT).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def package_of(module: str) -> str:
    """Return the package a module belongs to.

    Inside ``src`` and ``apps`` the second segment is the package, because
    that is the level the architecture is written about.  Everywhere else
    the first segment is the package.
    """
    parts = module.split(".")
    if parts[0] in {"src", "apps"}:
        return ".".join(parts[:2]) if len(parts) > 1 else parts[0]
    return parts[0]


def _python_files(base: Path) -> Iterator[Path]:
    """Yield the Python files under a directory, without entering a checkout.

    A git worktree or a clone keeps a ``.git`` entry in its own top
    directory.  Such a directory holds a copy of the project rather than part
    of it, and reading that copy would make every module look as if it existed
    twice.  Staged refactors are developed in isolated worktrees, so the walk
    stops at a checkout rather than at a list of directory names.
    """
    found: List[Path] = []
    for directory, subdirectories, file_names in os.walk(base):
        subdirectories[:] = sorted(
            name
            for name in subdirectories
            if name not in IGNORED_DIRECTORIES
            and not (Path(directory) / name / ".git").exists()
        )
        for file_name in file_names:
            if file_name.endswith(".py"):
                found.append(Path(directory) / file_name)
    yield from sorted(found)


def iter_source_files(root: Optional[Path] = None) -> Iterator[SourceFile]:
    """Yield every Python file of the repository with its parsed tree."""
    base = root or REPOSITORY_ROOT
    for path in _python_files(base):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        except (SyntaxError, UnicodeDecodeError):
            continue
        module = module_name(path, base)
        yield SourceFile(path=path, module=module, package=package_of(module), tree=tree)


def _absolute_target(source: SourceFile, node: ast.ImportFrom) -> Optional[str]:
    """Return the module an import statement names, absolutely."""
    if not node.level:
        return node.module
    parts = source.module.split(".")
    # A package initialiser resolves relative to the package itself, a
    # module resolves relative to the package that holds it.
    base = parts if source.path.name == "__init__.py" else parts[:-1]
    climb = node.level - 1
    if climb > len(base):
        return None
    trimmed = base[: len(base) - climb] if climb else base
    if node.module:
        return ".".join(trimmed + node.module.split("."))
    return ".".join(trimmed)


def imported_modules(source: SourceFile) -> List[str]:
    """Return every module the file imports, absolutely named."""
    targets: List[str] = []
    for node in ast.walk(source.tree):
        if isinstance(node, ast.Import):
            targets.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            target = _absolute_target(source, node)
            if target:
                targets.append(target)
    return targets


def imported_root_packages(source: SourceFile) -> Set[str]:
    """Return the top level package of every third party import."""
    roots: Set[str] = set()
    for node in ast.walk(source.tree):
        names: Sequence[str] = ()
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            names = [node.module]
        for name in names:
            root = name.split(".")[0]
            if root and root not in FIRST_PARTY_ROOTS:
                roots.add(root)
    return roots


def imported_names_by_module(source: SourceFile) -> List[Tuple[str, str]]:
    """Return every module and name the file imports by name."""
    pairs: List[Tuple[str, str]] = []
    for node in ast.walk(source.tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        target = _absolute_target(source, node)
        if not target:
            continue
        for alias in node.names:
            pairs.append((target, alias.name))
    return pairs


def package_edges(sources: Sequence[SourceFile]) -> Dict[str, Set[str]]:
    """Return the first party package edges of the code base."""
    edges: Dict[str, Set[str]] = {}
    for source in sources:
        for target in imported_modules(source):
            if target.split(".")[0] not in FIRST_PARTY_ROOTS:
                continue
            target_package = package_of(target)
            if target_package == source.package:
                continue
            edges.setdefault(source.package, set()).add(target_package)
    return edges


def find_cycles(edges: Dict[str, Set[str]]) -> List[List[str]]:
    """Return the cycles of a package graph, each as a path."""
    cycles: List[List[str]] = []
    state: Dict[str, int] = {}

    def visit(node: str, stack: List[str]) -> None:
        state[node] = 1
        for neighbour in sorted(edges.get(node, ())):
            if state.get(neighbour) == 1:
                cycles.append(stack[stack.index(neighbour):] + [neighbour])
            elif state.get(neighbour, 0) == 0:
                visit(neighbour, stack + [neighbour])
        state[node] = 2

    for package in sorted(edges):
        if state.get(package, 0) == 0:
            visit(package, [package])
    return cycles


def _is_protocol_stub(body: Sequence[ast.stmt]) -> bool:
    """Return whether a body only says that a method is not implemented."""
    if len(body) != 1:
        return False
    node = body[0]
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and node.value.value is Ellipsis:
        return True
    return isinstance(node, ast.Raise)


def _is_test_fixture(node: ast.FunctionDef) -> bool:
    """Return whether a function is set up for a test rather than used."""
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        parts: List[str] = []
        while isinstance(target, ast.Attribute):
            parts.append(target.attr)
            target = target.value
        if isinstance(target, ast.Name):
            parts.append(target.id)
        if parts and parts[-1] in {"fixture", "fixture_with_stub", "patch"}:
            return True
    return False


def duplicate_implementation_groups(sources: Sequence[SourceFile]) -> List[List[str]]:
    """Return the groups of functions that have the same body.

    Two functions with the same body in two different modules are two
    implementations of the same thing.  The protocol stubs, the dunder
    methods and the test fixtures are left out: they repeat by design.
    """
    buckets: Dict[str, List[str]] = {}
    for source in sources:
        if source.package.startswith("tests"):
            continue
        for node in ast.walk(source.tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name.startswith("__"):
                continue
            if _is_test_fixture(node):
                continue
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                body = body[1:]
            if not body or _is_protocol_stub(body):
                continue
            if len(body) < DUPLICATE_IMPLEMENTATION_MIN_STATEMENTS:
                continue
            key = ast.dump(ast.Module(body=list(body), type_ignores=[]))
            buckets.setdefault(key, []).append(f"{source.module}:{node.name}")
    return [sorted(entries) for entries in buckets.values() if len({entry.split(":")[0] for entry in entries}) > 1]

