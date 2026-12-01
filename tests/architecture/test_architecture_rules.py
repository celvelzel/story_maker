"""The gates that keep the architecture the way it is.

Each test here checks one rule of the contract in
``architecture_contract.py``.  The rules exist because each of them was
already broken once, and a rule that is only written down is a rule that
is broken again.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Set, Tuple

import pytest

from .architecture_contract import (
    ALLOWED_PACKAGE_IMPORTS,
    ARCHITECTURE_PACKAGES,
    DUPLICATE_IMPLEMENTATION_MIN_STATEMENTS,
    FORBIDDEN_INSIDE_ARCHITECTURE,
    FORBIDDEN_DEPENDENCIES,
    FRAMEWORK_OWNERS,
    REPOSITORY_ROOT,
    SourceFile,
    duplicate_implementation_groups,
    find_cycles,
    imported_modules,
    imported_names_by_module,
    imported_root_packages,
    iter_source_files,
    package_edges,
    package_of,
)


@pytest.fixture(scope="module")
def sources() -> List[SourceFile]:
    """Every Python file of the repository, parsed once."""
    return list(iter_source_files())


@pytest.fixture(scope="module")
def edges(sources: List[SourceFile]) -> Dict[str, Set[str]]:
    """The first party package edges of the repository."""
    return package_edges(sources)


def _discovered_packages() -> Set[str]:
    """Return the packages that the repository actually contains."""
    found: Set[str] = set()
    for parent in ("src", "apps"):
        base = REPOSITORY_ROOT / parent
        if not base.is_dir():
            continue
        for child in base.iterdir():
            if child.is_dir() and (child / "__init__.py").is_file():
                found.add(f"{parent}.{child.name}")
    return found


def test_the_contract_names_every_package(sources: List[SourceFile]) -> None:
    """Every package of the code base is placed in the contract.

    A package that nobody listed is a corner of the architecture that
    nobody owns.  Adding one is a deliberate act: it goes into the
    contract with the imports it is allowed to make.
    """
    known = set(ALLOWED_PACKAGE_IMPORTS)
    discovered = _discovered_packages()
    unknown = sorted(discovered - known)
    assert not unknown, (
        "these packages are not part of the architecture contract: "
        + ", ".join(unknown)
        + ".  Add them to ALLOWED_PACKAGE_IMPORTS in architecture_contract.py."
    )

    gone = sorted(known - discovered - {"app", "config"})
    assert not gone, (
        "the architecture contract names packages that do not exist: "
        + ", ".join(gone)
    )


def test_the_packages_are_free_of_import_cycles(edges: Dict[str, Set[str]]) -> None:
    """No package may depend on itself through another package."""
    cycles = find_cycles(edges)
    assert not cycles, "import cycles: " + "; ".join(" -> ".join(cycle) for cycle in cycles)


def test_every_package_imports_only_what_the_contract_allows(
    sources: List[SourceFile], edges: Dict[str, Set[str]]
) -> None:
    """The dependency direction of the architecture is the one that is written down."""
    offences: List[str] = []
    for package in sorted(ARCHITECTURE_PACKAGES):
        allowed = ALLOWED_PACKAGE_IMPORTS[package]
        for target in sorted(edges.get(package, ())):
            if target not in allowed:
                offences.append(f"{package} -> {target}")
    assert not offences, (
        "imports that the architecture does not allow: "
        + ", ".join(offences)
        + ".  A package may only import the packages listed for it in ALLOWED_PACKAGE_IMPORTS."
    )


def test_the_frameworks_stay_with_their_owner(sources: List[SourceFile]) -> None:
    """A framework is used by the package that adapts it, and by nobody else."""
    offences: List[str] = []
    for source in sources:
        if source.package not in ARCHITECTURE_PACKAGES:
            continue
        for root in sorted(imported_root_packages(source)):
            owners = FRAMEWORK_OWNERS.get(root)
            if owners is None:
                continue
            if source.package not in owners:
                offences.append(f"{source.module} imports {root}")
    assert not offences, (
        "frameworks outside their owner: "
        + ", ".join(offences)
        + ".  The owner of a framework adapts it; the packages above it stay free of it."
    )


def test_the_domain_does_not_import_the_boundaries(sources: List[SourceFile]) -> None:
    """The domain never reaches into the boundary that calls it."""
    offences: List[str] = []
    for source in sources:
        if not source.package.startswith("src."):
            continue
        for target in imported_modules(source):
            target_package = package_of(target)
            if target_package in FORBIDDEN_INSIDE_ARCHITECTURE:
                offences.append(f"{source.module} imports {target}")
    assert not offences, (
        "the domain imports a boundary: "
        + ", ".join(offences)
        + ".  A boundary is entered from the outside."
    )


def test_the_forbidden_dependencies_do_not_exist(edges: Dict[str, Set[str]]) -> None:
    """The core of the platform does not reach for its adapters."""
    offences: List[str] = []
    for first, second in FORBIDDEN_DEPENDENCIES:
        if second in edges.get(first, ()):
            offences.append(f"{first} -> {second}")
    assert not offences, "dependencies that must not exist: " + ", ".join(offences)


def test_a_package_does_not_use_the_private_names_of_another(sources: List[SourceFile]) -> None:
    """A private name stays inside the package that owns it.

    A name that begins with an underscore is a decision of its package,
    not an interface.  Reaching for it from another package turns a local
    detail into a contract nobody agreed to keep.
    """
    offences: List[str] = []
    for source in sources:
        for module, name in imported_names_by_module(source):
            target_package = package_of(module)
            if target_package == source.package:
                continue
            if not target_package.startswith(("src.", "apps.")):
                continue
            if name.startswith("_"):
                offences.append(f"{source.module} imports {module}.{name}")
    assert not offences, (
        "private names used across packages: "
        + ", ".join(offences)
        + ".  Give the name a public name in the package that owns it."
    )


def test_the_architecture_does_not_grow_a_hidden_corner(sources: List[SourceFile]) -> None:
    """Every module of the architecture belongs to a package of the contract."""
    offences: List[str] = []
    for source in sources:
        if source.package.startswith(("src.", "apps.")) and source.package not in ARCHITECTURE_PACKAGES:
            offences.append(f"{source.module} belongs to {source.package}")
    assert not offences, "modules outside the architecture: " + ", ".join(offences)


def test_no_semantics_is_implemented_twice(sources: List[SourceFile]) -> None:
    """Two modules do not hold the same implementation of the same thing.

    A function whose body is written out a second time is a second
    implementation: a fix to one of them leaves the other behind, and
    which of the two a caller reaches is decided by an import statement
    rather than by a decision.  The protocol stubs, the dunder methods
    and the test fixtures repeat by design and are left out.
    """
    groups = duplicate_implementation_groups(sources)
    assert not groups, (
        "the same implementation exists in several modules: "
        + "; ".join(" == ".join(group) for group in groups)
        + ".  Keep one implementation and let the others call it."
    )


def test_a_nested_checkout_is_not_read_as_part_of_the_repository(tmp_path: Path) -> None:
    """A worktree inside the repository is a copy, not a second implementation.

    Staged refactors are developed in isolated worktrees, and the repository
    keeps them in ``.worktrees``.  Reading that copy would make every module
    look as if it existed twice, so the walk stops at a directory that carries
    its own ``.git`` entry.
    """
    checkout = tmp_path / "worktree"
    checkout.mkdir()
    (checkout / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    (checkout / "module.py").write_text("def shared():\n    return 1\n", encoding="utf-8")
    (tmp_path / "module.py").write_text("def shared():\n    return 1\n", encoding="utf-8")

    discovered = {source.path for source in iter_source_files(tmp_path)}

    assert discovered == {tmp_path / "module.py"}
