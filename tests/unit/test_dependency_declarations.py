"""Verify that all third-party imports in src/geneweaver/ are declared in pyproject.toml."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import sys
import tomllib
from typing import Dict, Set

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "geneweaver"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

# Map Python import module names to normalized PyPI distribution names when they differ.
IMPORT_TO_DIST: Dict[str, str] = {
    "Bio": "biopython",
    "PIL": "pillow",
    "cv2": "opencv-python",
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
}

# Bare sibling module imports used inside src/geneweaver/dashboard/.
LOCAL_BARE_MODULES: Set[str] = {
    "geneweaver",
    "app",
    "dashboard_models",
    "pipeline_worker",
    "screens",
    "widgets",
}


def _normalize_dist_name(req_spec: str) -> str:
    base = re.split(r"[<>=!~;\[\s]", req_spec.strip(), maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", base).lower()


def _is_import_error_handler(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return False
    if isinstance(handler.type, ast.Name):
        return handler.type.id in {"ImportError", "ModuleNotFoundError"}
    if isinstance(handler.type, ast.Tuple):
        return any(
            isinstance(elt, ast.Name) and elt.id in {"ImportError", "ModuleNotFoundError"}
            for elt in handler.type.elts
        )
    return False


def _collect_src_imports() -> tuple[Set[str], Set[str]]:
    """Returns (required_third_party, optional_third_party) normalized dist names."""
    stdlib = set(sys.stdlib_module_names)
    required: Set[str] = set()
    optional: Set[str] = set()

    def _visit(node: ast.AST, in_optional_try: bool) -> None:
        if isinstance(node, ast.Try) and any(_is_import_error_handler(h) for h in node.handlers):
            for child in node.body:
                _visit(child, True)
            for h in node.handlers:
                for child in h.body:
                    _visit(child, in_optional_try)
            for child in node.orelse + node.finalbody:
                _visit(child, in_optional_try)
            return

        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top not in stdlib and top not in LOCAL_BARE_MODULES:
                    dist = _normalize_dist_name(IMPORT_TO_DIST.get(top, top))
                    (optional if in_optional_try else required).add(dist)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            top = node.module.split(".", 1)[0]
            if top not in stdlib and top not in LOCAL_BARE_MODULES:
                dist = _normalize_dist_name(IMPORT_TO_DIST.get(top, top))
                (optional if in_optional_try else required).add(dist)

        for child in ast.iter_child_nodes(node):
            _visit(child, in_optional_try)

    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        _visit(tree, False)

    # An import that is required somewhere is required overall.
    optional -= required
    return required, optional


def test_all_src_third_party_imports_declared_in_pyproject() -> None:
    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    project = pyproject["project"]
    core_deps = {_normalize_dist_name(r) for r in project.get("dependencies", [])}
    optional_deps: Set[str] = set()
    for reqs in project.get("optional-dependencies", {}).values():
        optional_deps.update(_normalize_dist_name(r) for r in reqs)

    required_imports, optional_imports = _collect_src_imports()

    missing_required = sorted(required_imports - core_deps)
    assert not missing_required, (
        f"Required third-party imports in src/ missing from [project].dependencies: {missing_required}"
    )

    missing_optional = sorted(optional_imports - (core_deps | optional_deps))
    assert not missing_optional, (
        f"Optional third-party imports in src/ missing from pyproject.toml: {missing_optional}"
    )
