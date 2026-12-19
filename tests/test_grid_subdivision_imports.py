"""grid_subdivision must not import nornir_imageregistration.transforms at runtime.

transforms.gridtransform and transforms.gridwithrbffallback import ITKGridDivision from grid_subdivision, so a
runtime import in the other direction closes a subpackage cycle (docs/decisions/0002). Annotation-only imports
stay under ``if TYPE_CHECKING:``. The ``acyclic_siblings`` contract replaces this test once the package's last
sibling cycle is broken.
"""

import ast
import unittest

from nornir_imageregistration import grid_subdivision


def _is_type_checking_block(node: ast.If) -> bool:
    """True for ``if TYPE_CHECKING:`` (or ``typing.TYPE_CHECKING``)."""
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _runtime_imported_modules(tree: ast.Module) -> list[str]:
    """Modules imported anywhere in *tree* outside ``if TYPE_CHECKING:`` blocks."""
    skipped: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and _is_type_checking_block(node):
            skipped.update(id(child) for stmt in node.body for child in ast.walk(stmt))
    modules: list[str] = []
    for node in ast.walk(tree):
        if id(node) in skipped:
            continue
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
        elif isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
    return modules


class TestGridSubdivisionImports(unittest.TestCase):
    def test_no_runtime_import_of_transforms(self) -> None:
        with open(grid_subdivision.__file__, encoding="utf-8") as source:
            tree = ast.parse(source.read())
        offending = [
            module
            for module in _runtime_imported_modules(tree)
            if module == "nornir_imageregistration.transforms"
            or module.startswith("nornir_imageregistration.transforms.")
        ]
        self.assertEqual(offending, [])


if __name__ == "__main__":
    unittest.main()
