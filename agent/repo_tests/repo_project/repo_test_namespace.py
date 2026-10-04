"""Guard the repository-owned namespace under ``agent/``."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import unittest


AGENT_ROOT = Path(__file__).resolve().parents[2]
REPO_DIRECTORIES = {
    "repo_adapters",
    "repo_engine",
    "repo_entry",
    "repo_project",
    "repo_schemas",
    "repo_tests",
    "repo_workflows",
    "repo_tmp",
}
ADAPTER_IDENTITIES = {"claude", "codex", "generic", "zcode", "deepseek-harness"}
SCHEMA_KEYS = {
    "$defs",
    "$id",
    "$ref",
    "$schema",
    "additionalProperties",
    "allOf",
    "anyOf",
    "const",
    "default",
    "description",
    "else",
    "enum",
    "format",
    "if",
    "items",
    "maxItems",
    "maximum",
    "minItems",
    "minLength",
    "minimum",
    "oneOf",
    "pattern",
    "properties",
    "required",
    "then",
    "title",
    "type",
    "uniqueItems",
}
TOKEN_MAP_KEYS = {"repo_lifecycle", "repo_profiles", "repo_publication", "repo_source_roots", "repo_escalate_for"}


def _iter_json_keys(value: object, *, token_map: bool = False):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key, token_map
            yield from _iter_json_keys(child, token_map=key in TOKEN_MAP_KEYS)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_json_keys(child, token_map=token_map)


class RepoNamespaceTests(unittest.TestCase):
    def test_agent_paths_use_repo_namespace(self) -> None:
        for path in AGENT_ROOT.rglob("*"):
            relative = path.relative_to(AGENT_ROOT)
            if "repo_tmp" in relative.parts or "__pycache__" in relative.parts:
                continue
            name = path.name
            if path.is_dir():
                if relative.parts == ("repo_adapters",) or (
                    len(relative.parts) == 2
                    and relative.parts[0] == "repo_adapters"
                    and name in ADAPTER_IDENTITIES
                ):
                    continue
                self.assertTrue(name.startswith("repo_"), f"unscoped agent directory: {relative}")
            else:
                self.assertTrue(
                    name == "__init__.py" or name.startswith("repo_") or name.startswith("repo-"),
                    f"unscoped agent file: {relative}",
                )

    def test_agent_json_fields_use_repo_namespace(self) -> None:
        for path in AGENT_ROOT.rglob("*.json"):
            if "repo_tmp" in path.parts:
                continue
            document = json.loads(path.read_text(encoding="utf-8"))
            for key, token_map in _iter_json_keys(document):
                if token_map or key in SCHEMA_KEYS:
                    continue
                self.assertTrue(key.startswith("repo_"), f"unscoped JSON field {key!r} in {path}")

    def test_public_python_symbols_use_repo_namespace(self) -> None:
        for path in AGENT_ROOT.rglob("*.py"):
            if "repo_tests" in path.parts or "repo_tmp" in path.parts or path.name == "__init__.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    self.assertTrue(node.name.startswith("Repo"), f"unscoped public class {node.name} in {path}")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                    self.assertTrue(
                        node.name.startswith("repo_") or "_repo_" in node.name,
                        f"unscoped public function {node.name} in {path}",
                    )
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        if isinstance(target, ast.Name) and target.id.isupper() and not target.id.startswith("_"):
                            self.assertTrue(target.id.startswith("REPO_"), f"unscoped public constant {target.id} in {path}")


if __name__ == "__main__":
    unittest.main()
