#!/usr/bin/env python3
"""Serializer-to-schema shape repo_checks for the canonical harness documents."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from jsonschema import Draft202012Validator, RefResolver

from agent.repo_engine.repo_context import RepoCheckSpec, RepoTaskContext
from agent.repo_engine.repo_delivery import RepoDeliveryIdentity
from agent.repo_engine.repo_diagnostics import RepoFinding
from agent.repo_engine.repo_evidence import RepoCheckResult, aggregate_repo_evidence, bind_repo_success_conditions_to_evidence
from agent.repo_engine.repo_state import initial_repo_state


ROOT = Path(__file__).resolve().parents[2]


class SchemaShapeTests(unittest.TestCase):
    def assert_document_matches_schema(self, name: str, document: dict) -> None:
        schema = json.loads((ROOT / "repo_schemas" / name).read_text(encoding="utf-8"))
        properties = set(schema["properties"])
        self.assertTrue(set(schema["required"]).issubset(document), name)
        self.assertTrue(set(document).issubset(properties), name)

    def assert_document_is_valid(self, name: str, document: dict) -> None:
        schemas = {
            path.name: json.loads(path.read_text(encoding="utf-8"))
            for path in (ROOT / "repo_schemas").glob("*.schema.json")
        }
        schema = schemas[name]
        store: dict[str, dict] = {}
        for schema_name, schema_value in schemas.items():
            store[schema_name] = schema_value
            if schema_value.get("$id"):
                store[schema_value["$id"]] = schema_value
        resolver = RefResolver.from_schema(schema, store=store)
        errors = sorted(Draft202012Validator(schema, resolver=resolver).iter_errors(document), key=str)
        self.assertEqual([], errors, name)

    def test_engine_serializers_match_public_schema_shapes(self) -> None:
        check = RepoCheckSpec("unit", ("python3", "-c", "pass"))
        context = RepoTaskContext(
            repo_objective="exercise schema output",
            repo_success_conditions=("check:unit",),
            repo_scope=("runtime/",),
            repo_owner="runtime",
            repo_checks=(check,),
        )
        repo_evidence = bind_repo_success_conditions_to_evidence(
            aggregate_repo_evidence(
                (RepoCheckResult("unit", check.repo_argv, "passed", 0),),
                repo_base_revision="base",
                repo_head_revision="head",
                repo_content_digest="content",
            ),
            context.repo_success_conditions,
        )
        documents = (
            ("repo-task.schema.json", context.to_dict()),
            ("repo-state.schema.json", initial_repo_state(repo_objective=context.repo_objective, repo_scope=context.repo_scope, repo_owner=context.repo_owner, repo_task_id="task-1").to_dict()),
            ("repo-evidence.schema.json", repo_evidence.to_dict()),
            ("repo-finding.schema.json", RepoFinding("F-1", "warning", "process", "review marker", repo_evidence=("review",)).to_dict()),
            (
                "repo-delivery.schema.json",
                RepoDeliveryIdentity(
                    repo_task_id="task-1",
                    repo_objective=context.repo_objective,
                    repo_base_revision="base",
                    repo_head_revision="head",
                    repo_content_digest="content",
                    repo_evidence_digest=repo_evidence.to_dict()["repo_digest"],
                    repo_changed_paths=("runtime/session.py",),
                    repo_publication="commit",
                    repo_toolchain_digest=repo_evidence.repo_toolchain_digest,
                    repo_commit="head",
                ).to_dict(),
            ),
        )
        for schema_name, document in documents:
            with self.subTest(schema=schema_name):
                self.assert_document_matches_schema(schema_name, document)
                self.assert_document_is_valid(schema_name, document)

    def test_semantic_constraints_reject_invalid_documents(self) -> None:
        schema = json.loads((ROOT / "repo_schemas" / "repo-task.schema.json").read_text(encoding="utf-8"))
        validator = Draft202012Validator(schema)
        invalid = {
            "repo_task_id": "task-1",
            "repo_objective": "invalid",
            "repo_success_conditions": [],
            "repo_scope": ["runtime/"],
            "repo_owner": "runtime",
            "repo_risk": "component",
            "repo_checks": [],
            "repo_publication": "local",
            "repo_metadata": {},
        }
        self.assertTrue(list(validator.iter_errors(invalid)))


if __name__ == "__main__":
    unittest.main()
