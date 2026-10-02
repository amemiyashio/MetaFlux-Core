#!/usr/bin/env python3
"""Serializer-to-schema shape checks for the canonical harness documents."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from jsonschema import Draft202012Validator, RefResolver

from agent.engine.context import CheckSpec, TaskContext
from agent.engine.delivery import Delivery
from agent.engine.diagnostics import Finding
from agent.engine.evidence import CheckResult, aggregate_evidence, bind_success_conditions_to_evidence
from agent.engine.state import initial_state


ROOT = Path(__file__).resolve().parents[2]


class SchemaShapeTests(unittest.TestCase):
    def assert_document_matches_schema(self, name: str, document: dict) -> None:
        schema = json.loads((ROOT / "schemas" / name).read_text(encoding="utf-8"))
        properties = set(schema["properties"])
        self.assertTrue(set(schema["required"]).issubset(document), name)
        self.assertTrue(set(document).issubset(properties), name)

    def assert_document_is_valid(self, name: str, document: dict) -> None:
        schemas = {
            path.name: json.loads(path.read_text(encoding="utf-8"))
            for path in (ROOT / "schemas").glob("*.schema.json")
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
        check = CheckSpec("unit", ("python3", "-c", "pass"))
        context = TaskContext(
            objective="exercise schema output",
            success_conditions=("check:unit",),
            scope=("runtime/",),
            owner="runtime",
            checks=(check,),
        )
        evidence = bind_success_conditions_to_evidence(
            aggregate_evidence(
                (CheckResult("unit", check.argv, "passed", 0),),
                base_revision="base",
                head_revision="head",
                content_digest="content",
            ),
            context.success_conditions,
        )
        documents = (
            ("task.schema.json", context.to_dict()),
            ("state.schema.json", initial_state(objective=context.objective, scope=context.scope, owner=context.owner, task_id="task-1").to_dict()),
            ("evidence.schema.json", evidence.to_dict()),
            ("finding.schema.json", Finding("F-1", "warning", "process", "review marker", evidence=("review",)).to_dict()),
            (
                "delivery.schema.json",
                Delivery(
                    task_id="task-1",
                    objective=context.objective,
                    base_revision="base",
                    head_revision="head",
                    content_digest="content",
                    evidence_digest=evidence.to_dict()["digest"],
                    changed_paths=("runtime/session.py",),
                    publication="commit",
                    toolchain_digest=evidence.toolchain_digest,
                    commit="head",
                ).to_dict(),
            ),
        )
        for schema_name, document in documents:
            with self.subTest(schema=schema_name):
                self.assert_document_matches_schema(schema_name, document)
                self.assert_document_is_valid(schema_name, document)

    def test_semantic_constraints_reject_invalid_documents(self) -> None:
        schema = json.loads((ROOT / "schemas" / "task.schema.json").read_text(encoding="utf-8"))
        validator = Draft202012Validator(schema)
        invalid = {
            "task_id": "task-1",
            "objective": "invalid",
            "success_conditions": [],
            "scope": ["runtime/"],
            "owner": "runtime",
            "risk": "component",
            "checks": [],
            "publication": "local",
            "metadata": {},
        }
        self.assertTrue(list(validator.iter_errors(invalid)))


if __name__ == "__main__":
    unittest.main()
