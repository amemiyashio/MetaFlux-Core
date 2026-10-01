#!/usr/bin/env python3
"""Serializer-to-schema shape checks for the canonical harness documents."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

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
            ("finding.schema.json", Finding("F-1", "warning", "process", "review marker").to_dict()),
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


if __name__ == "__main__":
    unittest.main()
