"""Single action-to-module map shared by cards, rule certificates and hooks."""
from __future__ import annotations

from pathlib import Path

ACTIONS = ("prepare", "implement", "review", "verify", "deliver", "publish", "recover", "integration")
# States are named for what the stage has achieved; each stage's action names
# the work still pending, whose modules a card reports and a transition loads.
# `begin` delivers the implementation modules and makes the tree editable, so
# declaring a request and starting work are one call; `prepare` is the
# pre-operation action that owns the request schema.
STATE_ACTION = {"prepared": "implement", "reviewed": "verify",
                "verified": "deliver", "delivered": "publish"}
EVENT_ACTION = {"review": "review", "verify": "verify",
                "deliver": "deliver", "publish": "publish"}
ACTION_SKILLS = {"prepare": (), "implement": (), "review": ("review", "verify", "deliver"),
                 "verify": ("verify",), "deliver": ("deliver",), "publish": ("publish",),
                 "recover": ("recover",), "integration": ("review", "verify")}
COVERS = {action: {action} for action in ACTIONS}
# The qualification phase reads one set: a review certificate also carries the
# verification contract and the commit guidance that follow from its plan.
COVERS["review"].update(("verify", "deliver"))
COVERS["integration"].update(("review", "verify"))
# Preparing and implementing may edit the rule files inside their declared scope
# without reloading: that drift is the governed work itself. Review and every
# later action stay bound to the exact versions they actually use.
TOLERANT_ACTIONS = frozenset({"prepare", "implement"})
DOMAIN_ACTIONS = {"implement", "review", "integration"}
DONE = {
    "prepare": "The exact request is composed; begin it to declare the operation.",
    "implement": "The requested coherent behavior is implemented and ready for parent review.",
    "review": "The parent accepts the actual diff and covering check plan; enter verification.",
    "verify": "The reviewed plan has an actual passing receipt; proceed to the guarded commit.",
    "deliver": "The exact reviewed tree has a guarded commit and its delivery identity.",
    "publish": "The exact commit is published with remote equality or ancestry proof.",
    "recover": "The concrete cause is resolved and the next action has valid inputs.",
    "integration": "Fresh combined evidence permits the exact Batch acceptance transaction.",
}


def action_for(kind: str, state: dict | None = None) -> str | None:
    """The action whose modules the operation holds, or None when it holds none.

    A settled operation loads no rule modules; its next move comes from the
    recorded handoff context instead.
    """
    if kind == "integration":
        return "integration"
    return STATE_ACTION.get((state or {}).get("stage"))


def references(action: str, kind: str) -> list[str]:
    shared = "agent/skills/"
    names = {
        "prepare": ["main/references/request.md"],
        "implement": ["review/references/implementation-guidance.md"],
        "review": ["review/references/implementation-guidance.md", "verify/references/verification.md"],
        "verify": ["verify/references/verification.md"],
        "deliver": [], "publish": ["publish/references/transport.md"],
        "recover": ["recover/references/diagnostics.md", "recover/references/recovery.md"],
        "integration": ["batch/references/integration.md", "iteration/references/delivery.md",
                        "review/references/implementation-guidance.md", "verify/references/verification.md"],
    }[action].copy()
    if action in {"implement", "review", "integration"} and kind in {"epoch", "batch", "integration"}:
        names.append("review/references/knowledge-promotion.md")
    if action == "implement" and kind == "epoch":
        names.append("epoch/references/cutover.md")
    if action == "implement" and kind == "batch":
        names.extend(("batch/references/integration.md", "iteration/references/delivery.md"))
    if action in {"review", "deliver"} and kind == "iteration":
        names.append("iteration/references/delivery.md")
    return [shared + name for name in names]


def role(kind: str) -> str:
    return {"epoch": "governing parent", "batch": "controlling Batch integrator",
            "integration": "controlling Batch integrator",
            "iteration": "candidate-delivery parent"}.get(kind, "controlling parent")
