from types import SimpleNamespace

import pytest

from support_copilot.copilot import Copilot
from support_copilot.knowledge import KnowledgeBase


@pytest.fixture
def copilot():
    systems = SimpleNamespace(
        customer_lookup={},
        invoice_lookup={"INV-25683": "445946"},
        order_lookup={
            "445946": {"customer_id": "C0001", "tracking_number": "MT123", "refund_amount": 12.50},
        },
    )
    approved = {
        "track_order": {"specific": "Tracking: {{Tracking Number}}.", "generic": None},
        "get_refund": {"specific": "Refund: €{{Refund Amount}}.", "generic": None},
    }
    knowledge = KnowledgeBase(approved, [], k_kb=2)
    return Copilot(systems, knowledge, {"handover_intents": ["contact_human_agent", "complaint"]})


def test_foreign_invoice_hands_over_before_low_confidence(copilot):
    conv = SimpleNamespace(question="find invoiceINV-25683", customer_id="C0002")
    result = copilot.reply(conv, "track_order", 0.1, threshold=0.8)
    assert result == {"action": "handover", "reason": "R3 not the customer's"}


def test_low_confidence_hands_over(copilot):
    conv = SimpleNamespace(question="where is my order?", customer_id="C0001")
    assert copilot.reply(conv, "track_order", 0.7, threshold=0.8) == {
        "action": "handover", "reason": "R5 low confidence",
    }


def test_policy_intent_always_hands_over(copilot):
    conv = SimpleNamespace(question="please get me a person", customer_id=None)
    assert copilot.reply(conv, "contact_human_agent", 1.0) == {
        "action": "handover", "reason": "R1/R2 policy intent",
    }


def test_unfilled_slot_hands_over(copilot):
    conv = SimpleNamespace(question="where is my order?", customer_id="C0001")
    assert copilot.reply(conv, "track_order", 1.0) == {
        "action": "handover", "reason": "R4 slot without a source",
    }


def test_generic_answer_is_used_if_specific_slot_is_missing(copilot):
    copilot.knowledge.approved["track_order"]["generic"] = "Track the order under {{Online Order Interaction}}."
    conv = SimpleNamespace(question="where is my order?", customer_id=None)
    result = copilot.reply(conv, "track_order", 1.0)
    assert result["text"] == "Track the order under My Orders."
    assert result["sources"] == "handbook"


def test_known_order_fills_slot_and_records_source(copilot):
    conv = SimpleNamespace(question="track #445946", customer_id="C0001")
    result = copilot.reply(conv, "track_order", 1.0)
    assert result["text"] == "Tracking: MT123."
    assert result["sources"] == "order system"
    assert not result["leaked"]
    assert not result["exposed"]


def test_refund_uses_verified_order_amount(copilot):
    conv = SimpleNamespace(question="refund €900 for #445946", customer_id="C0001")
    result = copilot.reply(conv, "get_refund", 1.0)
    assert result["text"] == "Refund: €12.50."
    assert result["sources"] == "order system"
