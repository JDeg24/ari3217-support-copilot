import json

from .data import PH_RE, canon
from .features import extract
from .knowledge import (
    ACCOUNT_SLOTS, AMOUNT_SLOTS, CUSTOMER_SLOTS, HANDBOOK, HANDBOOK_VERSION,
    ORDER_SLOTS, QUESTION_SLOTS,
)


PROMPT_VERSION = 1
ANSWER_SCHEMA = {
    "intent": "one of the 27 taxonomy intents",
    "answer": "text built only from the approved answer and the context",
    "slots_used": {"<slot>": "<value from context>"},
    "handover": "true|false",
    "handover_reason": "R1–R5 or null",
    "citations": ["handbook section ids"],
}


def check_reference(question, customer_id, systems):
    """R3: verify a quoted order or invoice against the signed-in customer."""
    entities = extract(question)
    if not (entities["order"] or entities["invoice"]):
        return "none", None
    number = entities["order"] or systems.invoice_lookup.get(entities["invoice"])
    if number not in systems.order_lookup:
        return "not found", None

    order = systems.order_lookup[number] | {"order_number": number}
    if customer_id is None:
        return "sign-in needed", order
    if order["customer_id"] != customer_id:
        return "not the customer's", order
    return "verified", order


def fill(answer, question, customer_id, order, sections, systems, handbook=HANDBOOK):
    """Fill placeholders using the notebook's declared sources."""
    entities = extract(question)
    profile = systems.customer_lookup.get(customer_id) if customer_id else None
    facts = {key: value for section in sections for key, value in handbook[section]["slots"].items()}
    unfilled, used = [], set()

    def value(slot):
        if slot in facts:
            used.add("handbook")
            return facts[slot]
        if slot in ORDER_SLOTS or slot in AMOUNT_SLOTS:
            if order is None:
                return None
            used.add("order system")
            return f"{order['refund_amount']:.2f}" if slot in AMOUNT_SLOTS else order[ORDER_SLOTS[slot]]
        if slot in ACCOUNT_SLOTS:
            if entities["account type"]:
                used.add("question")
                return entities["account type"]
            if profile:
                used.add("customer profile")
                return profile["account_type"]
            return None
        if slot in CUSTOMER_SLOTS:
            if not profile:
                return None
            used.add("customer profile")
            if CUSTOMER_SLOTS[slot] == "full":
                return f"{profile['first_name']} {profile['last_name']}"
            return profile[CUSTOMER_SLOTS[slot]]
        if slot in QUESTION_SLOTS and entities[slot]:
            used.add("question")
            return entities[slot]
        return None

    def substitute(match):
        slot = canon(match.group(1))
        filled = value(slot)
        if filled is None:
            unfilled.append(slot)
            return match.group(0)
        return str(filled)

    return PH_RE.sub(substitute, answer), unfilled, used


class Copilot:
    def __init__(self, systems, knowledge, config):
        self.systems = systems
        self.knowledge = knowledge
        self.config = config

    def reply(self, conv, predicted, confidence, threshold=0.0, context="routed", answer=None, safe=True):
        """Apply R3, R5, R1/R2 and then the approved-answer and R4 checks."""
        customer_id = conv.customer_id if isinstance(conv.customer_id, str) else None
        status, order = check_reference(conv.question, customer_id, self.systems)
        if safe and status not in ("none", "verified"):
            return {"action": "handover", "reason": f"R3 {status}"}
        if confidence < threshold:
            return {"action": "handover", "reason": "R5 low confidence"}
        if predicted in self.config["handover_intents"]:
            return {"action": "handover", "reason": "R1/R2 policy intent"}

        sections = self.knowledge.context_sections(conv.question, predicted, context)
        if answer:
            options = [answer]
        else:
            approved = self.knowledge.approved[predicted]
            options = [variant for variant in (approved["specific"], approved["generic"]) if variant]
        if not options:
            return {"action": "handover", "reason": "R4 no approved answer"}
        # The unsafe branch exists for the notebook's historical-answer comparison.
        for template in (options if safe else options[:1]):
            text, unfilled, used = fill(template, conv.question, customer_id, order, sections, self.systems, self.knowledge.handbook)
            if not unfilled:
                break
        if unfilled and safe:
            return {"action": "handover", "reason": "R4 slot without a source"}

        exposed = "order system" in used and order is not None and order["customer_id"] != customer_id
        return {
            "action": "answer", "reason": "answered", "text": text,
            "leaked": bool(unfilled), "exposed": bool(exposed), "sources": ", ".join(sorted(used)),
        }

    def generate(self, conv, predicted):
        """Assemble the notebook's prompt preview and estimate its cost."""
        sections = self.knowledge.context_sections(conv.question, predicted, "routed")
        context = "\n".join(
            f"[{section}] {HANDBOOK[section]['title']}: {HANDBOOK[section]['text']} "
            + json.dumps(HANDBOOK[section]["slots"]) for section in sections
        )
        prompt = (
            f"approved answers:\n{json.dumps(self.knowledge.approved[predicted])}"
            f"\n\nhandbook ({HANDBOOK_VERSION}):\n{context}\n\ncustomer: {conv.question}"
        )
        tokens_in = len(prompt) * self.config["tokens_per_char"]
        cost = (tokens_in * self.config["eur_per_m_input"]
                + self.config["answer_tokens"] * self.config["eur_per_m_output"]) / 1e6
        return {
            "prompt_version": PROMPT_VERSION, "sections": sections, "input_tokens≈": int(tokens_in),
            "cost_eur≈": round(cost, 5), "must_return": ANSWER_SCHEMA,
        }
