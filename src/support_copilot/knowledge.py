import re

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .data import slot_set


HANDBOOK_VERSION = "2026-10 · synthetic, written for this notebook"
HANDBOOK = {
    "contact": {"title": "Contact us and opening hours",
                "text": "Talk to a person: call customer support, e-mail us or open Live Chat. Our agents answer during opening hours.",
                # contact details are deliberately invalid (+000 is no country code): never put a real-looking number in a demo
                "slots": {"customer support phone number": "+000 555 0100", "customer support hours": "Monday to Saturday, 08:00–20:00 CET",
                          "customer support email": "support@shop.example", "customer service email": "support@shop.example",
                          "website url": "https://shop.example", "login page url": "https://shop.example/login", "live chat support": "Live Chat",
                          "online customer support channel": "Live Chat", "toll-free number": "+000 555 0199", "company name": "ExampleShop",
                          "company": "ExampleShop", "currency symbol": "€"}},
    "orders": {"title": "Placing, changing, tracking and cancelling an order",
               "text": "Buy items online, change or cancel a purchase before it is dispatched, and track an order from My Orders.",
               "slots": {"online order interaction": "My Orders", "cancel purchase": "Cancel order", "purchase history": "Order history",
                         "order tracking": "Track order", "track order": "Track order", "online company portal info": "My Account",
                         "online payment interaction": "Checkout › Payment", "program": "the loyalty programme"}},
    "cancellation_fees": {"title": "Cancellation and early-termination fees",
                          "text": "Contracts cancelled before the minimum term pay an early termination fee shown under My Account › Contract.",
                          "slots": {"online company portal info": "My Account", "settings": "Settings"}},
    "delivery": {"title": "Delivery options and delivery times",
                 "text": "Standard, express and click-and-collect shipping; how long delivery takes and the shipping cut-off for express.",
                 "slots": {"date range": "2–4 working days", "shipping cut-off time": "14:00 CET", "store location": "our Valletta collection point",
                           "online navigation step": "My Account › Delivery", "online order interaction": "My Orders"}},
    "shipping_address": {"title": "Shipping addresses",
                         "text": "Add, set up or change a delivery address in your address book before the order is dispatched.",
                         "slots": {"settings": "Settings", "profile": "Profile", "online company portal info": "My Account"}},
    "refunds": {"title": "Refunds and returns policy",
                "text": "Return an item and request your money back within 30 days of delivery; refunds are processed and tracked in My Orders.",
                "slots": {"refund processing time": "5 working days", "online order interaction": "My Orders"}},
    "invoices": {"title": "Invoices and bills",
                 "text": "Find, check and download invoices and bills under My Account › Invoices.",
                 "slots": {"online company portal info": "My Account", "settings": "Settings"}},
    "payments": {"title": "Payment methods and payment problems",
                 "text": "We accept cards, PayPal and bank transfer; what to do if a payment fails or is declined.",
                 "slots": {"online payment interaction": "Checkout › Payment", "settings": "Settings"}},
    "accounts": {"title": "Your account: sign-up, profile, password, switching and closing",
                 "text": "Create, register, edit, switch or delete an account; recover a forgotten password or PIN; account types and upgrades.",
                 "slots": {"settings": "Settings", "profile": "Profile", "profile type": "Account type", "profile settings": "Profile settings",
                           "upgrade account": "Upgrade plan", "account change": "Switch plan", "forgot password": "Forgot password?",
                           "forgot pin": "Forgot PIN?", "forgot access key": "Forgot access key?", "forgot key": "Forgot access key?",
                           "reset password": "Reset password", "reset pin": "Reset PIN", "account recovery": "Recover account",
                           "account recovery page url": "https://shop.example/recover", "account recovery page": "the account recovery page",
                           "password reset page": "the password reset page", "security": "Security", "online company portal info": "My Account"}},
    "feedback": {"title": "Reviews, feedback and complaints",
                 "text": "Leave a review or send feedback; complaints are logged and owned by a person in the customer care team.",
                 "slots": {"feedback email address": "feedback@shop.example", "online navigation step": "My Account › Reviews"}},
    "newsletter": {"title": "Newsletter subscription",
                   "text": "Subscribe to or unsubscribe from the newsletter under Settings › Communication.",
                   "slots": {"settings": "Settings"}},
}
INTENT_SECTIONS = {"cancel_order": ["orders"], "change_order": ["orders"], "place_order": ["orders"], "track_order": ["orders", "delivery"],
                   "check_cancellation_fee": ["cancellation_fees"], "delivery_options": ["delivery"], "delivery_period": ["delivery", "orders"],
                   "change_shipping_address": ["shipping_address"], "set_up_shipping_address": ["shipping_address"],
                   "check_refund_policy": ["refunds"], "get_refund": ["refunds"], "track_refund": ["refunds"],
                   "check_invoice": ["invoices"], "get_invoice": ["invoices"], "check_payment_methods": ["payments"], "payment_issue": ["payments"],
                   "create_account": ["accounts"], "delete_account": ["accounts"], "edit_account": ["accounts"], "recover_password": ["accounts"],
                   "registration_problems": ["accounts"], "switch_account": ["accounts"], "contact_customer_service": ["contact"],
                   "contact_human_agent": ["contact"], "complaint": ["feedback"], "review": ["feedback"], "newsletter_subscription": ["newsletter"]}

ORDER_SLOTS = {"order number": "order_number", "tracking number": "tracking_number", "order status": "status", "invoice number": "invoice_number", "date": "order_date"}
AMOUNT_SLOTS = {"refund amount", "money amount"}                  # the verified order's refund only: never echo an amount the customer typed
ACCOUNT_SLOTS = {"account type", "account category"}              # what the customer typed, else the signed-in profile
CUSTOMER_SLOTS = {"client first name": "first_name", "client last name": "last_name", "salutation": "title", "client name": "full", "client full name": "full"}
QUESTION_SLOTS = {"delivery city", "delivery country", "person name"}
KB_SLOTS = {s for sec in HANDBOOK.values() for s in sec["slots"]}
CONVERSATION_SLOTS = set(ORDER_SLOTS) | AMOUNT_SLOTS | ACCOUNT_SLOTS | set(CUSTOMER_SLOTS) | QUESTION_SLOTS   # values that differ per chat
REGISTERED = KB_SLOTS | CONVERSATION_SLOTS


def medoid(answers, vectorizer):
    """Return the answer closest to its group's centroid."""
    if not len(answers):
        return None
    vectors = normalize(vectorizer.transform(answers))
    centroid = normalize(np.asarray(vectors.mean(axis=0)))
    return answers.iloc[int(np.argmax(vectors @ centroid.T))]


def build_answer_library(data, train_rows):
    """Reproduce the handbook's approved variants using training answers only."""
    train = data.loc[train_rows]
    vectorizer = TfidfVectorizer(min_df=3, sublinear_tf=True, stop_words="english").fit(train.answer)
    approved = {}
    for intent, indices in train.groupby("intent").groups.items():
        answers = train.loc[indices, "answer"]
        slots = answers.map(slot_set)
        eligible = slots.map(lambda found: found <= REGISTERED)
        specific = slots.map(lambda found: bool(found & CONVERSATION_SLOTS))
        approved[intent] = {
            "specific": medoid(answers[eligible & specific], vectorizer),
            "generic": medoid(answers[eligible & ~specific], vectorizer),
        }
    return approved


class KnowledgeBase:
    def __init__(self, approved, answer_groups, k_kb, *, routes=None, handbook=None):
        self.routes = INTENT_SECTIONS if routes is None else routes
        self.handbook = HANDBOOK if handbook is None else handbook
        self.approved = approved
        self.k_kb = k_kb
        self.group_of = {intent: "|".join(sorted(group)) for group in answer_groups for intent in group}
        self.section_names = list(self.handbook)
        self.bm25 = BM25Okapi([
            re.findall(r"\w+", (section["title"] + " " + section["text"]).lower())
            for section in self.handbook.values()
        ])

    def group(self, intent):
        return self.group_of.get(intent, intent)

    def taxonomy(self, data, handover_intents):
        taxonomy = (
            data.groupby("intent").category.first().to_frame()
            .assign(
                sections=lambda frame: frame.index.map(lambda intent: ", ".join(self.routes[intent])),
                action=lambda frame: np.where(frame.index.isin(handover_intents), "hand over (policy)", "answer"),
                answer_group=lambda frame: frame.index.map(self.group),
            )
        )
        if set(self.routes) != set(taxonomy.index):
            raise ValueError("Every intent must route to a handbook section")
        return taxonomy

    def context_sections(self, question, predicted, mode):
        if mode == "none":
            return []
        if mode == "plain":
            scores = self.bm25.get_scores(re.findall(r"\w+", question.lower()))
            return [self.section_names[i] for i in np.argsort(-scores)[:self.k_kb]]
        return self.routes[predicted] + ["contact"]
