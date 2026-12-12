import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .data import PH_RE, canon


@dataclass
class MockSystems:
    customers: pd.DataFrame
    orders: pd.DataFrame
    customer_lookup: dict
    order_lookup: dict
    invoice_lookup: dict
    orders_of: dict


# ---- mock back-office systems (synthetic): a customer table and an order system. Nothing here is real. ----
FIRST = ["Maria", "Joseph", "Anna", "Mark", "Sarah", "Luke", "Claire", "Daniel", "Rebecca", "Matthew", "Elena", "Karl"]
LAST = ["Borg", "Camilleri", "Vella", "Farrugia", "Zammit", "Galea", "Micallef", "Grech", "Attard", "Spiteri"]
PEOPLE = ["Karin Abela", "Paul Debono", "Rita Cassar", "Neil Fenech"]          # names that appear inside questions
ACCOUNT_TYPES = ["standard", "pro", "freemium", "platinum", "gold", "premium"]   # the values the dataset's own questions use
CITIES = {"Valletta": "Malta", "Sliema": "Malta", "Mosta": "Malta", "Catania": "Italy", "Munich": "Germany", "Lyon": "France"}
COUNTRIES = sorted(set(CITIES.values()))
N_CUSTOMERS, N_ORDERS = 400, 1200


def make_mock_systems(rng):
    """Create the notebook's seeded customer and order fixtures."""
    customers = pd.DataFrame({
        "customer_id": [f"C{i:04d}" for i in range(N_CUSTOMERS)],
        "first_name": rng.choice(FIRST, N_CUSTOMERS),
        "last_name": rng.choice(LAST, N_CUSTOMERS),
        "title": rng.choice(["Mr", "Ms", "Mx"], N_CUSTOMERS, p=[0.45, 0.45, 0.1]),
        "account_type": rng.choice(ACCOUNT_TYPES, N_CUSTOMERS),
    })
    orders = pd.DataFrame({
        "order_number": rng.choice(np.arange(400000, 500000), N_ORDERS, replace=False).astype(str),
        "customer_id": rng.choice(customers.customer_id, N_ORDERS),
        "status": rng.choice(
            ["processing", "dispatched", "delivered", "cancelled"],
            N_ORDERS, p=[0.2, 0.3, 0.45, 0.05],
        ),
        "order_date": (
            pd.Timestamp("2026-09-01") + pd.to_timedelta(rng.integers(0, 55, N_ORDERS), unit="D")
        ).strftime("%d %b %Y"),
        "refund_amount": rng.uniform(5, 400, N_ORDERS).round(2),
    })
    orders["tracking_number"] = ["MT" + str(x) for x in rng.integers(10**8, 10**9, N_ORDERS)]
    orders["invoice_number"] = [f"INV-{x}" for x in rng.choice(np.arange(10000, 100000), N_ORDERS, replace=False)]
    order_lookup = orders.set_index("order_number").to_dict("index")
    invoice_lookup = {r["invoice_number"]: o for o, r in order_lookup.items()}
    customer_lookup = customers.set_index("customer_id").to_dict("index")
    orders_of = orders.groupby("customer_id").order_number.apply(list).to_dict()
    return MockSystems(customers, orders, customer_lookup, order_lookup, invoice_lookup, orders_of)


def render(question, rng, number=None, invoice=None, profile=None, refund=None):
    """Replace question placeholders with values a customer would type."""
    def substitute(match):
        slot = canon(match.group(1))
        if slot == "order number":
            return "#" + (number or str(rng.integers(400000, 500000)))
        if slot == "invoice number":
            return invoice or f"INV-{rng.integers(10000, 100000)}"
        if slot in ("account type", "account category"):
            return profile["account_type"] if profile else str(rng.choice(ACCOUNT_TYPES))
        if slot == "person name":
            return str(rng.choice(PEOPLE))
        if slot == "refund amount":
            return f"{refund:.2f}" if refund else f"{rng.uniform(5, 400):.2f}"
        if slot == "currency symbol":
            return "€"
        if slot == "delivery city":
            return str(rng.choice(list(CITIES)))
        if slot == "delivery country":
            return str(rng.choice(COUNTRIES))
        return match.group(0)

    return PH_RE.sub(substitute, question)


# Bitext can attach a reference directly to a word, as in "invoiceINV-25683".
ORDER_RE = re.compile(r"(?<!\d)(4\d{5})(?!\d)")
INVOICE_RE = re.compile(r"(?<![\d-])(INV-\d{5})(?!\d)", re.IGNORECASE)
AMOUNT_RE = re.compile(r"€\s?(\d+(?:\.\d{1,2})?)")


def extract(question):
    """Extract entities explicitly present in the question."""
    lower = question.lower()

    def find(vocabulary):
        return next((value for value in vocabulary if re.search(rf"\b{re.escape(value.lower())}\b", lower)), None)

    order = ORDER_RE.search(question)
    invoice = INVOICE_RE.search(question)
    amount = AMOUNT_RE.search(question)
    return {
        "order": order.group(1) if order else None,
        "invoice": invoice.group(1).upper() if invoice else None,
        "amount": amount.group(1) if amount else None,
        "account type": find(ACCOUNT_TYPES),
        "delivery city": find(CITIES),
        "delivery country": find(COUNTRIES),
        "person name": find(PEOPLE),
    }


def make_splits(data, config):
    """Hold out K and Z, and remove evaluation rows with training duplicates."""
    unseen = data.styles.str.contains("|".join(config["unseen_styles"])).to_numpy()
    seen_rows, unseen_rows = data.index[~unseen].values, data.index[unseen].values
    train, seen_test = train_test_split(
        seen_rows, test_size=config["seen_test_share"], random_state=config["seed"],
        stratify=data.loc[seen_rows, "intent"],
    )
    validation, test = train_test_split(
        unseen_rows, test_size=0.5, random_state=config["seed"],
        stratify=data.loc[unseen_rows, "intent"],
    )
    train_norm = set(data.loc[train, "norm"])
    evaluation = {"seen_test": seen_test, "validation": validation, "test": test}
    splits, removed = {"train": train}, {}
    for name, rows in evaluation.items():
        splits[name] = rows[~data.loc[rows, "norm"].isin(train_norm).to_numpy()]
        removed[name] = len(rows) - len(splits[name])
    return splits, removed
