"""Task 15 knowledge release. Keep customer records and model outputs out of RDF."""
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

from pyshacl import validate
from rdflib import Graph, Literal, Namespace, RDF, SKOS

from .config import load_config
from .holdout import frozen_inputs
from .knowledge import (
    ACCOUNT_SLOTS, AMOUNT_SLOTS, CUSTOMER_SLOTS, HANDBOOK, INTENT_SECTIONS,
    ORDER_SLOTS, QUESTION_SLOTS, REGISTERED,
)

S = Namespace("https://shop.example/support/")
STORE = Path("build/support.nt")
QUESTIONS = {
    "shared answers": (
        """SELECT ?a ?b WHERE {
           ?x s:group ?g ; s:key ?a . ?y s:group ?g ; s:key ?b .
           FILTER (?a < ?b) }""",
        [("change_shipping_address", "set_up_shipping_address"), ("check_invoice", "get_invoice")]),
    "refund amount": (
        """SELECT ?from WHERE { ?slot s:key "refund amount" ; s:source/s:key ?from }""",
        [("verified order",)]),
    "mandatory policy handovers": (
        """SELECT ?name ?section WHERE {
           ?i s:action s:handover ; s:key ?name ; s:section/s:key ?section }""",
        [("complaint", "feedback"), ("contact_human_agent", "contact")]),
}


def iri(kind, key):
    return S[kind + "/" + quote(key, safe="")]


def build(train, config, release, graph=None):
    g = Graph() if graph is None else graph

    def node(kind, key):
        ref = iri(kind, key)
        g.add((ref, RDF.type, S[kind]))
        g.add((ref, S.key, Literal(key)))
        return ref

    g.add((S.release, S.version, Literal(release["version"])))
    g.add((S.release, S.origin, Literal(release["source"])))
    for group in config["answer_groups"]:
        link = node("Group", "|".join(sorted(group)))
        for key in group:
            g.add((iri("Intent", key), S.group, link))
    categories = train.groupby("intent").category.first().to_dict()
    for key, sections in INTENT_SECTIONS.items():
        intent = node("Intent", key)
        category = node("Category", categories[key])
        for term in (intent, category):
            g.add((term, RDF.type, SKOS.Concept))
            g.add((term, SKOS.prefLabel, g.value(term, S.key)))
        g.add((intent, SKOS.broader, category))
        action = S.handover if key in config["handover_intents"] else S.answer
        g.add((intent, S.action, action))
        for rank, section in enumerate(sections):
            target = iri("Section", section)
            g.add((intent, S.section, target))
            if rank == 0:
                g.add((intent, S.primary, target))

    sources = {
        "verified order": set(ORDER_SLOTS) | AMOUNT_SLOTS,
        "signed-in profile": set(CUSTOMER_SLOTS) | ACCOUNT_SLOTS,
        "question": QUESTION_SLOTS | ACCOUNT_SLOTS,
    }
    for source, slots in sources.items():
        for key in slots:
            g.add((node("Slot", key), S.source, node("Source", source)))

    changes = {(c["section"], c["slot"]): c for c in release["changes"]}
    for index, (name, entry) in enumerate(HANDBOOK.items()):
        section = node("Section", name)
        g.add((section, S.position, Literal(index)))
        for field in ("title", "text"):
            g.add((section, S[field], Literal(entry[field])))
        for key, value in entry["slots"].items():
            change = changes.pop((name, key), None)
            fact = node("Fact", name + "/" + key)
            slot = node("Slot", key)
            g.add((section, S.fact, fact))
            g.add((fact, S.slot, slot))
            g.add((fact, S.value, Literal(change["value"] if change else value)))
            source = change.get("source") if change else "handbook"
            if source:
                g.add((slot, S.source, node("Source", source)))
    if changes:
        raise ValueError(f"Unknown handbook change: {list(changes)}")
    return g


def check(g):
    valid, _, report = validate(g, shacl_graph="kg/shapes.ttl", inference="none")
    if not valid:
        raise ValueError(report)
    answers = {}
    for name, (query, expected) in QUESTIONS.items():
        rows = sorted(tuple(map(str, row)) for row in g.query(query, initNs={"s": S}))
        if rows != expected:
            raise ValueError(f"{name}: expected {expected}, observed {rows}")
        answers[name] = rows
    return answers


def tables(g):
    def key(ref):
        return str(g.value(ref, S.key))

    routes, groups, handover, handbook = {}, {}, [], {}
    for intent in g.subjects(RDF.type, S.Intent):
        primary = g.value(intent, S.primary)
        routes[key(intent)] = [key(section) for section in sorted(
            g.objects(intent, S.section), key=lambda ref: (ref != primary, str(ref)))]
        if (intent, S.action, S.handover) in g:
            handover.append(key(intent))
        group = g.value(intent, S.group)
        if group:
            groups.setdefault(key(group), []).append(key(intent))
    for section in sorted(g.subjects(RDF.type, S.Section), key=lambda s: int(g.value(s, S.position))):
        item = {field: str(g.value(section, S[field])) for field in ("title", "text")}
        item["slots"] = {key(g.value(f, S.slot)): str(g.value(f, S.value))
                         for f in g.objects(section, S.fact)}
        handbook[key(section)] = item
    return routes, sorted(sorted(v) for v in groups.values()), sorted(handover), handbook


def serialize(g):
    return ("\n".join(sorted(g.serialize(format="nt").splitlines())) + "\n").encode()


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def release_graph(train, config, path=STORE):
    release = json.loads(Path("kg/release.json").read_text())
    graph = build(train, config, release)
    payload = serialize(graph)
    path.parent.mkdir(exist_ok=True, parents=True)
    parsed = Graph().parse(data=payload, format="nt")
    if serialize(build(train, config, release, parsed)) != payload:
        raise ValueError("Second load changed the store")
    answers = check(parsed)
    routes, groups, handover, handbook = tables(parsed)
    if (routes != INTENT_SECTIONS or sorted(config["handover_intents"]) != handover
            or sorted(sorted(v) for v in config["answer_groups"]) != groups
            or len(set(parsed.subjects(RDF.type, S.Slot))) != len(REGISTERED)):
        raise ValueError("Compiled knowledge differs from task contract")
    path.write_bytes(payload)
    store = Graph().parse(path, format="nt")
    if serialize(store) != payload:
        raise ValueError("Stored knowledge changed")
    result = dict(version=release["version"], triples=len(store), sha256=digest(payload),
                  handbook_sha256=digest(json.dumps(handbook, sort_keys=True).encode()),
                  answers=answers, hours=handbook["contact"]["slots"]["customer support hours"])
    print(json.dumps(result, indent=2))
    return store, result


if __name__ == "__main__":
    config = load_config()
    data, _, splits, _, _ = frozen_inputs(config)
    release_graph(data.loc[splits["train"]], config)
