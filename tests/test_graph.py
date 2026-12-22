from types import SimpleNamespace

import pytest

from support_copilot.copilot import Copilot
from support_copilot.graph import S, build, check, iri, serialize, tables
from support_copilot.knowledge import HANDBOOK, INTENT_SECTIONS, KnowledgeBase


@pytest.fixture
def graph(bitext_data):
    data, config = bitext_data
    train = data.loc[~data.styles.str.contains("[KZ]")]
    return build(train, config, {"version": "1.0", "source": "fixture", "changes": []})


def test_questions_and_routes(graph):
    assert len(check(graph)) == 3
    routes, groups, handover, handbook = tables(graph)
    assert routes == INTENT_SECTIONS and handbook == HANDBOOK
    assert len(groups) == 2 and len(routes) == 27 and len(handbook) == 11
    kb = KnowledgeBase({}, groups, 2)
    bot = Copilot(SimpleNamespace(), kb, {"handover_intents": handover})
    for intent in ("complaint", "contact_human_agent"):
        assert routes[intent]
        reply = bot.reply(SimpleNamespace(question="please help", customer_id=None), intent, 1.0)
        assert reply == {"action": "handover", "reason": "R1/R2 policy intent"}


@pytest.mark.parametrize("kind,key,prop", [
    ("Intent", "track_order", S.section), ("Slot", "customer support hours", S.source),
])
def test_shape_rejects_missing_link(graph, kind, key, prop):
    graph.remove((iri(kind, key), prop, None))
    with pytest.raises(ValueError, match="MinCountConstraintComponent"):
        check(graph)


def test_second_load_identical(graph, bitext_data):
    data, config = bitext_data
    before = serialize(graph)
    build(data.loc[~data.styles.str.contains("[KZ]")], config,
          {"version": "1.0", "source": "fixture", "changes": []}, graph)
    assert serialize(graph) == before
