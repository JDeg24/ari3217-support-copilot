# ADR 0001 · How much structure does Support Copilot need?

Proposed for Task 15, Sessions 7–9. [ADR 001](001-release-gate.md) still governs the model.

## Questions before implementation

| Question | Expected from the supplied rules and data |
| --- | --- |
| Which different intents may share answers? | check_invoice with get_invoice, change_shipping_address with set_up_shipping_address. Only these two groups. |
| Where may the refund amount come from? | Only the verified order, never the typed amount. The refunds section supplies the processing time instead. |
| When must the copilot hand over even if it finds an approved section? | By policy, complaint (feedback) and contact_human_agent (contact), even at full confidence. Independently, unsafe quoted references, low confidence and no safely fillable approved reply still force handover. |

## Alternatives and decision

Flat dictionaries plus YAML already answer each question. They avoid a build step and are reasonable for one consumer. A fact can, however, be valid in one table and conflict with a route or policy in another. E1 calls for SKOS/RDF. Use a small local graph to check links together, query them and generate routing tables. Keep order access, confidence and fallback logic in Python. A graph server and embeddings would add deployment and refresh work without a requirement for remote queries or semantic similarity.

## Schema and ownership

Use stable IRIs under https://shop.example/support/ with a type path and escaped business key, independent of display names and releases. An intent is a SKOS concept with a broader Bitext category, one or more handbook sections, a policy action and optional membership in a shared answer group. Sections hold approved facts. Each slot names its permitted sources. A verified order is a source type, never a customer record in the graph.

The training split supplies category labels. Task 15 Part B supplies the handbook, routing map and slot rules in knowledge.py, and group and handover decisions in config.yaml. Preserve these as the reference for the frozen evaluation. Record later synthetic amendments with their source in kg/release.json. Review factual accuracy separately from SHACL conformance.

## Consequences

Regenerate and test the store, routes and in-memory BM25 index as one unit. Hash the store and handbook separately. Compare the routes with the same two-section allowance and shared contact block. A gain in resolution measures access to usable facts. It cannot show that RDF outperforms an equivalent dictionary. Reconsider the build cost if the same checks remain easy to maintain in flat files and there is only one consumer.
