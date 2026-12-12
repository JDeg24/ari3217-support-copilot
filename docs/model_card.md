# Support Copilot router, version 1

**Task 15, ARI3217** · 12 December 2026 · Single-user teaching prototype
[Registered version 1 on the local tracker](http://127.0.0.1:53217/#/models/support-copilot-router/versions/1) · [Training commit](https://github.com/JDeg24/ari3217-support-copilot/commit/7ea1a80f9801b5532c19bf56fd0253db5c449191) · Run `9708c930390d49abb58526133d70cf94`

## Intended use and ownership

The project owner, Julian Degiorgio, uses this English-language prototype to route synthetic support questions among 27 intents. A TF-IDF and logistic regression router selects an approved reply. The service fills slots from the handbook, a verified order, a signed-in profile or the question. An agent takes over on complaints, requests for a person, missing facts, an unverified reference or confidence below 0.92. A typed refund amount cannot authorise a payment. The system cannot change an order, approve a refund or make a binding policy decision.

## Data and access

[Bitext v11](https://www.kaggle.com/datasets/bitext/bitext-gen-ai-chatbot-customer-support-dataset) contains 26,872 synthetic rows under CDLA-Sharing-1.0. The loader replaces synthetic person names in questions. Mock customers and orders supply conversation context. The API has no authenticated customer session and should hand over quoted references. Prediction records store operational fields including intent and action. Keep transcripts, credentials and model artifacts out of the public repository.

The router learnt from 16,904 rendered questions. Task 15 reserves keyword (K) and typo (Z) questions and filters normalised training matches. Validation also excludes test matches. Bitext has no event dates. This tests style transfer and cannot establish future performance. [Configuration and SHA-256 fingerprints](../config/config.yaml) identify the frozen files.

## Measured performance and limits

| Measure | Version 1 | Release rule |
|---|---:|---:|
| Macro-F1, 3,402 K/Z questions | 0.9287 (95% interval 0.9203–0.9366) | ≥ 0.920 |
| Resolved, 1,620 golden contacts | 916 (56.54%) | ≥ 50% |
| Wrong, all golden contacts | 8 (0.49%, interval 0.19–0.86%) | ≤ 1% |
| Handed to an agent | 696 (42.96%) | Staff for this workload |
| Placeholder leaks and order exposures | 0 observed | 0 |

The validation cost rule chose 0.92 with a 99% simultaneous screen across 50 cutoffs. The [release decision](decisions/001-release-gate.md) explains the separate checks. Balanced synthetic conversations can conceal differences in real workloads, languages and customer groups. Repeated templates can narrow bootstrap intervals. Unseen intents can receive a confident answer to the wrong question. No test establishes safety for live customers.

## Monitoring and response

A separate [26-intent stress test](https://github.com/JDeg24/ari3217-support-copilot/commit/ecb536fb1fb1f2587b0fdd14f679c37675b9550f) used the v1 cutoff. It withheld refund-policy questions from training. At week 9, 12 of 600 contacts received wrong answers. All 12 concerned the missing intent. This simulates a policy change. The registered router includes that intent.

Each week compare the share of incoming queries containing “refund” against the pre-launch mix using the population stability index (PSI). Investigate input PSI ≥ 0.05 or predicted-intent PSI ≥ 0.10. Audit a random 600 contacts weekly, including handovers. Review affected cases separately. Escalate macro-F1 below 0.920 or more than six wrong answers per 600. Immediately suspend affected automatic replies for any leak or exposure. Route unsupported topics to staff. Before a policy launch, or when an audit confirms a missing intent, update the handbook and approved answers, add regression examples, retrain and rerun the frozen gate. Recalibrate alerts on representative traffic.

## Rollback

Only the project owner may move the champion alias by procedure. The local tracker has no separate role enforcement. For a service regression, choose a previous passing compatible run, move the alias and restart the API. Check the version and run ID at `/ready`, then repeat a known prediction. The [tested procedure](../README.md#entry-2--track-and-serve-versions) restored v1 from v2. Both versions use the same router method. For an unsupported policy, keep that topic with staff until the updated system passes review.
