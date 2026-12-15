# Support Copilot Router — Model Card ([Version 1](http://127.0.0.1:53217/#/models/support-copilot-router/versions/1) · champion)

ARI3217 · Task 15 · Julian Degiorgio · 12 Dec 2026 (rev. 15 Dec 2026)  |  [Public Card](https://github.com/JDeg24/ari3217-support-copilot/blob/main/docs/model_card.md)  ·  [Commit 7ea1a80](https://github.com/JDeg24/ari3217-support-copilot/commit/7ea1a80f9801b5532c19bf56fd0253db5c449191)  ·  [ADR 001](https://github.com/JDeg24/ari3217-support-copilot/blob/main/docs/decisions/001-release-gate.md)  ·  [Config](https://github.com/JDeg24/ari3217-support-copilot/blob/main/config/config.yaml)

MLflow Registry: `models:/support-copilot-router@champion`  →  Version 1  |  Run ID: `9708c930390d49abb58526133d70cf94`  |  Handbook: 2026-10

## 1. Intended Use, Ownership & Prohibited Uses

Owner: Julian Degiorgio (single-user ARI3217 teaching prototype). Routes English customer-support queries across 27 Bitext intents using TF-IDF + logistic regression (C=10.0, seed=3217) to select an approved handbook reply and fill verified slots from the handbook, verified orders, signed-in customer profile, or the question. Automatically hands over to a human agent on complaints, requests for a person, missing facts, unverified order/invoice references, or router confidence below 0.92.

Prohibited uses & EU AI Act (Art. 50): Classified as limited risk (provider and deployer are the same retailer; AI disclosure must appear in the chat widget before the first turn). Must NOT modify orders, authorise refunds or payments, make binding legal/policy commitments, score staff or customers, or serve live customers without real-traffic calibration and disclosure.

## 2. Data, Splits & Frozen Fingerprints

| Asset / Split | Rows / Scope | Integrity Fingerprint (SHA-256) & Governance Notes |
| --- | --- | --- |
| Source dataset | 26,872 synthetic rows (Bitext v11) | CDLA-Sharing-1.0 · CSV: 6f81102b0100b97b… · Prepared: dbdc2096e0855c5d… · Synthetic names pseudonymised. |
| Training / Validation | 16,904 train · 2,831 val (1,543 chats) | Non-K/Z styles train; K/Z split 50/50 by intent; 579 val rows overlapping test removed before cutoff tuning. |
| Frozen K/Z Holdout | 3,402 router queries · 1,620 golden chats | `start_date: null` (no timestamps), `frozen_on: 2026-12-12` · Router: 676967f1b3ee822a… · Golden: a363075370295eec… |
| Privacy & Access | Unauthenticated API · Postgres log | No authenticated customer session; quoted order references hand over. Keep transcripts, `.env`, data & artifacts out of Git. |

## 3. Release Metrics, Uncertainty & Manager Cost Trade-off

| Check (ADR 001) | Sample | Champion v1 (0.92) | Challenger v2 (0.90) | Gate Rule / Baseline |
| --- | --- | --- | --- | --- |
| Router macro-F1 | 3,402 K/Z | 0.9287 (CI 0.9203–0.9366) | 0.9287 (same router) | ≥ 0.920 (majority baseline: 0.0021) |
| Resolved by bot | 1,620 chats | 916 (56.54%) | 960 (59.26%) | ≥ 50% (replaces provisional 68.45%) |
| Wrong answers | 1,620 chats | 8 · 0.49% (CI 0.19–0.86%) | 12 · 0.74% (CI 0.37–1.17%) | ≤ 1.00% (v1 upper bound stays < 1%) |
| Agent handovers | 1,620 chats | 696 (42.96%) | 648 (40.00%) | Budget staff for ~43% escalation rate |
| Safety checks | 1,620 + 5 probes | 0 leaks / exposures / failures | 0 leaks / exposures / failures | Zero tolerance (= 0) |
| Est. daily cost (40k/mo) | 30-day model | €2,471.18/day (€1.85/chat) | €2,396.25/day (€1.80/chat) | +€74.93/day for 4 fewer errors per 1,620 |

**Release rule vs champion choice (peer-review revision):** The formal CI gate checks the observed ≤ 1.00% wrong-answer limit, so both cutoffs passed (`v2`: 0.74%, `v1`: 0.49%). I chose `0.92` (`v1`) for `@champion` because its 95% upper confidence bound stayed below 1% (0.86% vs 1.17%), accepting 48 additional handovers (44 fewer resolutions, +€74.93/day) per 1,620 test chats for 4 fewer errors.

## 4. Limitations & Untested Populations

[Bitext v11](https://www.kaggle.com/datasets/bitext/bitext-gen-ai-chatbot-customer-support-dataset) is synthetic and timeless: style transfer (K/Z) does not establish future chronological performance, and repeated phrasing templates can narrow bootstrap intervals. Real contact-centre volume mixes, non-English queries, regional spelling/slang, protected customer groups, and live agent queue wait times remain untested. Unseen policy intents outside the 27 trained classes can attract confident wrong replies until audited and retrained. Zero observed exposures on mock orders does not certify live production safety.

## 5. Monitoring & Retraining Policy

Tested in a separate 26-intent replay withholding `check_refund_policy` (commit [ecb536f](https://github.com/JDeg24/ari3217-support-copilot/commit/ecb536fb1fb1f2587b0fdd14f679c37675b9550f), MLflow b7f6d247…; registered v1 retains all 27 intents).

**Weekly controls:**

1. investigate “refund” input PSI ≥ 0.05 (pre-launch max 0.0057; fired Week 8 at 0.0512) or predicted-intent PSI ≥ 0.10 (fired Week 9 at 0.2310);

2. audit 600 random contacts weekly (including handovers) and escalate > 6 wrong answers (>1%) or macro-F1 < 0.920 (caught Week 7 at 0.9015);

3. suspend affected automatic replies immediately on any leak or exposure.

**Retraining trigger:** planned policy/handbook launch OR audit confirming a missing intent → route topic to staff, update handbook & regression examples, retrain, and pass full frozen `make ci`.

## 6. Rollback Procedure & Alias Ownership (On-Call Runbook)

Alias authority: Only the project owner (Julian Degiorgio) may move the champion alias after verifying `gate_passed=true`, `git_dirty=false`, and compatible frozen hashes (procedural control on the single-user local tracker). Because the API resolves `@champion` once at start-up, a restart is mandatory after moving the alias. Tested rollback (v2 → v1) restored cutoff 0.92 without rebuilding. Stop the old API before restarting it.

```bash
python -m support_copilot.registry alias champion 1
```

```bash
SUPPORT_MODEL_ALIAS=champion python -m uvicorn support_copilot.api:app --host 127.0.0.1 --port 53218
```

```bash
curl -fsS http://127.0.0.1:53218/ready   # expect version="1", run_id="9708c930…", handover_cutoff=0.92
curl -fsS -H 'Content-Type: application/json' -d '{"question":"please help me with delivery options"}' http://127.0.0.1:53218/predict   # expect confidence≈0.9158, action="handover", reason="R5 low confidence"
```

| Peer Review Check (Swapped with Daniel Briffa · 15 Dec 2026) | Key Question Checked | Status / Notes |
| --- | --- | --- |
| Manager | Are 42.96% handover workload & €2,471/day cost clear for staffing? | **Reviewed & revised (prioritised gap):** Added release-rule vs champion-choice note under Section 3 clarifying both cutoffs passed the observed 1% gate and v1 was chosen for its sub-1% upper CI bound (0.86% vs 1.17%), justifying +48 handovers/1,620 chats (+€74.93/day). |
| Regulator | Are synthetic data, SHA-256 lineage, Art. 50 disclosure & prohibited uses clear? | **Reviewed (limits clear):** Noted for production hardening: separate prototype vs future authenticated profile access, label Art. 50 disclosure as planned, and specify Postgres transcript retention/access. |
| Engineer on call | Can I execute & verify rollback at 3 a.m. from Section 6 alone? | **Reviewed (probe verified):** Delivery-options probe (0.9158) confirmed useful; noted for production hardening: add local environment preflight check and explicit stop/escalation condition if `/ready` or `/predict` fails. |
