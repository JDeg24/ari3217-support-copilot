# ADR 001 · Release checks for the Support Copilot

Accepted for the local course exercise on 12 December 2026. Business targets are assumptions pending sign-off.

## Decision

Require **macro-F1 ≥ 0.920** across the 27 intents on the locked 3,402 K/Z questions. This preserves the supplied router's performance to roughly one percentage point and rounds down the lower end of its bootstrap interval. Use full precision for the comparison. The threshold is a regression tolerance derived from this baseline. It gives no guarantee on future traffic.

Bitext has no event timestamps. Task 15 specifies held-out keyword and typo styles. A chronological interpretation still needs lecturer clarification. Training, the two test files and the TF-IDF/logistic regression method stay fixed.

## Why accuracy alone can miss a failure

| On K/Z | Score | 95% bootstrap interval | Training majority baseline |
| --- | ---: | ---: | ---: |
| Accuracy | 0.9174 | 0.9083–0.9262 | 0.0285 |
| Macro-F1 | 0.9287 | 0.9203–0.9366 | 0.0021 |

The majority predictor uses the first tied training mode alphabetically, contact_customer_service. The intervals use 2,000 paired row resamples with seed 3217. Sampling confusion-cell counts with replacement is equivalent to resampling true and predicted label pairs. Repeated templates can make these intervals optimistic.

In a counterfactual stress test, misroute every correct delivery_options prediction and repair the same number of errors in other intents, largest classes first. All 89 delivery_options cases then fail. Accuracy stays at 0.9174 while macro-F1 falls to 0.8951. An accuracy gate accepting the original would accept this failure. Macro-F1 weights intents equally, although individual classes still need review. Reproduce with `python -m support_copilot.assessment` after installing the package.

## Customer outcomes and the handover decision

Keep the **1% wrong-answer cap** on all 1,620 golden conversations, at most 16 errors. Require at least half the contacts resolved to prevent a trivial hand-everything-over policy. This replaces the provisional 68.45% reproduction check. That operating point already exceeded the cap. A 50% resolution floor requires the bot to resolve at least one in two contacts and saves at least €1.74 per contact at the assumed €4 handover, €0.02 answer and €25 wrong-answer surcharge. This is a proposed service trade-off, independent of the router threshold. Retain zero tolerance for leaks, order exposures, unsafe references and failed probes.

The original validation cost rule chose confidence 0.76 and passed validation with 12 wrong answers in 1,543. It failed the golden test with 28 wrong in 1,620. Keep this failure as the first CI run.

Before evaluating alternatives, set the following policy. Continue to minimise the supplied validation cost on the same 50 cutoffs. Require a one-sided exact binomial upper limit below 1% with a Bonferroni correction across the grid. Use 95% simultaneous coverage for standard operation and 99% for a more conservative fallback. Reject if no cutoff qualifies. Both policies must independently pass the same release checks. Neither changes training. The limits are screening rules under a binomial assumption. Shared templates, balanced sampling and prior exposure to the benchmark preclude a population safety claim. Revisit the assumptions with a fresh audited sample.

## Verification

The [original policy](https://github.com/JDeg24/ari3217-support-copilot/actions/runs/48972401084)
failed the 1% limit. The [standard policy](https://github.com/JDeg24/ari3217-support-copilot/actions/runs/48972560894)
selected 0.90 and passed with 12 wrong and 960 resolved in 1,620. Resolution
fell from 70.49% to 59.26%. Both passing policies would fail the former
68.45% reproduction check. The fallback at 0.92 resolved 916 and answered
eight wrongly. The standard policy's 95% bootstrap interval for wrong answers
was 0.37%–1.17%, so the point estimate passing does not certify the true rate.
The fallback interval was 0.19%–0.86%. These describe synthetic conversations.

Tracked replay at commit `7ea1a80f9801b5532c19bf56fd0253db5c449191` in the
local support-copilot-entry-2 experiment used the following runs.

| Policy | Run ID |
| --- | --- |
| Original | `1236ec76ddd74ce7b305f3d5fbd04b39` |
| Standard | `5486aa8560d24780841b0aa070afd989` |
| Fallback | `9708c930390d49abb58526133d70cf94` |
