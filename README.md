# Task 15 Support Copilot

## Run the Session 02 baseline

From `WorkingFolder`, run these commands in a Python 3.12+ environment.

```bash
python -m pip install -e .
support-train
```

## Run the notebooks

From `WorkingFolder`, install the notebook dependencies in the same Python environment.

```bash
python -m pip install -e '.[notebook]'
```

Open either notebook from `WorkingFolder`, select that environment as the kernel, and run all cells.

- [thin_client.ipynb](thin_client.ipynb) runs the packaged baseline and reports the held-out intent scores, router training time, and golden-set copilot outcomes.
- [entry1_task5.ipynb](entry1_task5.ipynb) compares agent handover with full automation on the golden test set and calculates the estimated daily cost of each option.

## Run the latest version with Docker Compose

The build uses `data/processed/15_bitext_support.parquet` from the baseline. Run `cp env.example .env` if `.env` is missing. Set `DB_PASSWORD` in `.env`.

```bash
docker compose up --build -d
```

## Check the Grafana dashboard with replay traffic

With the Docker Compose stack running, use the same local Python environment as the baseline. Run these commands from `WorkingFolder`.

```bash
curl --fail http://localhost:8888/health
python monitoring/traffic.py --rate 5 --duration 300
```

The script replays support questions from the test split to `POST /predict` at up to five requests per second for five minutes, then prints the number of successful and failed requests. Set `--rate` in requests per second and `--duration` in seconds.

## Entry 2 · Frozen evaluation

Use Python 3.14 and the pinned dependencies from the repository root.
On the migrated Mac, activate the separate environment with
`source .venv-macos/bin/activate`. Keep the old Linux environment separate.

```bash
make install
make freeze
make compare
make ci
```

The loader uses the local processed cache or prepares the v11 CSV from
[Bitext on Kaggle](https://www.kaggle.com/datasets/bitext/bitext-gen-ai-chatbot-customer-support-dataset)
(CDLA-Sharing-1.0). Keep the dataset and generated test files out of Git.
The holdout command reconstructs missing files under `data/frozen/` only
when their bytes match [the committed SHA-256 values](config/config.yaml).
It never replaces a changed file. Hashes cover UTF-8 pandas records JSON
in source or sampled order, without an index or trailing newline.
The golden test fingerprint begins with `a363075370295eec`.

Bitext has no timestamps. Task 15 Part B holds out keyword (K) and typo (Z)
questions. The freeze date records file creation only. The diary's request
for a chronological window still needs lecturer clarification.

Both fits use the same rendered questions, seeded TF-IDF and logistic regression.
The diagnostic 80/20 split stratifies all rows by intent and counts repeated
training questions in its test. Discard that model. For the gate, reserve 15%
of seen styles for diagnostics and halve K/Z by intent for validation and test.
Remove normalised training matches from all evaluation splits. Entry 2 also
removes validation matches to the frozen test before sampling up to 60
conversations per intent. The original `support-train` command reproduces
Entry 1 without this extra validation filter. Both use the same test rows.

### Local quality checks

Make targets run the source in `src/`. Run `make install` again after code changes to refresh the installed CLI. Run `make freeze` once for a fresh checkout. With the data available,
`make ci` runs lint, tests, validation and the quality gate in sequence.
Run `make validate` or `make gate` to investigate either stage. The gate
also validates inputs when run alone. Both commands refuse missing or
changed frozen files. The CSV hash is checked when the source is present.
The prepared data hash is always checked, including on cache-only systems.

The router and approved answers learn from the training partition. See
[ADR 001](docs/decisions/001-release-gate.md) for the comparison with accuracy,
the validation-only cutoff rule and the separate release limits. The gate
requires macro-F1 ≥ 0.920, resolution ≥ 50%, wrong answers ≤ 1% and zero
safety failures. Rates use all golden conversations as the denominator.
Missing files, changed hashes and quality failures have distinct Python exit
codes of 3, 2 and 1 respectively. Make returns its own nonzero code on failure.

[GitHub Actions](.github/workflows/ci.yml) runs the same sequence on pushes and
pull requests. Compare the [original failure](https://github.com/JDeg24/ari3217-support-copilot/actions/runs/48972401084)
with the [passing run](https://github.com/JDeg24/ari3217-support-copilot/actions/runs/48972560894).

## Entry 2 · Track and serve versions

From the repository root, activate the project environment. Install the
tracking client in that environment. Keep the full server isolated because
MLflow 3.17.2 requires an older PyArrow than the pinned project version.

```bash
python -m pip install -c requirements.txt '.[dev,tracking]'
python -m venv .venv-macos/tracker
.venv-macos/tracker/bin/python -m pip install mlflow==3.17.2
sh tracking-server.sh
```

The [local tracker](http://127.0.0.1:53217) stores its SQLite database and
artifacts under ignored `.tracking/`. Keep this directory to retain run
IDs, versions and aliases. On another platform set `MLFLOW_BIN` to the server
environment's mlflow executable. Keep the server running for the following
commands in a second terminal with the project environment active.

```bash
export PYTHONPATH="$PWD/src"
make freeze
make ci
python -m support_copilot.track random
python -m support_copilot.track original
python -m support_copilot.track fallback
python -m support_copilot.track standard
```

Each tracking command fits and logs one model. The random run is diagnostic.
The original policy reproduces the failed gate and exits 1 after logging.
The fallback and standard runs use a 99% and 95% validation screen respectively.
For each eligible run use the ID printed by the command. Register the fallback
first and the standard second. Registry numbers increase on subsequent runs.

```bash
python -m support_copilot.registry register "$FALLBACK_RUN_ID"
python -m support_copilot.registry register "$STANDARD_RUN_ID"
python -m support_copilot.registry show
python -m support_copilot.registry alias champion "$STANDARD_VERSION"
SUPPORT_MODEL_ALIAS=champion python -m uvicorn support_copilot.api:app --host 127.0.0.1 --port 53218
```

Check the served version in another terminal.

```bash
curl -fsS http://127.0.0.1:53218/ready
curl -fsS -H 'Content-Type: application/json' -d '{"question":"please help me with delivery options"}' http://127.0.0.1:53218/predict
```

Only the project owner moves `champion` after checking the gate and run lineage.
This is a procedural rule on the single-user tracker. To roll back, run
`python -m support_copilot.registry alias champion "$FALLBACK_VERSION"`,
restart the API and repeat both requests. The process resolves a single
version at startup and uses the associated run's approved answers, seeded
systems and cutoff. A registry load error stops startup. Without
`SUPPORT_MODEL_ALIAS`, the original file-based Entry 1 API remains available.

### Simulate an unseen policy

With the local tracker active, a clean checkout and a passing champion, run the
following from the project root. The plotting command uses the separate server
environment's Matplotlib installation.

```bash
export PYTHONPATH="$PWD/src"
python -m support_copilot.drift --output data/drift
.venv-macos/tracker/bin/python monitoring/plot_drift.py data/drift/champion_cutoff.csv data/drift/weekly
```

[Version 1 model card](docs/model_card.md) · [Weekly results](docs/weekly-drift.png)

The stress test removes check_refund_policy from router training and replays
600 conversations per simulated week, sampled with replacement from both
test pools. It uses the same stream for the notebook's 0.80 cutoff and the
champion's 0.92 cutoff. The registered model itself knows all 27 intents.
The missing topic appears in week 7 at 5%, rises to 10% and then reaches 15%.
Questions on that topic require a person in this scenario.

Input PSI compares the weekly proportions of questions with and without
the case-insensitive substring “refund” to the average mix in weeks 1–6.
Predicted-intent PSI tracks the router's output distribution separately.
Both add 0.0001 per bin, following the notebook. Macro-F1 averages over
true labels present each week, including the new intent from week 7.
All simulated contacts have labels. In operation an audit must supply them.

In the 0.92 replay, input PSI stayed below 0.006 before launch. A provisional
0.05 alert first fired in week 8 at 0.0512. The 0.10 output alert followed
in week 9 at 0.2310, alongside 12 wrong answers. The audit already showed
macro-F1 below 0.920 in week 7. A single keyword misses other topics and
spelling variants. The thresholds require calibration on fresh traffic.
MLflow run `b7f6d24749f240acba62654b10b90c31` records the simulation.

## Entry 3 · knowledge and context

[ADR 0001](docs/decisions/0001-knowledge.md) records the questions and model.
After `make install` and `make freeze`, run `make kg-check` or the full `make ci`.
The build reads training categories, the original handbook, approved slot rules,
group and policy settings and the versioned amendment in kg/release.json.
SHACL and three SPARQL checks protect the sorted N-Triples store. A passing
main run publishes that exact store with its SHA-256 on a new knowledge release.

To reproduce the frozen experiment use the kg-v1.0 checkout with the tracking
extra and local server described above. Run
`python -m support_copilot.ablation`. Read build/results.csv, build/paired.csv
and build/knowledge.json. The three runs use the same frozen K/Z conversations,
training-only library, predictions and Part B zero cutoff. This isolates context
before confidence screening. The operational gate and MLflow aliases stay unchanged.
Both retrieval modes allow two sections plus the same contact block. This differs
from the notebook where only the routed method received that block. Section hits
use the original true-intent mapping regardless of eventual handover.

On a reviewed change, increment the knowledge version, validate it on a PR
and verify the release after merge. Regenerate routes and the BM25 object from
the same checked graph. The in-memory index disappears with the process. There
are no stored embeddings. The graph experiment does not promote a serving model.
For rollback, rebuild in a clean checkout of the earlier tag, compare
`shasum -a 256 build/support.nt` with that release and recheck the affected fact.
Repeat at the current tag before using it again.
