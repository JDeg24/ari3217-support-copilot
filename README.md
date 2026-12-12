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
python -m pip install -c requirements.txt -e '.[dev]'
python -m support_copilot.holdout
python -m support_copilot.compare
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
