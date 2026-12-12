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