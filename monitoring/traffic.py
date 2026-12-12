import argparse
import json
import time
from itertools import cycle
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np

from support_copilot.config import load_config
from support_copilot.data import load_support
from support_copilot.features import make_splits, render


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=float, default=5)
    parser.add_argument("--duration", type=float, default=300)
    parser.add_argument("--seed", type=int, default=3217)
    args = parser.parse_args()
    if args.rate <= 0 or args.duration <= 0:
        parser.error("--rate and --duration must be positive")

    config = load_config()
    data = load_support(config)
    splits, _ = make_splits(data, config)
    templates = (
        data.loc[splits["seen_test"], "question"]
        .drop_duplicates()
        .sample(frac=1, random_state=args.seed)
    )
    rng = np.random.default_rng(args.seed)
    questions = [render(template, rng) for template in templates]

    succeeded = failed = 0
    deadline = time.monotonic() + args.duration
    print(f"Replaying support questions for {args.duration:g}s at up to {args.rate:g}/s")

    for question in cycle(questions):
        started = time.monotonic()
        if started >= deadline:
            break

        request = Request(
            "http://localhost:8888/predict",
            data=json.dumps({"question": question}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=5) as response:
                response.read()
            succeeded += 1
        except (URLError, TimeoutError) as error:
            failed += 1
            if failed == 1:
                print(f"First request failure: {error}")

        time.sleep(max(0, 1 / args.rate - (time.monotonic() - started)))

    print(f"Done: {succeeded} succeeded, {failed} failed")


if __name__ == "__main__":
    main()