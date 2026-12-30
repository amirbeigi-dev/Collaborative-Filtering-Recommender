"""Compare the C++ recommender with simple baselines on a MovieLens ratings.csv file.

Usage: python scripts/evaluate.py path/to/ratings.csv [path/to/recommender]
"""

import csv
import math
import random
import subprocess
import sys
from collections import defaultdict

SEEDS = (0, 1, 2)


def rmse(predicted, rows):
    return math.sqrt(sum((p - r) ** 2 for p, (_, _, r) in zip(predicted, rows)) / len(rows))


def evaluate(rows, binary, seed):
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    cut = int(len(rows) * 0.9)
    train, test = rows[:cut], rows[cut:]

    text = "train dataset\n" + "".join(f"{u} {i} {r}\n" for u, i, r in train)
    text += "test dataset\n" + "".join(f"{u} {i}\n" for u, i, _ in test)
    output = subprocess.run([binary], input=text, text=True, capture_output=True, check=True)
    predicted = [float(x) for x in output.stdout.split()]
    if len(predicted) != len(test):
        raise RuntimeError(f"expected {len(test)} predictions, got {len(predicted)}")

    overall = sum(r for *_, r in train) / len(train)
    by_user, by_item = defaultdict(list), defaultdict(list)
    for user, item, rating in train:
        by_user[user].append(rating)
        by_item[item].append(rating)

    def mean(groups, key):
        return sum(groups[key]) / len(groups[key]) if key in groups else overall

    # Averages pulled towards zero when there are few ratings behind them.
    damping = 5
    item_offset = {i: sum(r - overall for r in v) / (len(v) + damping) for i, v in by_item.items()}
    rest = defaultdict(list)
    for user, item, rating in train:
        rest[user].append(rating - overall - item_offset[item])
    user_offset = {u: sum(v) / (len(v) + damping) for u, v in rest.items()}

    return {
        "Global mean": rmse([overall] * len(test), test),
        "Item mean": rmse([mean(by_item, i) for _, i, _ in test], test),
        "User mean": rmse([mean(by_user, u) for u, _, _ in test], test),
        "User mean + item offset": rmse(
            [mean(by_user, u) + mean(by_item, i) - overall for u, i, _ in test], test
        ),
        "Damped user and item offsets": rmse(
            [overall + user_offset.get(u, 0) + item_offset.get(i, 0) for u, i, _ in test], test
        ),
        "This recommender": rmse(predicted, test),
    }


def main():
    binary = sys.argv[2] if len(sys.argv) > 2 else "build/recommender"
    with open(sys.argv[1], newline="") as f:
        rows = [(int(r["userId"]), int(r["movieId"]), float(r["rating"])) for r in csv.DictReader(f)]
    runs = [evaluate(rows, binary, seed) for seed in SEEDS]
    print(f"{len(rows)} ratings, 90/10 random split, mean RMSE over {len(SEEDS)} splits")
    for name in runs[0]:
        values = [run[name] for run in runs]
        print(f"{name:30s}{sum(values) / len(values):.3f}   ({min(values):.3f} to {max(values):.3f})")


if __name__ == "__main__":
    main()
