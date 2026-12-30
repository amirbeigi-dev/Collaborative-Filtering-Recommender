# Collaborative Filtering Recommender

Predicts how a user would rate an item from the ratings of people with similar taste. Written in C++17 with the standard library only.

## Results

[MovieLens latest-small](https://grouplens.org/datasets/movielens/latest/), 100,836 ratings from 0.5 to 5. Average error (RMSE, lower is better) over three random 90/10 splits:

| Method | RMSE |
| --- | ---: |
| Global mean | 1.046 |
| Item mean | 0.970 |
| User mean | 0.944 |
| User mean + item offset | 0.901 |
| Course version of this program | 0.888 |
| Damped user and item offsets | 0.866 |
| **This recommender** | **0.854** |

Most of the gain comes from the damped offsets, which are a simple method on their own. Looking at similar users then takes off another 1.4%. That second step needs enough ratings: on a random third of the same data it added nothing, and both scored 0.896.

The damping and shrinkage values were chosen on a part of the training data, not on these test ratings.

## How it works

1. Start from the average of all ratings. Add how far the item, and then the user, usually sits above or below it. Offsets based on few ratings are pulled towards zero.
2. Subtract that baseline from every rating. What is left is personal taste.
3. For a user and an item, look up only the people who rated that item.
4. Measure how similar each of them is to the user, and ignore weak matches (0.05 or less).
5. Add their weighted average to the baseline, moved less when the neighbours are few or weak.

The similarity divides by the length of each user's full rating vector, not only the shared items, so two people with little overlap get a low score.

## Build and run

```bash
cmake -B build && cmake --build build
ctest --test-dir build
```

The program reads both sets from standard input and prints one prediction per test row:

```bash
printf 'train dataset\n1 1 2\n1 2 4\n2 1 1\n2 2 3\n2 3 5\ntest dataset\n1 3\n' | ./build/recommender
# 4.076
```

To repeat the comparison, download `ratings.csv` from MovieLens and run:

```bash
python scripts/evaluate.py path/to/ratings.csv
```

## Team

Group project for CMP2003 at Bahçeşehir University, December 2024.

| Member | Part of the original program |
| --- | --- |
| Amirhossein Beigi | Main data structures, reading the training and test input |
| Barbod Borhani | User data structure, similarity function |
| Alper Aslanoglu | User means, normalisation, item index |
| Radin Akbari | Prediction |

Since the course, the code has been split into a library and a program, and tests and the MovieLens comparison were added. The course version subtracted only each user's average; the damped offsets and the shrinkage are new.

## License

The code is under the [MIT License](LICENSE). MovieLens data has its own terms.
