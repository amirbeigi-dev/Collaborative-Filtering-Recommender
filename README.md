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
| **This recommender** | **0.888** |

It beat the strongest simple baseline by about 1.5%. It needs enough ratings to work with: on a random third of the same data, its error rose to 1.011 and the plain user mean did better, at 0.965.

## How it works

1. Subtract each user's average, so a strict and a generous user can be compared.
2. For a user and an item, look up only the people who rated that item.
3. Measure how similar each of them is to the user, and ignore weak matches (0.05 or less).
4. Add the weighted average of their opinions to the user's own mean.
5. With no usable neighbour, fall back to 70% user mean and 30% global mean.

The similarity is close to Pearson correlation. It divides by the length of each user's full rating vector, not only the shared items, so two people with little overlap get a low score.

## Build and run

```bash
cmake -B build && cmake --build build
ctest --test-dir build
```

The program reads both sets from standard input and prints one prediction per test row:

```bash
printf 'train dataset\n1 1 2\n1 2 4\n2 1 1\n2 2 3\n2 3 5\ntest dataset\n1 3\n' | ./build/recommender
# 5.0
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

Since the course, the code has been split into a library and a program, predictions are kept inside the rating scale, and tests and the MovieLens comparison were added.

## License

The code is under the [MIT License](LICENSE). MovieLens data has its own terms.
