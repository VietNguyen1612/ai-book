[Back to chapter](../README.md) | [Back to book](../../../README.md)

# Chapter 6 lab — Representation Learning

This lab has a short Python exercise, a similarity-and-clustering problem set and a design exercise. Budget about 60–90 minutes.

## Python exercise

Implement `nearest(points, center)` in [hw_nearest.py](hw_nearest.py). Return the closest number to center from a nonempty list. Keep the first tie.

Run the examples from the repository root with Python 3.11 or later.

```sh
python3 chapters/06-representation-learning/homework/hw_nearest.py
```

Replace the starter exception and add a fourth test of your own.

### What a complete solution handles

- Distance is absolute difference, so points below and above the center are treated alike.
- On a tie, the point that appears **first** in the list wins (`nearest([5, 3], 4)` returns `5`).
- Negative numbers work.

### Hints

<details markdown="1">
<summary>Hint</summary>

`min(points, key=lambda p: abs(p - center))` returns the first minimal element, which handles ties as required.

</details>

### Stretch goals

1. Generalize to vectors: `nearest_vector(points, center)` using Euclidean distance.
2. Use `nearest` to write the assignment step of k-means, `assign(points, centers)`, returning the index of the nearest center for each point.
3. Write `kmeans(points, centers)` that alternates `assign` and centroid updates until nothing changes, and test it on the lesson's example.

## Similarity and clustering problems

1. Compute the cosine similarity between (1, 2, 2) and (2, 1, 2).
2. For query (0, 1) and documents A = (0, 5), B = (1, 1) and C = (0, 0.5), rank the documents by dot product and by cosine similarity.
3. Run k-means on durations {2, 4, 10, 12, 30} with k = 2 and initial centroids 2 and 12. Show each iteration.
4. Compute the robust z-score of 30 in that set.

<details markdown="1">
<summary>Answers</summary>

1. Dot = 2 + 2 + 4 = 8. Both lengths are 3. Cosine = 8 / 9 ≈ **0.89**.
2. Dot: A (5), B (1), C (0.5). Cosine: A and C tie at 1.0, and B ≈ 0.71. Cosine ignores the length difference between A and C.
3. Iteration 1: {2, 4} and {10, 12, 30}, so the centroids are 3 and ≈ 17.33. Iteration 2: 10 is 7 from 3 and 7.33 from 17.33, so it moves. The clusters are {2, 4, 10} and {12, 30}, with centroids ≈ 5.33 and 21. Iteration 3: 12 is 6.67 from 5.33 and 9 from 21, so it moves. The clusters are {2, 4, 10, 12} and {30}, with centroids 7 and 30. Iteration 4: stable.
4. The median is 10. The absolute deviations are {8, 6, 0, 2, 20}, so the MAD is 6. The robust z-score is (30 − 10) / 6 ≈ **3.3**.

</details>

## Design exercise

Find related tickets even when customers use different words. Explain your decision using a concrete ticket and one case where your approach could fail.

Write half a page that covers:

1. **Use case.** De-duplication, “similar resolved tickets” for agents, or theme discovery. Pick one.
2. **Representation.** Which embedding model you would try, which similarity function, and how long inputs are handled.
3. **Evaluation.** How you would label 100–200 examples and which metric you would report.
4. **A concrete pair** of tickets with no shared keywords that your system should match, and a pair that looks similar but must *not* match.
5. **Failure case.** For example, a new product name the embedding model has never seen, or two policies that differ only by region or date.

**Next** → [7.1 Tokenization and context](../../07-transformers-and-language-models/tokenization-and-context.md)
