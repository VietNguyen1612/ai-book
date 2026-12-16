[Back to chapter](README.md) | [Back to book](../../README.md)

# 6.2 Clustering and anomaly detection

K-means assigns each point to its nearest centroid and recomputes each centroid as the mean of its assigned points.

Not every question comes with labels. “What are customers complaining about this week?” and “Is something unusual happening?” are **unsupervised** questions: you look for structure in the data itself. Clustering groups similar tickets so analysts can read a handful of themes instead of thousands of messages. Anomaly detection highlights the tickets, or the hours, that do not fit any familiar pattern.

## Learning objectives

After this lesson you can:

- run k-means by hand and explain why it converges;
- choose k with the elbow method or silhouette scores, and know their limits;
- score anomalies by distance, with robust statistics that outliers cannot distort;
- turn clusters and anomalies into something a support lead can act on.

## K-means

Given points and a number of clusters k:

1. **Initialize** k centroids, for example by picking k points at random (k-means++ picks well-spread starting points).
2. **Assign** each point to its nearest centroid.
3. **Update** each centroid to the mean of its assigned points.
4. Repeat steps 2–3 until assignments stop changing.

Each step lowers (or leaves unchanged) the **inertia**, the sum of squared distances from points to their centroids, so the algorithm always stops. It may stop at a *local* optimum that depends on the initialization, so run it several times with different seeds and keep the lowest inertia.

For tickets, the points are usually embeddings from [lesson 6.1](embeddings-and-similarity.md), normalized so that Euclidean distance tracks cosine similarity.

## Worked example

For one-dimensional ticket durations 1, 2, 9 and 12, initial centers 1 and 9 give clusters (1, 2) and (9, 12). The next centers are 1.5 and 10.5. A distant point warrants inspection before you call it an incident.

Step by step:

| Iteration | Centroids | Assignment | New centroids | Inertia |
|---|---|---|---|---|
| 1 | 1, 9 | {1, 2}, {9, 12} | 1.5, 10.5 | — |
| 2 | 1.5, 10.5 | {1, 2}, {9, 12} | 1.5, 10.5 | 0.25 + 0.25 + 2.25 + 2.25 = 5 |

Assignments did not change in iteration 2, so k-means has converged: one cluster of quick tickets and one of slow tickets.

Now add one ticket that took **500** hours (a ticket that sat in a forgotten queue):

1. With centroids 1.5 and 10.5, the point 500 joins the second cluster, which becomes {9, 12, 500} with mean ≈ 173.7.
2. Reassign: 9 and 12 are now much closer to 1.5 than to 173.7, so they move. The clusters become {1, 2, 9, 12} and {500}.
3. New centroids are 6 and 500, and the assignment is stable.

A single extreme point has captured an entire cluster and merged the two real groups. K-means minimizes *squared* distances, so it is very sensitive to outliers. Either remove or cap outliers first, or treat them as the interesting finding they often are.

## Choosing k

- **Elbow method.** Plot inertia against k. Inertia always falls as k grows, so look for the point where adding clusters stops helping much.
- **Silhouette score.** For each point, compare its average distance to its own cluster (a) with the average distance to the nearest other cluster (b): s = (b − a) / max(a, b). Values near 1 mean well-separated clusters, and values near 0 mean overlapping ones.
- **Usefulness.** The best k is often the one whose clusters a support lead can name and act on. Read 10 tickets from each cluster. If two clusters have the same description, merge them. If one cluster has three themes, split it.

## Anomaly detection

An **anomaly** is a point that is far from typical data. Common scores:

- **Distance to the nearest centroid.** A ticket far from every cluster is unlike anything seen before, perhaps a new product or a new kind of fraud.
- **z-score.** (x − mean) / std. It is simple, but the mean and standard deviation are themselves pulled by outliers.
- **Robust z-score.** (x − median) / MAD, where MAD is the median absolute deviation. Outliers barely move the median, so this score stays reliable.

For the durations {1, 2, 9, 12, 500}: the mean is 104.8, the standard deviation (population) ≈ 197.7, and the z-score of 500 is only ≈ 2.0, not alarming. The median is 9, the absolute deviations are {8, 7, 0, 3, 491}, so the MAD is 7, and the robust score of 500 is (500 − 9) / 7 ≈ **70**, an unmistakable outlier.

### Anomalies in volume

Often the anomaly is not a single ticket but a *count*, such as 40 “login failed” tickets in an hour when the usual rate is 5. Compare each hour's count with the same hour in previous weeks and flag large robust deviations. Pair the alert with a cluster summary of the spike's tickets so that on-call engineers see *what* is happening, not just that something is.

## Worked interpretation: from clusters to action

Suppose weekly clustering of 3,000 ticket embeddings with k = 8 gives a cluster that was 2% of tickets last week and 11% this week. Reading a sample shows “charged after cancelling subscription”. That is a lead for the billing team to investigate a possible bug in cancellation, and a candidate new label for the router. Clustering does not explain the cause. It points humans at what to read.

## In Python

```python
import statistics


def kmeans_1d(points, centers, max_iter=10):
    for _ in range(max_iter):
        clusters = [[] for _ in centers]
        for p in points:
            nearest = min(range(len(centers)), key=lambda i: abs(p - centers[i]))
            clusters[nearest].append(p)
        new = [sum(c) / len(c) if c else centers[i] for i, c in enumerate(clusters)]
        if new == centers:
            break
        centers = new
    return centers, clusters


print(kmeans_1d([1, 2, 9, 12], [1, 9]))        # ([1.5, 10.5], [[1, 2], [9, 12]])
print(kmeans_1d([1, 2, 9, 12, 500], [1, 9]))   # ([6.0, 500.0], [[1, 2, 9, 12], [500]])


def robust_z(values):
    med = statistics.median(values)
    mad = statistics.median(abs(v - med) for v in values)
    return [round((v - med) / mad, 1) for v in values]


print(robust_z([1, 2, 9, 12, 500]))  # [-1.1, -1.0, 0.0, 0.4, 70.1]
```

## Common pitfalls

- **Unscaled features.** Euclidean distance is dominated by the largest-scale feature. Standardize or use normalized embeddings.
- **Treating clusters as ground truth.** Clusters are a lens, not labels. Different k, seeds or embeddings produce different groupings.
- **Ignoring outliers.** They distort k-means centroids and mean-based anomaly scores.
- **Alerting without context.** An anomaly score with no examples attached gets ignored.

## Key takeaways

- K-means alternates assigning points to the nearest centroid and moving centroids to their cluster means, which always converges, possibly to a local optimum.
- Choose k by combining inertia or silhouette scores with whether people can name and act on the clusters.
- Squared-distance methods are sensitive to outliers. Median-based scores stay robust.
- Anomalies are prompts for inspection, not conclusions.

## Check your understanding

1. What happens if you add a single duration of 500?
2. Run k-means on {1, 2, 3, 10} with k = 2, starting at centroids 1 and 2. Where does it converge?
3. Why does the ordinary z-score of 500 look modest in the five-point example?
4. A cluster suddenly doubles in size. List two explanations other than “customers have a new problem”.

<details markdown="1">
<summary>Answers</summary>

1. It joins the slow cluster and drags that centroid to about 174. On reassignment, 9 and 12 move to the fast cluster, leaving 500 alone in its own cluster with centroid 500 and merging the two genuine groups.
2. Start: {1} and {2, 3, 10}, so the centroids are 1 and 5. Next: 1 and 2 are nearer 1 (2 is 1 from centroid 1 and 3 from centroid 5), and 3 is exactly 2 from both. With ties going to the first centroid, the clusters are {1, 2, 3} and {10}, so the centroids are 2 and 10. This assignment is stable.
3. The outlier inflates both the mean (to 104.8) and the standard deviation (to about 198), so it hides itself. The median and MAD barely move.
4. A change in the embedding model or preprocessing, a new ticket form or template, a marketing email generating similar questions, a bot or spam source, or a change in which channels feed the ticket system.

</details>

*Last reviewed: 2026-12-16*

**Next** → [6.3 Contrastive learning](contrastive-learning.md)
