# Customer Segmentation

**Type:** Unsupervised Learning — Clustering
**Status:** ✅ Done

## Problem
Segment mall customers into meaningful groups using demographic and spending behavior — no target label; success is judged by cluster quality metrics and cross-algorithm agreement rather than accuracy.

## Models Tried
K-Means, Hierarchical (Agglomerative, Ward linkage), DBSCAN

## Approach
1. Scaled `Age`, `Annual Income`, and `Spending Score` with `StandardScaler` — required since K-Means/DBSCAN use Euclidean distance directly, and Income's much larger numeric range would otherwise dominate the distance calculation.
2. Chose `k` using both the Elbow Method (inertia) and Silhouette Score together, since inertia's "elbow" is often ambiguous alone.
3. Fit K-Means (`k=5`) and Hierarchical Clustering (Ward linkage, same `k`) — used as independent cross-checks against each other, since they use fundamentally different mechanisms (centroid distance vs. variance-minimizing merges).
4. Fit DBSCAN with an initial exploratory `eps=0.5`, then investigated its disagreement with the other two methods rigorously rather than dismissing it.
5. Diagnosed a visually "mixed" K-Means cluster by checking whether a feature not shown in the 2D scatter plot (`Age`) explained the apparent overlap.
6. Swept `eps` across a range, then used the principled k-distance graph method (not guesswork) to select `eps` properly.
7. Directly measured per-cluster nearest-neighbor density to confirm *why* DBSCAN disagreed with K-Means/Hierarchical, rather than treating it as an unexplained result.

## Key Concepts I Can Explain
K-Means algorithm mechanics (centroid assignment/update loop), Elbow Method vs Silhouette Score and why to use both, Hierarchical clustering and dendrograms, Ward linkage, DBSCAN (`eps`/`min_samples`, density-based clustering, noise points), the k-distance graph method for principled `eps` selection, why DBSCAN assumes locally uniform density and what happens when that assumption breaks, clustering in more dimensions than you can visualize in a 2D scatter plot

## Results

**K-Means and Hierarchical Clustering both independently recovered the same 5-segment structure** (4 income/spending corner groups + 1 dense center group) — strong evidence of genuine underlying structure, not an artifact of either algorithm.

**DBSCAN could not recover this structure at any tested `eps`:**

| eps | Clusters found | Noise points |
|---|---|---|
| 0.3 | 10 | 134 |
| 0.4 | 6 | 98 |
| 0.5 | 6 | 60 |
| 0.6 | 2 | 28 |
| 0.7 | 1 | 14 |
| 0.8 | 1 | 6 |

The principled k-distance graph method (not guesswork) pointed to `eps≈0.7-0.8` — squarely in the range that collapses everything into a single cluster.

**Root cause, confirmed numerically:**

| K-Means Cluster | Size | Avg. Nearest-Neighbor Distance |
|---|---|---|
| 4 | 47 | 0.226 (densest) |
| 1 | 54 | 0.265 |
| 2 | 40 | 0.269 |
| 3 | 39 | 0.356 |
| 0 | 20 | 0.424 (sparsest) |

## Key Finding

DBSCAN's failure here is not a tuning mistake — it's a genuine, evidence-backed limitation. The dataset's true clusters have meaningfully different densities (roughly a 90% difference in average nearest-neighbor distance between the densest and sparsest true cluster), which violates DBSCAN's core assumption of a single, globally-applicable neighborhood radius. An `eps` tight enough to keep the sparse corner groups separate is too tight to hold the dense center group together; an `eps` loose enough for the center group bridges the gaps between every other group, collapsing everything into one cluster. This was confirmed through two independent lines of evidence — the principled k-distance method, and direct per-cluster density measurement — rather than accepted from the visual disagreement alone.

**Next step if pursued further:** OPTICS (Ordering Points To Identify the Clustering Structure), a variable-density extension of DBSCAN designed specifically for this scenario.

## Debugging / Investigation Findings

1. **A visually "mixed" cluster wasn't a clustering error.** K-Means clustered on 3 features (`Age`, `Income`, `Spending Score`), but the 2D scatter plot only shows 2 of them — two points with similar Income/Spending but different Age can correctly land in different clusters while appearing to overlap in a 2D view. Confirmed by checking per-cluster Age distributions directly rather than assuming the plot told the whole story.
2. **Didn't accept a single result at face value.** When the initial `eps=0.5` DBSCAN run disagreed with K-Means/Hierarchical, the investigation didn't stop at "DBSCAN is worse" — it moved to a principled parameter-selection method (k-distance graph), and when that still didn't resolve the disagreement, to direct numeric evidence (density measurement) to explain *why*.

