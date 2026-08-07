# Antarctic Penguin Clustering

Unsupervised clustering of the Palmer Penguins dataset by physical measurements
alone (culmen/bill length, bill depth, flipper length, body mass) - species
labels are never seen by the model, only used afterward as a sanity check.

## Data

[Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/), 344
observations across three species (Adelie, Chinstrap, Gentoo) from three
islands in the Palmer Archipelago, Antarctica.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python cluster.py
```

Prints an inertia/silhouette/ARI table across k=2..7 and a cluster-vs-species
crosstab, and saves three plots:

- `elbow_silhouette.png` - inertia and silhouette score across candidate k
- `pca_clusters.png` - KMeans clusters projected onto the first 2 principal
  components (~88% of variance)
- `cluster_vs_species.png` - heatmap of clusters vs. true species, annotated
  with Adjusted Rand Index

## Why numeric features only

`island` and `sex` were tried as one-hot features alongside the four numeric
measurements. They hurt results on both fronts: the silhouette-optimal k
climbs to 6-7 with no biological meaning, and alignment with true species
drops from an ARI of ~0.80 down to ~0.40. So the final pipeline scales and
clusters on the four numeric measurements only, which also matches the
project's goal of grouping by physical measurements.

## What the sanity check shows

Silhouette score is maximized at k=2, not k=3, even though there are three
species. The two clusters split cleanly into Gentoo vs. everything else
(ARI 0.66) - Gentoo is by far the most morphologically distinct species, so
it dominates the geometric picture at low k. The elbow plot bends more
around k=3, and k=3 actually aligns much better with the real species labels
(ARI 0.79): Adelie and Chinstrap overlap more in raw measurement space, but
are still separable. This is a good illustration of why silhouette/elbow
should guide, not dictate, k - and why comparing against held-out labels
(when available) matters as a final check.
