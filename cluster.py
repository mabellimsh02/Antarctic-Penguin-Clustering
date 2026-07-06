"""
Antarctic Penguin Clustering
============================
Can we group penguins into "types" using only body measurements - no species
label allowed - and then check afterward if those groups line up with the
real species (Adelie, Chinstrap, Gentoo)? This is unsupervised learning:
we never tell the model the answer, we just let it find structure in the
measurements and see how close it gets on its own.

Steps: load data -> clean it -> scale it -> pick a number of clusters ->
run KMeans -> visualize in 2D -> compare against real species as a check.

Species labels are only touched at the very end (steps 5-6, in choose_k's
diagnostic and compare_to_species) purely to grade the result - the
clustering itself never sees them.
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from palmerpenguins import load_penguins
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score

# Only physical measurements go into the clustering - see the note in main()
# for why island/sex were left out even though they're in the raw dataset.
NUMERIC_FEATURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
RANDOM_STATE = 42  # fixed seed so KMeans/PCA give the same result every run


def load_and_clean():
    """Step 1: load the raw dataset and drop rows with missing measurements.

    A handful of penguins have blank bill/flipper/mass values (a bird wasn't
    measured that day). KMeans can't handle NaNs, and there are only a few
    such rows, so the simplest safe fix is to drop them rather than guess
    values for a real animal.
    """
    df = load_penguins()
    df = df.dropna(subset=NUMERIC_FEATURES).reset_index(drop=True)
    return df


def choose_k(X, species, k_range=range(2, 8)):
    """Steps 3-4: figure out how many clusters (k) actually makes sense.

    Two label-free methods, run side by side:
    - Elbow method: as k grows, points sit closer to their own cluster
      center (inertia keeps dropping). We're looking for the "elbow" where
      adding more clusters stops helping much.
    - Silhouette score: measures how well-separated the clusters are
      (close to own cluster, far from others). Higher is better; we pick
      the k with the best score.

    ARI (Adjusted Rand Index) against the real species is also computed
    here for every k, but only to print as a curiosity - it plays no part
    in choosing k, since a real unsupervised pipeline wouldn't have species
    labels to peek at.
    """
    inertias, silhouettes, aris = [], [], []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X, km.labels_))
        aris.append(adjusted_rand_score(species, km.labels_))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(list(k_range), inertias, marker="o")
    axes[0].set(xlabel="k", ylabel="Inertia", title="Elbow Method")
    axes[1].plot(list(k_range), silhouettes, marker="o", color="darkorange")
    axes[1].set(xlabel="k", ylabel="Silhouette Score", title="Silhouette Score by k")
    fig.tight_layout()
    fig.savefig("elbow_silhouette.png", dpi=150)
    plt.close(fig)

    best_k = list(k_range)[silhouettes.index(max(silhouettes))]
    return (
        best_k,
        dict(zip(k_range, inertias)),
        dict(zip(k_range, silhouettes)),
        dict(zip(k_range, aris)),
    )


def plot_pca_clusters(X, labels, k):
    """Step 5b: draw the clusters in 2D so a human can eyeball them.

    We have 4 measurement columns, too many to plot directly. PCA (Principal
    Component Analysis) squashes them down to the 2 directions that capture
    the most variation in the data, so we can make a normal scatter plot
    and still see most of the real structure.
    """
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X)
    explained = pca.explained_variance_ratio_.sum()

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=labels, palette="deep", ax=ax)
    ax.set(
        xlabel="PC1", ylabel="PC2",
        title=f"KMeans Clusters (k={k}) in PCA Space - {explained:.0%} variance explained",
    )
    ax.legend(title="Cluster")
    fig.tight_layout()
    fig.savefig("pca_clusters.png", dpi=150)
    plt.close(fig)


def compare_to_species(df, labels):
    """Step 6: the sanity check - how well do our label-free clusters match
    the real species?

    A crosstab (cluster x species counts) shows this directly: if a cluster
    is "pure" (almost all one species), the model rediscovered something
    biologically real without ever being told the species. ARI summarizes
    the same idea as a single number from -1 (worse than random) to 1
    (perfect match).
    """
    crosstab = pd.crosstab(df["species"], labels, rownames=["species"], colnames=["cluster"])
    ari = adjusted_rand_score(df["species"], labels)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(crosstab, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(f"Cluster vs. Species (Adjusted Rand Index = {ari:.2f})")
    fig.tight_layout()
    fig.savefig("cluster_vs_species.png", dpi=150)
    plt.close(fig)

    return crosstab, ari


def main():
    df = load_and_clean()
    print(f"Loaded {len(df)} penguins after dropping rows with missing measurements.\n")

    # Step 2/3: scale the numeric features. KMeans measures distance between
    # points, and body_mass_g (thousands) would otherwise swamp bill_depth_mm
    # (tens) just because of its bigger numbers. StandardScaler puts every
    # feature on the same footing (mean 0, unit variance) before that happens.
    #
    # island/sex were tried too, one-hot encoded, but they made things worse:
    # silhouette's "best k" climbed to a meaningless 6-7, and alignment with
    # real species dropped from an ARI of ~0.80 to ~0.40. Left out here since
    # the goal is grouping by physical measurements, and they measurably hurt
    # that goal on this dataset.
    X = StandardScaler().fit_transform(df[NUMERIC_FEATURES])

    best_k, inertias, silhouettes, aris = choose_k(X, df["species"])
    print("k  | inertia    | silhouette | ARI vs. species (diagnostic only)")
    for k in inertias:
        print(f"{k:<3}| {inertias[k]:<11.1f}| {silhouettes[k]:<11.3f}| {aris[k]:.3f}")
    print(f"\nBest k by silhouette score: {best_k}\n")
    # best_k comes out to 2, not 3, even though there are 3 species: Gentoo is
    # so morphologically distinct that it dominates the geometry, so 2 clusters
    # (Gentoo vs. everyone else) is the cleanest label-free split. Adelie and
    # Chinstrap overlap more in raw measurements, so the algorithm doesn't
    # separate them on its own - that's a real finding, not a bug, and it's
    # why we don't override best_k with the species count just because we can
    # see it in this diagnostic. k=3 does track species better (ARI 0.79 vs.
    # 0.66), but picking it would mean quietly using the answer key.

    # Step 5a: fit the real, final clustering model at the chosen k.
    kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE).fit(X)
    labels = kmeans.labels_

    plot_pca_clusters(X, labels, best_k)

    crosstab, ari = compare_to_species(df, labels)
    print("Cluster vs. species crosstab:")
    print(crosstab)
    print(f"\nAdjusted Rand Index vs. true species labels: {ari:.3f}")
    print("\nSaved: elbow_silhouette.png, pca_clusters.png, cluster_vs_species.png")


if __name__ == "__main__":
    main()
