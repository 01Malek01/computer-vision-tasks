"""Task 2: colour segmentation with K-means (implemented from scratch).

Every pixel is a point in RGB space. K-means groups the pixels into K clusters,
and every pixel is then painted with the mean colour of its cluster, so the
image is reduced to K dominant colours.

Run from any folder:
    python task2/task2.py                      # images/coffee.png, K = 3
    python task2/task2.py --k 5                # another number of colours
    python task2/task2.py --image photo.jpg --show

Results are saved in task2/results/:
    segmentation_k<K>.png   original, segmented image and colour shares
    k_comparison.png        the image segmented with several values of K
    elbow_curve.png         within-cluster error for K = 1..10
    cluster_colors.csv      RGB value, hex code and share of every cluster

Sample image: coffee.png from scikit-image's bundled sample images (CC0).
"""

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_IMAGE = HERE / "images" / "coffee.png"
RESULTS_DIR = HERE / "results"
K_COMPARISON = [2, 3, 4, 6, 8]
ELBOW_RANGE = range(1, 11)


def load_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def rgb_to_hex(color):
    return "#%02x%02x%02x" % tuple(int(v) for v in color)


def init_centers_pp(pixels, k, rng):
    """k-means++ seeding: each new center is chosen far from the existing ones."""
    centers = [pixels[rng.integers(len(pixels))]]
    closest = ((pixels - centers[0]) ** 2).sum(axis=1)
    for _ in range(1, k):
        total = closest.sum()
        if total > 0:
            idx = rng.choice(len(pixels), p=closest / total)
        else:  # every pixel already equals a center
            idx = rng.integers(len(pixels))
        centers.append(pixels[idx])
        closest = np.minimum(closest, ((pixels - pixels[idx]) ** 2).sum(axis=1))
    return np.array(centers, dtype=np.float64)


def assign(pixels, centers, chunk_size=200_000):
    """Label every pixel with its nearest center; also return the squared distances.

    Computed in chunks so that large images do not need a huge temporary array.
    """
    # |x - c|^2 = |x|^2 - 2 x.c + |c|^2, using a matrix product (fast)
    center_sq = (centers ** 2).sum(axis=1)
    labels = np.empty(len(pixels), dtype=np.intp)
    sq_dist = np.empty(len(pixels), dtype=np.float64)
    for start in range(0, len(pixels), chunk_size):
        block = pixels[start:start + chunk_size]
        block_sq = (block ** 2).sum(axis=1)
        distances = block_sq[:, None] - 2 * (block @ centers.T) + center_sq[None, :]
        nearest = distances.argmin(axis=1)
        labels[start:start + chunk_size] = nearest
        sq_dist[start:start + chunk_size] = np.maximum(distances[np.arange(len(block)), nearest], 0)
    return labels, sq_dist


def update_centers(pixels, labels, old_centers):
    """Move every center to the mean colour of its pixels.

    A center with no pixels assigned to it stays where it is.
    """
    k = len(old_centers)
    counts = np.bincount(labels, minlength=k)
    sums = np.stack(
        [np.bincount(labels, weights=pixels[:, c], minlength=k) for c in range(pixels.shape[1])],
        axis=1,
    )
    centers = old_centers.copy()
    used = counts > 0
    centers[used] = sums[used] / counts[used, None]
    return centers


def fit_kmeans(pixels, k, max_iterations=100, tol=1e-3, seed=10):
    """Run K-means. Returns (centers, labels, iterations, inertia).

    inertia is the sum of squared distances from each pixel to its center.
    """
    rng = np.random.default_rng(seed)
    centers = init_centers_pp(pixels, k, rng)

    for iterations in range(1, max_iterations + 1):
        labels, _ = assign(pixels, centers)
        new_centers = update_centers(pixels, labels, centers)
        shift = np.abs(new_centers - centers).max()
        centers = new_centers
        if shift < tol:
            break

    # final assignment, so the labels match the final centers
    labels, sq_dist = assign(pixels, centers)
    return centers, labels, iterations, sq_dist.sum()


def segment(image, k, max_iterations, seed):
    """Segment an RGB image into k colours. Clusters are sorted by size, largest first."""
    h, w, c = image.shape
    pixels = image.reshape(-1, c).astype(np.float64)
    centers, labels, iterations, inertia = fit_kmeans(pixels, k, max_iterations, seed=seed)

    counts = np.bincount(labels, minlength=k)
    order = np.argsort(-counts)
    order = order[counts[order] > 0]  # drop clusters that ended up empty
    rank = np.empty(k, dtype=np.intp)
    rank[order] = np.arange(len(order))
    labels = rank[labels]
    centers = centers[order]
    counts = counts[order]

    colors = np.clip(np.round(centers), 0, 255).astype(np.uint8)
    return {
        "k": k,
        "colors": colors,
        "shares": counts / counts.sum(),
        "segmented": colors[labels].reshape(h, w, c),
        "iterations": iterations,
        "inertia": inertia,
    }


def opencv_compactness(pixels32, k, seed):
    """Reference value from OpenCV's K-means; comparable to our inertia."""
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-3)
    compactness, _, _ = cv2.kmeans(pixels32, k, None, criteria, 1, cv2.KMEANS_PP_CENTERS)
    return compactness


def save_segmentation(image, result, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 1, 0.7]})
    axes[0].imshow(image)
    axes[0].set_title("Original")
    axes[1].imshow(result["segmented"])
    axes[1].set_title(f"K-means segmentation (K={result['k']})")
    for ax in axes[:2]:
        ax.axis("off")

    colors = result["colors"]
    x = np.arange(len(colors))
    axes[2].bar(x, result["shares"] * 100, color=colors / 255, edgecolor="black")
    axes[2].set_xticks(x, [rgb_to_hex(c) for c in colors], rotation=45)
    axes[2].set_ylabel("% of pixels")
    axes[2].set_title("Cluster colours")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def save_k_comparison(image, path, max_iterations, seed):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.ravel()
    axes[0].imshow(image)
    axes[0].set_title("Original")
    for ax, k in zip(axes[1:], K_COMPARISON):
        result = segment(image, k, max_iterations, seed)
        ax.imshow(result["segmented"])
        ax.set_title(f"K = {k}")
    for ax in axes:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def save_elbow_curve(pixels, path, max_iterations, seed):
    inertias = []
    for k in ELBOW_RANGE:
        _, _, _, inertia = fit_kmeans(pixels, k, max_iterations, seed=seed)
        inertias.append(inertia)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(list(ELBOW_RANGE), inertias, marker="o")
    ax.set_xlabel("Number of clusters K")
    ax.set_ylabel("Within-cluster sum of squares (inertia)")
    ax.set_title("Elbow curve")
    ax.set_xticks(list(ELBOW_RANGE))
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def save_colors_csv(result, path):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cluster", "R", "G", "B", "hex", "share_percent"])
        for i, (color, share) in enumerate(zip(result["colors"], result["shares"]), start=1):
            writer.writerow([i, *(int(v) for v in color), rgb_to_hex(color), f"{100 * share:.2f}"])


def parse_args():
    parser = argparse.ArgumentParser(description="Colour segmentation with K-means.")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE,
                        help="input image (default: task2/images/coffee.png)")
    parser.add_argument("--k", type=int, default=3, help="number of colours / clusters (default: 3)")
    parser.add_argument("--max-iter", type=int, default=100, help="maximum K-means iterations (default: 100)")
    parser.add_argument("--seed", type=int, default=10, help="random seed for initialisation (default: 10)")
    parser.add_argument("--show", action="store_true", help="also open the plots in a window")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be at least 1")
    return args


def main():
    args = parse_args()
    image = load_image(args.image)
    h, w, c = image.shape
    RESULTS_DIR.mkdir(exist_ok=True)

    result = segment(image, args.k, args.max_iter, args.seed)
    pixels32 = image.reshape(-1, c).astype(np.float32)
    reference = opencv_compactness(pixels32, args.k, args.seed)

    print(f"Image: {args.image} ({w}x{h}, {len(pixels32)} pixels)")
    print(f"K = {args.k}, iterations = {result['iterations']}")
    print(f"Within-cluster sum of squares: ours {result['inertia']:.4e}, OpenCV {reference:.4e}")
    print("Dominant colours (largest first):")
    for color, share in zip(result["colors"], result["shares"]):
        print(f"  {rgb_to_hex(color)}  RGB{tuple(int(v) for v in color)}  {100 * share:5.1f}%")

    figures = [
        save_segmentation(image, result, RESULTS_DIR / f"segmentation_k{args.k}.png"),
        save_k_comparison(image, RESULTS_DIR / "k_comparison.png", args.max_iter, args.seed),
        save_elbow_curve(pixels32.astype(np.float64), RESULTS_DIR / "elbow_curve.png", args.max_iter, args.seed),
    ]
    save_colors_csv(result, RESULTS_DIR / "cluster_colors.csv")

    print(f"Saved results to {RESULTS_DIR}")
    if args.show:
        plt.show()
    for fig in figures:
        plt.close(fig)


if __name__ == "__main__":
    main()
