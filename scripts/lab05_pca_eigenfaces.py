"""Lab Activity 5: PCA & Eigenfaces with SVM Classification (Standalone Script).

Requirements:
    pip install numpy opencv-python matplotlib scikit-learn threadpoolctl

Examples:
    python lab05_pca_eigenfaces.py --dataset lfw --components 150 --classify --failures
    python lab05_pca_eigenfaces.py --dataset practice --components 60 --classify
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_lfw_people
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


def practice_faces():
    """Generate labeled synthetic face-like patterns for offline testing."""
    rng = np.random.default_rng(106)
    images, targets = [], []
    for identity in range(6):
        for _ in range(32):
            frame = np.full((50, 40), 34, dtype=np.uint8)
            x = 20 + int(rng.integers(-2, 3))
            y = 24 + int(rng.integers(-2, 3))
            cv2.ellipse(frame, (x, y), (11 + identity % 3, 15 + identity // 3),
                        0, 0, 360, 130 + identity * 11, -1)
            for direction in (-1, 1):
                cv2.circle(frame, (x + direction * (4 + identity % 3), y - 4),
                           2 + identity // 3, 48, -1)
            cv2.line(frame, (x, y - 1), (x + identity % 3 - 1, y + 4), 82, 2)
            cv2.ellipse(frame, (x, y + 6), (4 + identity % 3, 2 + identity // 3),
                        0, 0, 180, 40 + identity * 4, 1)
            noisy = frame.astype(np.float32) + rng.normal(0, 13, frame.shape) + rng.normal(0, 12)
            images.append(np.clip(noisy, 0, 255) / 255)
            targets.append(identity)
    return np.array(images, dtype=np.float32), np.array(targets), [f"Pattern {i + 1}" for i in range(6)]


def main():
    parser = argparse.ArgumentParser(description="Lab 5: PCA & Eigenfaces")
    parser.add_argument("--dataset", choices=["lfw", "practice"], default="lfw")
    parser.add_argument("--data-home", default="datasets")
    parser.add_argument("--components", type=int, default=150)
    parser.add_argument("--classify", action="store_true", help="Train and evaluate an RBF SVM")
    parser.add_argument("--failures", action="store_true", help="Save misclassified test samples")
    parser.add_argument("--output-dir", default="outputs/lab05")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.dataset == "lfw":
        dataset = fetch_lfw_people(data_home=args.data_home, min_faces_per_person=70, resize=0.4)
        images, targets, names = dataset.images, dataset.target, dataset.target_names
    else:
        images, targets, names = practice_faces()

    data = images.reshape(len(images), -1)
    x_train, x_test, y_train, y_test = train_test_split(
        data, targets, test_size=0.25, stratify=targets, random_state=42
    )
    count = min(args.components, len(x_train) - 1, data.shape[1])
    pca = PCA(n_components=count, whiten=True, svd_solver="randomized", random_state=42)
    train_vectors = pca.fit_transform(x_train)
    variance = np.cumsum(pca.explained_variance_ratio_)
    height, width = images.shape[1:]

    print(f"Dataset: {args.dataset} | Images: {len(images)} | Identities: {len(names)}")
    print(f"Split: {len(x_train)} train / {len(x_test)} test | PCA components: {count} ({variance[-1]:.1%} variance)")

    fig, axes = plt.subplots(1, min(6, count), figsize=(8, 2.2), layout="constrained")
    for idx, ax in enumerate(np.atleast_1d(axes)):
        ax.imshow(pca.components_[idx].reshape(height, width), cmap="gray")
        ax.set_title(f"PC {idx + 1}", fontsize=10)
        ax.axis("off")
    fig.savefig(out / "eigenfaces.png", dpi=125)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.4), layout="constrained")
    ax.plot(np.arange(1, count + 1), variance * 100, color="#087b69")
    ax.set(xlabel="Number of components", ylabel="Cumulative explained variance (%)", ylim=(0, 101))
    ax.grid(alpha=0.2)
    fig.savefig(out / "variance.png", dpi=125)
    plt.close(fig)

    if args.classify:
        clf = SVC(kernel="rbf", C=5, class_weight="balanced")
        clf.fit(train_vectors, y_train)
        preds = clf.predict(pca.transform(x_test))
        print(f"\nTest Accuracy: {accuracy_score(y_test, preds):.2%}\n")
        print(classification_report(y_test, preds, target_names=list(names), zero_division=0))

        if args.failures:
            wrong = np.flatnonzero(y_test != preds)[:6]
            if len(wrong):
                fig, axes = plt.subplots(1, len(wrong), figsize=(10, 2.6), layout="constrained")
                for idx, ax in zip(wrong, np.atleast_1d(axes)):
                    ax.imshow(x_test[idx].reshape(height, width), cmap="gray")
                    ax.set_title(f"True: {names[y_test[idx]]}\nPred: {names[preds[idx]]}", fontsize=7)
                    ax.axis("off")
                fig.savefig(out / "failures.png", dpi=125)
                plt.close(fig)

    print(f"Saved outputs to {out.resolve()}")


if __name__ == "__main__":
    main()
