"""Animate the trained Random Forest: how test predictions settle as trees are added.

Run train.py first. Writes results/training.gif
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from features import engineer
from train import SEED, load_data

GREEN, ORANGE, BLUE, GREY = "#15803d", "#c2410c", "#1d4ed8", "#4b5563"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def to_image(fig):
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    plt.close(fig)
    return image


def save_gif(frames, path, ms=450, last_ms=3500):
    # One shared palette, built from a middle and the last frame, keeps colours stable.
    w, h = frames[-1].size
    both = Image.new("RGB", (w, 2 * h))
    both.paste(frames[len(frames) // 2], (0, 0))
    both.paste(frames[-1], (0, h))
    palette = both.quantize(200)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, optimize=True,
                   duration=[ms] * (len(frames) - 1) + [last_ms])


def main():
    bundle = joblib.load("models/credit_model.joblib")
    prep, forest = bundle["model"][:-1], bundle["model"][-1]
    X, y = load_data()
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    y_te = y_te.to_numpy()
    Z = prep.transform(engineer(X_te))
    Z = Z.toarray() if hasattr(Z, "toarray") else Z
    # A forest's score is the average of its trees, so partial averages are smaller forests.
    votes = np.array([t.predict_proba(Z)[:, 1] for t in forest.estimators_])
    score = votes.cumsum(0) / np.arange(1, len(votes) + 1)[:, None]
    auc = [roc_auc_score(y_te, s) for s in score]
    steps = [1, 2, 3, 4, 5, 7, 10, 14, 20, 28, 40, 55, 75, 100, 140, 200, 280, 400]
    jitter = np.random.default_rng(0).uniform(-0.3, 0.3, len(y_te))

    frames = []
    for k, n in enumerate(steps):
        fig, ax = plt.subplots(1, 2, figsize=(9.6, 5.4), dpi=100, width_ratios=[1.25, 1])
        fig.suptitle(f"Random Forest: {n} tree{'s' if n > 1 else ''}", x=0.03, ha="left", fontsize=18, weight="bold")
        for cls, color in [(0, GREEN), (1, ORANGE)]:
            m = y_te == cls
            ax[0].scatter(score[n - 1][m], cls + jitter[m], s=24, color=color, alpha=0.65, lw=0)
            ax[0].plot([score[n - 1][m].mean()] * 2, [cls - 0.38, cls + 0.38], color="black", lw=2.5)
        ax[0].axvline(bundle["threshold"], color=GREY, ls="--", lw=1.2)
        ax[0].text(bundle["threshold"] + 0.01, 1.46, "decision threshold", color=GREY, fontsize=9)
        ax[0].set(xlim=(-0.03, 1.03), ylim=(-0.5, 1.58), yticks=[0, 1], yticklabels=["good\nrisk", "bad\nrisk"],
                  xlabel="Predicted risk score", title="200 test applicants (black line: group average)")
        ax[1].plot(steps[:k + 1], [auc[s - 1] for s in steps[:k + 1]], color=BLUE, marker="o", ms=4, lw=2)
        ax[1].set(xscale="log", xlim=(0.9, 480), ylim=(0.5, 0.9), xlabel="Number of trees (log scale)",
                  title=f"Test ROC-AUC: {auc[n - 1]:.3f}")
        ax[1].set_xticks([1, 10, 100, 400], ["1", "10", "100", "400"])
        ax[1].grid(alpha=0.25)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        frames.append(to_image(fig))
    save_gif(frames, "results/training.gif", ms=600)
    print("AUC with 1, 10, 400 trees:", [round(auc[i - 1], 3) for i in (1, 10, 400)])


if __name__ == "__main__":
    main()
