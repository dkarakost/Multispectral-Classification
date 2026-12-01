import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# copy your color_map_entries dictionary here
COLOR_MAP = {
    0: ("#D20000", "Artificial surfaces"),
    1: ("#FDD327", "Cultivated areas"),
    2: ("#239800", "Broadleaf tree cover"),
    3: ("#085E00", "Coniferous tree cover"),
    4: ("#F99627", "Herbaceous vegetation"),
    5: ("#8D8B00", "Moors and Heathland"),
    6: ("#956DFF", "Marshes"),
    7: ("#956DC4", "Peatbogs"),
    8: ("#9A9A9A", "Natural material surfaces"),
    9: ("#1445F9", "Water bodies"),
}
CMAP = ListedColormap([c for c, _ in COLOR_MAP.values()])


def plot_map(class_map, title, ax=None):
    """class_map is (height, width) with values 0-9."""
    if ax is None:
        ax = plt.gca()
    ax.imshow(class_map, cmap=CMAP, vmin=0, vmax=len(COLOR_MAP) - 1, interpolation="nearest")
    ax.set_title(title, pad=5)
    ax.axis("off")


def add_legend(fig, ncols=5):
    """Put the land cover legend at the bottom of an existing figure."""
    handles = [Patch(color=c, label=n) for c, n in COLOR_MAP.values()]
    fig.legend(handles=handles, ncols=ncols, loc="lower center", frameon=False)


def plot_confusion(cm, class_ids, title="Confusion matrix"):
    """cm should be the normalised matrix from evaluate.normalized_confusion."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_ids, yticklabels=class_ids)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.show()


def plot_class_balance(y_dict, title="Class distribution"):
    """y_dict e.g. {"Arnhem": y_train, "Renkum": y_val}. Log scale shows rare classes."""
    names = [name for _, name in COLOR_MAP.values()]
    n = len(names)
    plt.figure(figsize=(11, 6))
    width = 0.8 / len(y_dict)
    x = np.arange(n)
    i = 0
    for label, y in y_dict.items():
        share = np.bincount(y, minlength=n) / len(y) * 100
        plt.bar(x + i * width, share, width=width, label=label)
        i += 1
    plt.xticks(x + width * (len(y_dict) - 1) / 2, names, rotation=45, ha="right")
    plt.yscale("log")
    plt.ylabel("Share of pixels (%) [log scale]")
    plt.title(title)
    plt.legend()
    plt.tight_layout()

def rgb_image(image, low=2, high=98):
    """True-colour composite from a (bands, H, W) Sentinel-2 image (B4, B3, B2)."""
    rgb = np.stack([image[3], image[2], image[1]], axis=-1)  # B4, B3, B2
    lo, hi = np.percentile(rgb, (low, high))
    return np.clip((rgb - lo) / (hi - lo), 0, 1)