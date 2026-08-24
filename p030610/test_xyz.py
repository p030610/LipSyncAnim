import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import random


# ---------- 工具函数 ----------

def rms_scale(X, eps=1e-8):
    return np.sqrt(np.mean(np.sum(X**2, axis=1))) + eps


def shift_and_scale_to_template(raw, template):
    """
    Only shift + uniform scale (no rotation)
    """
    raw_mean = raw.mean(axis=0)
    tpl_mean = template.mean(axis=0)

    raw_c = raw - raw_mean
    tpl_c = template - tpl_mean

    s_raw = rms_scale(raw_c)
    s_tpl = rms_scale(tpl_c)

    scale = s_tpl / s_raw

    raw_ss = raw_c * scale + tpl_mean
    return raw_ss, scale


def print_stats(name, X):
    print(f"{name:14s} | "
          f"mean(z)={X[:,2]: .6f}".replace('[','').replace(']',''))


def print_z_stats(name, X):
    print(f"{name:14s} | "
          f"std(z)={X[:,2].std(): .6f}  "
          f"min(z)={X[:,2].min(): .6f}  "
          f"max(z)={X[:,2].max(): .6f}")


def plot_planes(ss, template, title=""):
    fig, ax = plt.subplots(1, 3, figsize=(21, 6))

    # -------- XY --------
    ax[0].scatter(ss[:,0], ss[:,1],
                  c="red", s=35, alpha=0.85, label="Shift+Scale")
    ax[0].scatter(template[:,0], template[:,1],
                  facecolors="none", edgecolors="blue",
                  s=150, alpha=0.65, label="Template")
    ax[0].set_title(f"{title}  XY")
    ax[0].axis("equal")
    ax[0].invert_yaxis()
    ax[0].legend()

    # -------- XZ --------
    ax[1].scatter(ss[:,0], ss[:,2],
                  c="red", s=35, alpha=0.85)
    ax[1].scatter(template[:,0], template[:,2],
                  facecolors="none", edgecolors="blue",
                  s=150, alpha=0.65)
    ax[1].set_title(f"{title}  XZ")
    ax[1].axis("equal")

    # -------- YZ --------
    ax[2].scatter(ss[:,1], ss[:,2],
                  c="red", s=35, alpha=0.85)
    ax[2].scatter(template[:,1], template[:,2],
                  facecolors="none", edgecolors="blue",
                  s=150, alpha=0.65)
    ax[2].set_title(f"{title}  YZ")
    ax[2].axis("equal")

    plt.tight_layout()
    plt.show()


# ---------- 主流程 ----------

def main():
    template_path = "standard_face_40.npy"
    npy_dir = Path("landmarks_npy")

    template = np.load(template_path).reshape(-1, 3).astype(np.float64)

    all_files = list(npy_dir.rglob("*.npy"))
    if not all_files:
        raise RuntimeError("No landmark npy found")

    target = random.choice(all_files)
    raw = np.load(target).reshape(-1, 3).astype(np.float64)

    ss, scale = shift_and_scale_to_template(raw, template)

    print(f"\n=== Testing file: {target.name} ===")
    print(f"Uniform scale factor applied: {scale:.6f}")

    print("\n--- Z statistics (comparable scale) ---")
    print_z_stats("Shift+Scale", ss)
    print_z_stats("Template", template)

    plot_planes(ss, template, title=target.name)


if __name__ == "__main__":
    main()
