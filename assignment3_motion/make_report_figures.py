"""
과제 3 보고서 그림 만들기
  fig_problem.png      : 1장 — 영상 프레임 + raw 옆모습 (확신도 낮은 관절은 빨간색)
  fig_before_after.png : 4장 — 영상 / raw / 바닥 맞추기 + 죽도(최종)

실행: /opt/miniconda3/envs/ai_ml/bin/python assignment3_motion/make_report_figures.py
"""
import os, glob
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FP = os.path.join(os.path.dirname(HERE), "final_project")
OUT = os.path.join(HERE, "figures")
CONN = [(11, 12), (12, 14), (14, 16), (11, 13), (13, 15), (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32)]

npz = np.load(glob.glob(os.path.join(FP, "data", "raw_keypoints", "Kendo*.npz"))[0], allow_pickle=True)["data"].astype(float)
frames = npz[::33, 0].astype(int)
VIS = npz[:, 5].reshape(-1, 33)
RAW = np.load(glob.glob(os.path.join(FP, "data", "processed", "Kendo*_raw.npy"))[0])
TGT = np.load(glob.glob(os.path.join(FP, "data", "processed", "Kendo*_target.npy"))[0])
SHI = np.load(glob.glob(os.path.join(FP, "data", "processed", "Kendo*_shinai.npy"))[0])

cap = cv2.VideoCapture(glob.glob(os.path.join(FP, "data", "raw_videos", "Kendo*.mp4"))[0])
video = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    video.append(f[:, :, ::-1])


def kp(vf):
    return int(np.where(frames == vf)[0][0])


def skeleton(ax, p, vis=None, color="orange"):
    for a, b in CONN:
        c = color
        if vis is not None and min(vis[a], vis[b]) < 0.5:
            c = "#d62728"
        ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], c=c, lw=2)
    ax.scatter(p[0, 0], p[0, 1], s=25, c="k", zorder=3)


def style(ax, ylo, yhi):
    ax.set_aspect("equal"); ax.set_xlim(-1.4, 0.9); ax.set_ylim(ylo, yhi)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#cccccc")


# ---------- 1장: 영상 + raw ----------
picks = [0, 19, 150]
fig, ax = plt.subplots(2, len(picks), figsize=(2.4 * len(picks), 6.2), gridspec_kw={"height_ratios": [1.25, 1]})
for c, vf in enumerate(picks):
    ax[0, c].imshow(video[vf]); ax[0, c].axis("off")
    ax[0, c].set_title(f"video frame {vf}", fontsize=10)
    i = kp(vf)
    skeleton(ax[1, c], RAW[i], VIS[i])
    style(ax[1, c], -1.0, 1.0)
    ax[1, c].set_title("raw (red: visibility < 0.5)", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_problem.png"), dpi=130)
plt.close()

# ---------- 4장: 영상 / raw / 최종 ----------
picks = [0, 19, 30, 190]
fig, ax = plt.subplots(3, len(picks), figsize=(2.4 * len(picks), 8.6), gridspec_kw={"height_ratios": [1.25, 1, 1]})
for c, vf in enumerate(picks):
    i = kp(vf)
    ax[0, c].imshow(video[vf]); ax[0, c].axis("off"); ax[0, c].set_title(f"video frame {vf}", fontsize=10)
    skeleton(ax[1, c], RAW[i]); style(ax[1, c], -1.0, 1.0)
    ax[1, c].axhline(0, c="#bbbbbb", lw=0.8)
    skeleton(ax[2, c], TGT[i]); style(ax[2, c], -0.1, 2.7)
    ax[2, c].plot(SHI[i, :, 0], SHI[i, :, 1], c="#d62728", lw=4)
    ax[2, c].axhline(0, c="#888888", lw=1)
    if c == 0:
        ax[1, 0].set_ylabel("before: raw", fontsize=10)
        ax[2, 0].set_ylabel("after: ground + shinai", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_before_after.png"), dpi=130)
plt.close()
print("saved fig_problem.png, fig_before_after.png")
