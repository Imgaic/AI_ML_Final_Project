"""
과제 3: 죽도 깊이 비율(DEPTH_SCALE) 1.0 / 0.5 / 0.0 비교

기준: 영상(옆모습)에서 직접 잰 "죽도 길이 / 몸통 길이" (픽셀)
  - 죽도: 영상 프레임에 격자를 그려 끝과 자루 끝 위치를 눈으로 읽음
  - 몸통: MediaPipe 2D 좌표의 어깨 가운데 ~ 골반 가운데
  → 같은 비율을 3D 데이터의 화면 평면(x-y)에서 계산해 비교 (차이가 작을수록 영상과 비슷)
  - 비율이라서 카메라 줌·이동의 영향을 덜 받음
  - 14프레임은 죽도가 흐리고 끝이 화면 밖이라 제외

실행: /opt/miniconda3/envs/ai_ml/bin/python assignment3_motion/compare_depth_scale.py
"""
import os, sys, glob
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
# 그림 안 한글: 맑은 고딕 (~/Library/Fonts에 설치함)
_mg = os.path.expanduser("~/Library/Fonts/malgun.ttf")
if os.path.exists(_mg):
    font_manager.fontManager.addfont(_mg)
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False  # 맑은 고딕에 유니코드 빼기 기호가 없어 깨짐

HERE = os.path.dirname(os.path.abspath(__file__))
FP = os.path.join(os.path.dirname(HERE), "final_project")
sys.path.insert(0, os.path.join(FP, "scripts"))
from p1_2_post_processing import create_shinai  # noqa: E402

# 영상에서 잰 값 (영상 프레임 번호: (죽도 픽셀 길이, 몸통 픽셀 길이))
VIDEO_MEASURE = {
    0:   (363, 173),   # 중단 자세
    24:  (425, 189),   # 머리 위
    40:  (406, 201),   # 머리 위 (보통 속도 치기 직후)
    190: (365, 206),   # 완전 슬로우 구간
}
SCALES = [1.0, 0.5, 0.0]
CONN = [(11, 12), (12, 14), (14, 16), (11, 13), (13, 15), (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32)]

base = glob.glob(os.path.join(FP, "data", "raw_keypoints", "Kendo*.npz"))[0]
frames = np.load(base, allow_pickle=True)["data"][::33, 0].astype(int)  # 키포인트 i → 영상 프레임 번호
T = np.load(glob.glob(os.path.join(FP, "data", "processed", "Kendo*_target.npy"))[0])
torso = np.linalg.norm((((T[:, 11] + T[:, 12]) - (T[:, 23] + T[:, 24])) / 2)[:, :2], axis=1)
# 다듬기 전 단계의 비교라서 smooth_window=1 (다듬기 기본값 5가 섞이지 않게)
shinai = {s: create_shinai(T, depth_scale=s, smooth_window=1) for s in SCALES}

cap = cv2.VideoCapture(glob.glob(os.path.join(FP, "data", "raw_videos", "Kendo*.mp4"))[0])
video = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    video.append(f[:, :, ::-1])

# ---- 표 ----
print("영상 프레임 | 영상 | " + " | ".join(f"깊이 {s:.1f}" for s in SCALES))
diffs = {s: [] for s in SCALES}
for vf, (sh_px, to_px) in VIDEO_MEASURE.items():
    i = int(np.where(frames == vf)[0][0])
    ref = sh_px / to_px
    row = []
    for s in SCALES:
        v = shinai[s][i, 1] - shinai[s][i, 0]
        r = np.linalg.norm(v[:2]) / torso[i]
        diffs[s].append(abs(r - ref))
        row.append(f"{r:.2f}")
    print(f"{vf:10d} | {ref:.2f} | " + " | ".join(row))
print("평균 차이   |      | " + " | ".join(f"{np.mean(diffs[s]):.2f}" for s in SCALES))

# ---- 그림: 위 = 영상, 아래 3줄 = 깊이 비율별 옆모습 ----
cols = list(VIDEO_MEASURE)
fig, ax = plt.subplots(1 + len(SCALES), len(cols), figsize=(3.2 * len(cols), 3.2 * (1 + len(SCALES))))
for c, vf in enumerate(cols):
    i = int(np.where(frames == vf)[0][0])
    ax[0, c].imshow(video[vf]); ax[0, c].set_title(f"video frame {vf}"); ax[0, c].axis("off")
    for r, s in enumerate(SCALES, start=1):
        a, p, S = ax[r, c], T[i], shinai[s][i]
        for u, w in CONN:
            a.plot([p[u, 0], p[w, 0]], [p[u, 1], p[w, 1]], c="orange", lw=1.5)
        a.plot(S[:, 0], S[:, 1], c="red", lw=3)
        a.axhline(0, c="gray", lw=0.8)
        a.set_aspect("equal"); a.set_xlim(-1.4, 1.0); a.set_ylim(-0.1, 2.6)
        a.set_title(f"{ {1.0: 'z 그대로', 0.5: 'z 절반', 0.0: 'z 버림(평면)'}[s]}  ·  차이 {diffs[s][c]:.2f}", fontsize=9)  # 보고서 표와 같은 말로
plt.tight_layout()
out = os.path.join(HERE, "figures", "depth_scale_compare.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
plt.savefig(out, dpi=80)
print("saved:", out)
