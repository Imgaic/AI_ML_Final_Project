"""
과제 3: 죽도 방향 다듬기(SMOOTH_WINDOW) 창 크기 비교

본다 ① 흔들림: 죽도 끝 가속도 크기 평균 (m/s²). 특히 완전 슬로우 구간은 실제 움직임이 느려서 대부분 추정 잡음
     ② 치는 순간 유지: 1번째(보통 속도) 치기에서 죽도 끝 최고 속도와 그 시점
깊이 비율은 p1_2_post_processing.py의 DEPTH_SCALE 값을 그대로 쓴다.

실행: /opt/miniconda3/envs/ai_ml/bin/python assignment3_motion/compare_smoothing.py
"""
import os, sys, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FP = os.path.join(os.path.dirname(HERE), "final_project")
sys.path.insert(0, os.path.join(FP, "scripts"))
from p1_2_post_processing import create_shinai, DEPTH_SCALE  # noqa: E402

WINDOWS = [1, 3, 5, 7, 9]
FPS = 30
# 키포인트 인덱스 기준 구간 (손목 높이로 나눔)
SEG = {"1st (normal)": slice(0, 48), "2nd (slight slow)": slice(48, 96), "3rd (full slow)": slice(96, None)}

T = np.load(glob.glob(os.path.join(FP, "data", "processed", "Kendo*_target.npy"))[0])
tips = {w: create_shinai(T, depth_scale=DEPTH_SCALE, smooth_window=w)[:, 1] for w in WINDOWS}


def accel(x):
    return np.linalg.norm(x[2:] - 2 * x[1:-1] + x[:-2], axis=1) * FPS ** 2


def speed(x):
    return np.r_[0, np.linalg.norm(np.diff(x, axis=0), axis=1) * FPS]


print(f"DEPTH_SCALE = {DEPTH_SCALE}")
# 참고: "최고 속도"는 쓰지 않음. 1번째 치기의 최고 속도는 키포인트 43번(바로 뒤 영상 44프레임이 빠짐)에서
#       두 프레임치 움직임이 한 번에 잡혀 부풀려지고, 36번은 추정이 튄 값이라 치는 동작을 대표하지 못한다.
# 대신 ② 올려치는 구간(키포인트 5~22)이 얼마나 바뀌는지와 2.0 m를 넘는 시점을 본다.
UP = slice(5, 23)
print("창 | 흔들림(끝 가속도 평균): " + " / ".join(SEG) + " | 슬로우 흔들림(창1 대비) | 올려치기 변화 RMS | 2.0m 넘는 시점 | 36번 튐(높이)")
base_slow = accel(tips[1])[SEG["3rd (full slow)"]].mean()
for w in WINDOWS:
    a = accel(tips[w])
    acc_txt = " / ".join(f"{a[s].mean():6.1f}" for s in SEG.values())
    rms = np.sqrt(np.mean(np.sum((tips[w][UP] - tips[1][UP]) ** 2, axis=1)))
    cross = int(np.argmax(tips[w][:30, 1] > 2.0))
    print(f"{w:2d} | {acc_txt} | {a[SEG['3rd (full slow)']].mean() / base_slow * 100:5.1f}%"
          f" | {rms:.3f} m | {cross} | {tips[w][36, 1]:.2f} m")

# ---- 그림: 죽도 끝 높이 / 속도 (1번째 치기) ----
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
idx = np.arange(len(T))
s = SEG["1st (normal)"]
for w in WINDOWS:
    ax[0].plot(idx[s], tips[w][s, 1], label=f"window {w}")
    ax[1].plot(idx[s], speed(tips[w])[s], label=f"window {w}")
ax[0].set_title("shinai tip height (1st strike)"); ax[0].set_xlabel("keypoint frame"); ax[0].set_ylabel("m")
ax[1].set_title("shinai tip speed (1st strike)"); ax[1].set_xlabel("keypoint frame"); ax[1].set_ylabel("m/s")
ax[0].legend(); ax[1].legend()
plt.tight_layout()
out = os.path.join(HERE, "figures", "smoothing_compare.png")
plt.savefig(out, dpi=80)
print("saved:", out)
