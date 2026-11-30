"""
Task 2 (Optional): Recognize Real (Wild) Handwritten Digits

내 손글씨 이미지(my_digits/0.png ~ 9.png)를 불러와
  1) MNIST 형식으로 전처리하고
  2) ex2_mnist.py에서 학습해 저장한 최종 모델(실험 6)로 분류하고
  3) 원본 / 전처리 결과 / 예측을 함께 시각화한다.

비교용으로 "전처리 없이 28×28로 줄이기만 한 경우"도 같이 예측한다.

실행 (scripts 폴더에서):  python predict_handwriting.py
결과 그림:               results/handwriting_predictions.png
"""
import os
import glob

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DIGITS_DIR = os.path.join(HERE, "my_digits")
RESULTS_DIR = os.path.join(HERE, "results")
WEIGHTS_PATH = os.path.join(RESULTS_DIR, "conv2_pool_relu_dropout.pt")


# -------------------------
# 1. 모델 불러오기
# -------------------------
# .pt 파일에는 "가중치 숫자들"만 들어 있고 모델 구조는 없다.
# → 구조를 똑같이 다시 만든 뒤 가중치를 채워 넣는다.
#   (ex2_mnist.py의 실험 6과 층 구성이 한 줄이라도 다르면 불러올 때 에러가 난다)
def build_final_model():
    return nn.Sequential(
        nn.Flatten(),
        nn.Unflatten(1, (1, 28, 28)),
        nn.Conv2d(1, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Dropout(0.25),

        nn.Flatten(),
        nn.Linear(32 * 14 * 14, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, 10),
        nn.Softmax(dim=1)
    )


def load_model():
    model = build_final_model()
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
    model.eval()  # Dropout 끄기 (평가 모드)
    return model


# -------------------------
# 2. 전처리: 내 손글씨 → MNIST 형식
# -------------------------
# MNIST 규칙: 검은 배경에 흰 글씨, 숫자를 20×20 안에 맞추고,
#             무게중심이 28×28 가운데에 오도록 배치, 값은 0~1
def preprocess(path):
    img = Image.open(path).convert("L")           # ① 흑백(0~255)으로
    arr = np.array(img, dtype=np.float32)

    # ② 배경이 밝으면(흰 종이에 검은 글씨) 색 반전 → 검은 배경, 흰 글씨
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    if border.mean() > 127:
        arr = 255 - arr

    # ③ 숫자가 있는 부분만 잘라내기 (밝기 30 넘는 픽셀의 범위)
    ys, xs = np.where(arr > 30)
    if len(ys) == 0:
        raise ValueError(f"{path}: 글씨를 찾지 못함")
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # ④ 긴 쪽이 20픽셀이 되게 비율 유지하며 축소
    h, w = arr.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = Image.fromarray(arr.astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)
    small = np.array(small, dtype=np.float32)

    # ⑤ 28×28 검은 바탕 가운데에 붙이기
    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = small

    # ⑥ 무게중심(밝은 픽셀의 평균 위치)을 가운데(14, 14)로 이동
    ys, xs = np.indices(canvas.shape)
    total = canvas.sum()
    cy, cx = (ys * canvas).sum() / total, (xs * canvas).sum() / total
    dy = int(np.clip(round(14 - cy), -4, 4))
    dx = int(np.clip(round(14 - cx), -4, 4))
    canvas = np.roll(canvas, (dy, dx), axis=(0, 1))  # 여백이 4px 이상이라 넘어가는 부분 없음

    # ⑦ 0~1로 정규화 (학습 때 X / 255.0 과 같게)
    return canvas / 255.0


# 비교용: 전처리 없이 흑백 변환 후 28×28로 줄이기만
def naive_resize(path):
    img = Image.open(path).convert("L").resize((28, 28), Image.LANCZOS)
    return np.array(img, dtype=np.float32) / 255.0


# -------------------------
# 3. 분류
# -------------------------
def predict(model, image_28x28):
    x = torch.tensor(image_28x28, dtype=torch.float32).unsqueeze(0)  # (1, 28, 28): 배치 1장
    with torch.no_grad():
        probs = model(x)[0]
    pred = int(torch.argmax(probs))
    return pred, float(probs[pred])


# -------------------------
# 4. 시각화
# -------------------------
def main():
    model = load_model()
    paths = sorted(glob.glob(os.path.join(DIGITS_DIR, "*.png")))
    if not paths:
        print(f"이미지가 없습니다: {DIGITS_DIR}")
        return

    n = len(paths)
    fig, axes = plt.subplots(3, n, figsize=(1.6 * n, 6), squeeze=False)
    row_titles = ["Original", "Resize only", "Preprocessed"]
    correct = {"naive": 0, "pre": 0}
    labeled = 0

    for i, path in enumerate(paths):
        stem = os.path.splitext(os.path.basename(path))[0]
        label = int(stem) if stem.isdigit() else None  # 파일 이름 = 정답
        labeled += label is not None

        naive = naive_resize(path)
        pre = preprocess(path)
        naive_pred, naive_conf = predict(model, naive)
        pre_pred, pre_conf = predict(model, pre)

        if label is not None:
            correct["naive"] += naive_pred == label
            correct["pre"] += pre_pred == label

        print(f"{stem}: resize only → {naive_pred} ({naive_conf:.0%}) | "
              f"preprocessed → {pre_pred} ({pre_conf:.0%})")

        axes[0, i].imshow(Image.open(path).convert("L"), cmap="gray")
        axes[0, i].set_title(f"Actual: {label}" if label is not None else stem, fontsize=9)

        for row, (img, pred, conf) in ((1, (naive, naive_pred, naive_conf)),
                                       (2, (pre, pre_pred, pre_conf))):
            axes[row, i].imshow(img, cmap="gray")
            color = "black" if label is None else ("green" if pred == label else "red")
            axes[row, i].set_title(f"Pred: {pred} ({conf:.0%})", fontsize=9, color=color)

    for row in range(3):
        for i in range(n):
            axes[row, i].set_xticks([])
            axes[row, i].set_yticks([])
        axes[row, 0].set_ylabel(row_titles[row], fontsize=10)

    if labeled:
        summary = (f"Resize only: {correct['naive']}/{labeled}   |   "
                   f"Preprocessed: {correct['pre']}/{labeled}")
        fig.suptitle(f"My Handwritten Digits — Final model (Conv2 + Pool + Dropout)\n{summary}")
        print(summary)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "handwriting_predictions.png")
    plt.savefig(out, dpi=150)
    print(f"Saved → {out}")
    plt.show()


if __name__ == "__main__":
    main()
