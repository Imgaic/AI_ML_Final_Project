# scripts/p4_predict.py
# 관절 파일(.npz)을 넣으면 머리(men)·손목(kote)·허리(do) 중 무엇인지 예측한다.
# [변경] 기말: 테니스 예시 → 검도, MLP → 최종 모델(실험 7의 1D-CNN)
#
# 사용: python scripts/p4_predict.py                                  ← data/test_keypoints의 조각 전부
#       python scripts/p4_predict.py data/test_keypoints/test_men_1.npz          ← 파일 지정
#       python scripts/p4_predict.py data/test_keypoints/test_men_1.npz --view   ← Unity용 CSV 저장 + Viser로 재생
import argparse
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch
import os

ROOT = Path(__file__).resolve().parent.parent

# 프로젝트 루트와 scripts 폴더 등록
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.viser_test import PoseViser
from importlib import import_module

# [기존] ActionMLP = import_module("p3_train_mlp").ActionMLP
# [변경] 최종 모델과, 학습 때 쓴 전처리 함수를 그대로 가져온다 (예측 때만 처리가 달라지는 일을 막으려고)
ActionCNN1D = import_module("p3_0_models").ActionCNN1D
p1_2 = import_module("p1_2_post_processing")
p2 = import_module("p2_create_dataset")

# [기존] MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
MODEL_PATH = ROOT / "checkpoints" / "exp7_more_people_seed42.pth"
LABEL_PATH = ROOT / "data" / "dataset_extra" / "labels.json"
TEST_DIR = ROOT / "data" / "test_keypoints"

SEQ_LENGTH = 30
STRIDE = 15


def load_motion(path):
    """
    .npz → 빠진 프레임 채우기 → 바닥 맞추기 → (T, 33, 3).  p1_2와 같은 순서, 같은 함수
    """
    raw = p1_2.load_raw_keypoints(str(path))
    raw = p1_2.fill_missing_frames(str(path), raw)
    return p1_2.create_height_corrected_target(raw)


def create_sequences(motion):
    """Convert (T, 33, 3) to (N, 30, 6): 방향을 맞춘 뒤 두 손의 위치만 남긴다 (p2와 같은 함수)."""

    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        aligned = p2.align_facing(clip.reshape(SEQ_LENGTH, 99))
        sequences.append(p2.hand_features(aligned))

    if not sequences:
        raise ValueError("Video is shorter than 30 detected frames.")

    return np.asarray(sequences, dtype=np.float32)

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    output: Unity-compatible CSV
    """
    rows = []

    T, n_bones, _ = motion.shape

    for t in range(T):
        for b in range(n_bones):
            x, y, z = motion[t, b]
            rows.append([t, b, x, y, z, 1.0])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame", "landmark",
            "x", "y", "z", "visibility"
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Unity CSV saved: {output_path}")

def load_model():
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    names = sorted(labels, key=labels.get)
    model = ActionCNN1D(channels=6, num_classes=len(labels), layers=3)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    return model, names


def predict(model, path):
    """돌려주는 값: 관절 (T,33,3), 창마다의 확률 (N,3)"""
    motion = load_motion(path)
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(create_sequences(motion))), dim=1).numpy()
    return motion, prob


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    files = args.files or sorted(TEST_DIR.glob("*.npz"))
    if args.view and len(files) != 1:
        parser.error("--view needs exactly one file")

    model, names = load_model()
    for path in files:
        motion, prob = predict(model, path)
        avg = prob.mean(axis=0)  # Average probabilities across all windows
        label = names[avg.argmax()]
        detail = "  ".join(f"{n} {p:.2f}" for n, p in zip(names, avg))
        print(f"{path.stem:20s} → {label:5s} ({detail})  frames {len(motion)}, windows {len(prob)}")

    if args.view:
        export_unity_csv(motion, ROOT / "data" / "output" / f"{path.stem}_{label}.csv")
        vis = PoseViser(fps=30)
        vis.server.gui.add_text("Predicted Action", initial_value=label, disabled=True)
        vis.server.gui.add_number("Confidence", initial_value=float(avg.max()), disabled=True)
        vis.play_sequence(motion)


if __name__ == "__main__":
    main()
