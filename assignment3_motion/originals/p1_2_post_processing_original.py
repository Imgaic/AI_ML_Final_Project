import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#튀는 거 잡는다거나, 미디어파이프 자체에서 스무스한 솔루션 같은거 올려둔게 있음 -> 학습에 용이한 데이터로 만들어가기

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    # [기존] paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    # [변경] 순서가 실행마다 같도록 정렬 (인덱스 선택에 필요)
    paths = sorted(glob(f"{RAW_KEYPOINTS_DIR}/*.npz"))
    print(f"Found {len(paths)} raw keypoint files")

    processed_now = []  # [추가] 이번 실행에서 새로 처리한 영상 이름

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        OUTPUT_PATH = os.path.join(OUT_DIR, f"{base}_target.csv")

        # [추가] 결과 3개가 모두 있으면 건너뛰기
        #        (되돌리려면 이 if 블록 4줄을 주석 처리)
        if all(os.path.exists(p) for p in (raw_out_path, target_out_path, OUTPUT_PATH)):
            print(f"Skip (already processed) → {base}")
            continue

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        # [기존] raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")  → 위로 이동
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        # [기존] target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")  → 위로 이동
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        # [기존] OUTPUT_PATH = (
        # [기존]         os.path.join(OUT_DIR,
        # [기존]         f"{base}_target.csv")
        # [기존]     )  → 위로 이동
        export_unity_csv(target_seq,OUTPUT_PATH)

        processed_now.append(base)  # [추가]

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    # ---------------- [기존 시각화 코드] ----------------
    # vis = PoseViser(fps=30)
    # # raw = np.load("./data/processed/AWESOME_FOREHAND_TECHNIQUE_FROM_TAKUYA_KOMURA_#tennis_#shorts_target.npy")
    # # raw = np.load(raw_out_path)
    # raw = np.load(target_out_path)
    # print(raw.shape)
    # vis.play_sequence(raw)
    # ---------------------------------------------------

    # ---------------- [변경된 시각화 코드] ----------------
    # processed 폴더의 _target.npy 목록을 번호로 보여주고 번호로 고른다.
    targets = sorted(glob(os.path.join(OUT_DIR, "*_target.npy")))
    if not targets:
        print("시각화할 _target.npy 파일이 없습니다.")
        return

    print("\n시각화할 영상을 고르세요:")
    for i, t in enumerate(targets):
        name = os.path.basename(t).replace("_target.npy", "")
        mark = "  (new)" if name in processed_now else ""
        print(f"  [{i}] {name}{mark}")

    # 그냥 Enter → 이번에 새로 처리한 영상(없으면 마지막 번호)
    names = [os.path.basename(t).replace("_target.npy", "") for t in targets]
    default = names.index(processed_now[-1]) if processed_now else len(targets) - 1
    choice = input(f"번호 입력 (Enter = {default}, q = 종료): ").strip()
    if choice.lower() == "q":
        return
    if not choice.isdigit() and choice:
        print("숫자를 입력하세요.")
        return
    idx = int(choice) if choice else default
    if not 0 <= idx < len(targets):
        print(f"0 ~ {len(targets) - 1} 사이 번호를 입력하세요.")
        return

    vis = PoseViser(fps=30)
    raw = np.load(targets[idx])
    # raw = np.load(targets[idx].replace("_target.npy", "_raw.npy"))  # 보정 전 raw를 보고 싶을 때
    print(raw.shape)
    vis.play_sequence(raw)
    # ---------------------------------------------------


if __name__ == "__main__":
    main()
