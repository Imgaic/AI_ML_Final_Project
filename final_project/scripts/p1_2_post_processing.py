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
TEST_KEYPOINTS_DIR = os.path.join(ROOT, "data", "test_keypoints")  # [추가] 기말: 테스트 조각도 똑같이 처리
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


# ---------------- [추가] 기말: 빠진 프레임 채우기 ----------------
def fill_missing_frames(npz_path, seq):
    """
    BlazePose가 사람을 놓친 프레임은 npz에 아예 없어서, 그대로 이으면 동작이 그만큼 빨라진다.
    빠진 프레임은 앞뒤로 잡힌 프레임 사이를 직선으로 이어 채운다. (T,33,3) → (T+빠진 수,33,3)
    맨 앞·맨 뒤가 빠진 경우는 기준이 될 한쪽이 없으므로 채우지 않는다.
    """
    frames = np.unique(np.load(npz_path, allow_pickle=True)["data"][:, 0].astype(int))
    all_frames = np.arange(frames[0], frames[-1] + 1)
    n_missing = len(all_frames) - len(frames)
    if n_missing == 0:
        return seq
    flat = seq.reshape(len(seq), -1).astype(float)
    filled = np.stack([np.interp(all_frames, frames, flat[:, k]) for k in range(flat.shape[1])], axis=1)
    print(f"Filled {n_missing} missing frame(s) → {os.path.basename(npz_path)}")
    return filled.reshape(len(all_frames), 33, 3)
# ----------------------------------------------------------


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


# ---------------- [추가] 과제 3: 가상 죽도 ----------------
# 죽도 길이: 성인 남성용 39번 = 약 120cm (규정은 나이·성별 기준의 계단식)
SHINAI_LENGTH = 1.20

# 죽도 방향의 깊이(z, 카메라 쪽) 성분을 얼마나 남길지
#   1.0 = BlazePose 깊이 그대로 (v1)
#   0.5 = 절반만 남김
#   0.0 = 깊이 제거 → "옆에서 찍어서 죽도가 화면과 나란하다"는 가정
# 옆에서 찍으면 두 손목이 화면에서 겹쳐 방향이 깊이 추정 오차에 휘둘림 → 줄인다
# (허리 치기는 실제로 깊이 방향 움직임이 있어 0이 정보를 지울 수 있음 → 기말에서 확인)
DEPTH_SCALE = 0.0

# 죽도 방향 다듬기(smoothing): 앞뒤 몇 프레임의 방향을 평균 낼지 (홀수)
#   1 = 다듬지 않음, 5 = 자기 자신 + 앞뒤 2프레임씩
# 손목의 작은 흔들림이 120cm 끝에서 커지는 것을 줄인다.
# 너무 크면 빠르게 내리치는 순간까지 둔해짐 → 1·3·5·7·9를 비교해서 고름 (compare_smoothing.py)
#   5: 완전 슬로우 구간 흔들림 52%로 감소, 7부터는 더 줄지 않고 올려치기가 1프레임 앞당겨짐
SMOOTH_WINDOW = 5


def smooth_along_time(x, window):
    """
    x: (T,3)  프레임별 값
    앞뒤 window//2 프레임씩의 이동 평균. 양 끝은 첫/마지막 값을 반복해서 채운다.
    """
    if window <= 1:
        return x
    pad = window // 2
    padded = np.concatenate([np.repeat(x[:1], pad, axis=0), x, np.repeat(x[-1:], pad, axis=0)])
    kernel = np.ones(window) / window
    return np.stack([np.convolve(padded[:, k], kernel, mode="valid") for k in range(x.shape[1])], axis=1)


def create_shinai(seq, length=SHINAI_LENGTH, depth_scale=DEPTH_SCALE, smooth_window=SMOOTH_WINDOW):
    """
    seq: (T,33,3)  바닥 맞추기까지 끝난 시퀀스
    Return shinai (T,2,3) = [자루 끝, 죽도 끝]

    검도에서는 왼손이 자루 끝, 오른손이 코등이 쪽을 잡는다.
    → 왼손목과 오른손목을 한 직선으로 잇고, 그 연장선 위에
      왼손목에서 죽도 길이만큼 떨어진 곳을 죽도 끝으로 찍는다.
    """
    LEFT_WRIST = 15
    RIGHT_WRIST = 16

    butt = seq[:, LEFT_WRIST]                  # (T,3) 자루 끝 = 왼손목
    direction = seq[:, RIGHT_WRIST] - butt     # (T,3) 왼손 → 오른손
    direction[:, 2] *= depth_scale             # [추가] 깊이 성분 줄이기 (v2)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True) + 1e-8  # 길이 1로 (줄인 뒤 다시 1.2 m가 되도록)

    # [추가] 방향 다듬기 (v3) → 평균 내면 길이가 1보다 짧아지므로 다시 1로
    direction = smooth_along_time(direction, smooth_window)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True) + 1e-8

    tip = butt + direction * length            # (T,3) 죽도 끝

    return np.stack([butt, tip], axis=1)       # (T,2,3)


def export_shinai_csv(shinai, motion, output_path):
    """
    [추가] Unity용 죽도 CSV
    shinai: (T,2,3) = [자루 끝, 죽도 끝]
    motion: (T,33,3) 몸통 길이 계산용

    Unity 캐릭터는 체형이 데이터와 달라서 좌표를 그대로 쓰면 손과 어긋난다.
    → 방향(단위 벡터)과 "죽도 길이 ÷ 몸통 길이"만 넘기고,
      Unity에서 캐릭터 왼손 위치 + 캐릭터 몸통 길이에 맞춰 그린다.
    columns: frame, dx, dy, dz, length_over_torso
    """
    direction = shinai[:, 1] - shinai[:, 0]
    length = np.linalg.norm(direction, axis=1, keepdims=True)
    direction = direction / (length + 1e-8)

    # 몸통 길이 = 왼어깨(11) ~ 왼골반(23), 영상 전체 평균 (Unity도 같은 두 뼈로 잰다)
    torso = np.linalg.norm(motion[:, 11] - motion[:, 23], axis=1).mean()
    ratio = float(length.mean() / torso)

    df = pd.DataFrame({
        "frame": np.arange(len(shinai)),
        "dx": direction[:, 0], "dy": direction[:, 1], "dz": direction[:, 2],
        "length_over_torso": ratio,
    })
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Unity shinai CSV saved: {output_path} (length/torso = {ratio:.2f})")
# ----------------------------------------------------------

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
    # [변경] 기말: 테스트 조각(test_keypoints)도 같은 처리를 거치게 함
    paths = sorted(glob(f"{RAW_KEYPOINTS_DIR}/*.npz")) + sorted(glob(f"{TEST_KEYPOINTS_DIR}/*.npz"))
    print(f"Found {len(paths)} raw keypoint files")

    processed_now = []  # [추가] 이번 실행에서 새로 처리한 영상 이름

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        OUTPUT_PATH = os.path.join(OUT_DIR, f"{base}_target.csv")
        shinai_out_path = os.path.join(OUT_DIR, f"{base}_shinai.npy")  # [추가] 과제 3
        shinai_csv_path = os.path.join(OUT_DIR, f"{base}_shinai.csv")  # [추가] 과제 3, Unity용

        # [추가] 결과가 모두 있으면 건너뛰기
        #        (되돌리려면 이 if 블록 4줄을 주석 처리)
        # [기존] if all(os.path.exists(p) for p in (raw_out_path, target_out_path, OUTPUT_PATH)):
        if all(os.path.exists(p) for p in (raw_out_path, target_out_path, OUTPUT_PATH, shinai_out_path, shinai_csv_path)):
            print(f"Skip (already processed) → {base}")
            continue

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_seq = fill_missing_frames(path, raw_seq)  # [추가] 기말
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

        # ---------------------------------------
        # [추가] 3) 가상 죽도 (과제 3)
        #        관절 33개 파일은 그대로 두고 따로 저장 → (T,2,3)
        # ---------------------------------------
        shinai_seq = create_shinai(target_seq)
        np.save(shinai_out_path, shinai_seq)
        print(f"Saved shinai → {shinai_out_path}")
        export_shinai_csv(shinai_seq, target_seq, shinai_csv_path)  # [추가] Unity용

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

    # [기존] vis = PoseViser(fps=30)
    vis = PoseViser(fps=30, grid_size=3.0)  # [변경] 좌우로 옮긴 두 결과가 모두 바닥 격자 위에 오도록
    raw = np.load(targets[idx])
    # raw = np.load(targets[idx].replace("_target.npy", "_raw.npy"))  # 보정 전 raw를 보고 싶을 때
    print(raw.shape)
    # [기존] vis.play_sequence(raw)
    # [추가] 과제 3: 죽도까지 같이 그리기
    shinai = np.load(targets[idx].replace("_target.npy", "_shinai.npy"))
    print(shinai.shape)
    # vis.play_sequence_with_shinai(raw, shinai)   # 결과만 볼 때
    # [추가] 전후 나란히: 왼쪽 raw(후처리 전) / 오른쪽 바닥 맞추기 + 죽도
    before = np.load(targets[idx].replace("_target.npy", "_raw.npy"))
    vis.play_two_sequences_with_shinai(before, raw, shinai)
    # ---------------------------------------------------


if __name__ == "__main__":
    main()
