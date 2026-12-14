
from itertools import combinations
from pathlib import Path
import csv
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# [기존] INPUT_DIR = ROOT / "data" / "raw_keypoints"  (클래스 폴더를 읽음)
# [변경] 라벨·원본 영상·채널은 출처 표에서, 관절은 p1_2가 만든 _target.npy에서 읽는다
TABLE = ROOT / "data" / "clip_sources.csv"
INPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "dataset"
# [추가] 실험 7: 새 사람들의 영상(출처 표의 use = "학습 추가")을 학습에만 더한 데이터셋.
# 검증·테스트는 위와 완전히 같고, 앞 실험의 데이터셋은 건드리지 않는다.
EXTRA_DIR = ROOT / "data" / "dataset_extra"

SEQ_LENGTH = 30
STRIDE = 15
# [기존] VAL_RATIO = 0.2
VAL_VIDEOS = 2      # [변경] 동작마다 검증에 쓸 영상 수 (10개 중 2개 = 20%)
MIN_VAL_CLIPS = 3   # [추가] 동작마다 검증 조각은 적어도 이만큼
SEED = 42

def load_raw_keypoints(path):
    if path.suffix == ".npy":
        # Processed keypoints: (T, 33, 3)
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        # Raw keypoints: (T * 33, 6)
        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        pts_seq = []

        for _, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)

        return np.array(pts_seq)

def create_sequences(motion):
    """
    motion: (T, 33, 3)
    return: (N, SEQ_LENGTH, 99)
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    return sequences


def create_shinai_sequences(shinai):
    """
    [추가] 실험 1: 가상 죽도 끝점을 관절과 똑같은 창으로 자른다.
    shinai: (T, 2, 3) = [자루 끝, 죽도 끝] → (N, SEQ_LENGTH, 3)
    자루 끝은 왼손목(15번 관절)과 같은 값이라 이미 X에 들어 있다. 새로 더할 것은 죽도 끝뿐이다.
    """
    tip = shinai[:, 1]
    return [tip[s:s + SEQ_LENGTH] for s in range(0, len(tip) - SEQ_LENGTH + 1, STRIDE)]


FACING_ANGLE = -90.0  # 맞출 방향(도). 학습 데이터에 가장 많은 옆모습


def body_angle(window):
    """30프레임 동안 몸이 향한 평균 각도(도). 오른쪽→왼쪽 어깨선과 골반선을 위에서 내려다본 각도."""
    d = np.concatenate([window[:, 11] - window[:, 12], window[:, 23] - window[:, 24]])[:, [0, 2]]
    d = (d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-8)).mean(axis=0)
    return np.degrees(np.arctan2(d[1], d[0]))


def align_facing(sequence):
    """
    [추가] 실험 2: 찍은 방향이 달라도 모두 같은 쪽을 보게 몸 전체를 수직축으로 돌린다.
    sequence: (SEQ_LENGTH, 99) → (SEQ_LENGTH, 99)
    - 창 하나에 각도 하나만 쓴다 (프레임마다 돌리면 허리를 칠 때 몸을 트는 움직임이 지워진다)
    - 좌우는 뒤집지 않는다 (검도는 오른손이 앞)
    - 라벨은 쓰지 않고, 학습·검증·테스트에 똑같이 적용한다
    """
    window = sequence.reshape(SEQ_LENGTH, 33, 3)
    a = np.radians(FACING_ANGLE - body_angle(window))
    out = window.copy()
    out[..., 0] = window[..., 0] * np.cos(a) - window[..., 2] * np.sin(a)
    out[..., 2] = window[..., 0] * np.sin(a) + window[..., 2] * np.cos(a)
    return out.reshape(SEQ_LENGTH, 99)


def hand_features(sequence):
    """
    [추가] 실험 3: 관절 전체 대신 두 손이 몸통을 기준으로 어디에 있는지만 남긴다.
    sequence: align_facing을 거친 (SEQ_LENGTH, 99) → (SEQ_LENGTH, 6)
    왼손·오른손 각각 [앞뒤, 높이, 좌우]. 기준점은 골반 중심, 단위는 몸통 길이(골반~어깨).
    방향을 -90도로 맞췄으므로 x축이 앞뒤, z축이 좌우다.
    """
    window = sequence.reshape(SEQ_LENGTH, 33, 3)
    hip = window[:, 23:25].mean(axis=1)
    shoulder = window[:, 11:13].mean(axis=1)
    torso = np.median(np.linalg.norm(shoulder - hip, axis=1))  # 창마다 하나 (프레임마다 흔들리지 않게)
    return ((window[:, 15:17] - hip[:, None]) / torso).reshape(SEQ_LENGTH, 6)


def tip_feature(sequence, tip):
    """
    [추가] 실험 8: 죽도 끝도 두 손과 똑같은 방식으로 바꾼다 (같은 각도로 돌리고, 골반 기준, 몸통 길이 단위).
    sequence: 방향을 맞추기 전의 (SEQ_LENGTH, 99), tip: (SEQ_LENGTH, 3) → (SEQ_LENGTH, 3)
    """
    window = sequence.reshape(SEQ_LENGTH, 33, 3)
    hip = window[:, 23:25].mean(axis=1)
    shoulder = window[:, 11:13].mean(axis=1)
    torso = np.median(np.linalg.norm(shoulder - hip, axis=1))
    d = (tip - hip) / torso
    a = np.radians(FACING_ANGLE - body_angle(window))
    return np.stack([d[:, 0] * np.cos(a) - d[:, 2] * np.sin(a), d[:, 1],
                     d[:, 0] * np.sin(a) + d[:, 2] * np.cos(a)], axis=1)


def channel_of(row):
    # "全日本剣道連盟 (해설)"과 "全日本剣道連盟 (공개 시범)"은 같은 채널
    return row["channel"].split(" (")[0]


def choose_val_channels(rows, rng):
    """
    [기존] 조각 파일을 무작위로 섞어 나눔 → 같은 영상이 학습·검증 양쪽에 들어갈 수 있음
    [변경] 채널을 통째로 나눔 → 같은 영상, 같은 사람이 양쪽에 들어가지 않음

    동작마다 검증 영상이 정확히 VAL_VIDEOS개가 되는 채널 조합을 모두 찾고,
    그중 하나를 SEED로 무작위로 고른다. (결과를 보고 고르지 않는다)
    """
    labels = sorted({r["label"] for r in rows})
    channels = sorted({channel_of(r) for r in rows})
    candidates = []
    for k in range(1, VAL_VIDEOS * len(labels) + 1):
        for combo in combinations(channels, k):
            picked = [r for r in rows if channel_of(r) in combo]
            if all(
                len({r["video"] for r in picked if r["label"] == c}) == VAL_VIDEOS
                and sum(r["label"] == c for r in picked) >= MIN_VAL_CLIPS
                for c in labels
            ):
                candidates.append(combo)
    if not candidates:
        raise RuntimeError("No channel combination satisfies the split rule.")
    print(f"Possible validation sets: {len(candidates)}")
    return set(candidates[rng.integers(len(candidates))])


def build_dataset(OUTPUT_DIR=OUTPUT_DIR, extra=False):
    print(f"\n===== {OUTPUT_DIR.name} =====")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    with open(TABLE, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if extra or r["use"] != "학습 추가"]
    rows = [r for r in rows if r["use"] != "테스트 (직접 촬영)"]  # 직접 찍은 영상은 p4_predict로만 평가한다
    labels = {c: i for i, c in enumerate(sorted({r["label"] for r in rows}))}

    trainval = [r for r in rows if r["use"] == "학습·검증"]  # "학습 추가"는 검증 후보가 아니다
    val_channels = choose_val_channels(trainval, rng)
    for r in rows:
        if r["use"] == "테스트":
            r["split"] = "test"
        elif r["use"] == "학습 추가":
            r["split"] = "train"
        else:
            r["split"] = "val" if channel_of(r) in val_channels else "train"

    # 같은 영상·같은 채널이 두 곳에 들어가지 않았는지 확인 (들어갔으면 멈춘다)
    for key in (lambda r: r["url"], channel_of):
        groups = {s: {key(r) for r in rows if r["split"] == s} for s in ("train", "val", "test")}
        for a, b in combinations(groups, 2):
            assert not groups[a] & groups[b], f"{a}/{b} overlap: {groups[a] & groups[b]}"

    split_info = []
    for split in ("train", "val", "test"):
        X, y = [], []
        S = []  # [추가] 죽도 끝. X와 같은 순서
        for r in (r for r in rows if r["split"] == split):
            motion = load_raw_keypoints(INPUT_DIR / f"{r['clip']}_target.npy")

            # TODO (Optional):
            # 1. Design custom input features from motion data
            #    (e.g., joint angles, distances, or velocities).
            sequences = create_sequences(motion)
            if not sequences:
                raise RuntimeError(f"Too short: {r['clip']}")
            X.extend(sequences)
            S.extend(create_shinai_sequences(np.load(INPUT_DIR / f"{r['clip']}_shinai.npy")))
            y.extend([labels[r["label"]]] * len(sequences))
            # 창마다 어느 조각의 몇 번째 프레임부터인지 남긴다 (실패 분석용)
            split_info += [
                {"split": split, "clip": r["clip"], "label": r["label"],
                 "video": r["video"], "channel": r["channel"], "start_frame": i * STRIDE}
                for i in range(len(sequences))
            ]

        np.save(OUTPUT_DIR / f"X_{split}.npy", np.asarray(X, dtype=np.float32))
        assert len(S) == len(X)
        np.save(OUTPUT_DIR / f"X_{split}_shinai.npy", np.asarray(S, dtype=np.float32))
        aligned = [align_facing(x) for x in X]
        np.save(OUTPUT_DIR / f"X_{split}_facing.npy", np.asarray(aligned, dtype=np.float32))
        np.save(OUTPUT_DIR / f"X_{split}_hands.npy", np.asarray([hand_features(x) for x in aligned], dtype=np.float32))
        np.save(OUTPUT_DIR / f"X_{split}_tip.npy", np.asarray([tip_feature(x, s) for x, s in zip(X, S)], dtype=np.float32))
        np.save(OUTPUT_DIR / f"y_{split}.npy", np.asarray(y, dtype=np.int64))
        print(f"\n{split}: X {np.asarray(X).shape}")
        for c in labels:
            part = [r for r in rows if r["split"] == split and r["label"] == c]
            print(f"  {c:5s} videos {len({r['video'] for r in part})}, clips {len(part)}, "
                  f"windows {sum(v == labels[c] for v in y)}")

    # [추가] 실험 5: 자르는 시점을 옮기려면 자르기 전 조각이 필요하다. 학습 조각만 이어 붙여 저장한다.
    train_clips = [r["clip"] for r in rows if r["split"] == "train"]
    motions = [load_raw_keypoints(INPUT_DIR / f"{c}_target.npy") for c in train_clips]
    np.savez_compressed(OUTPUT_DIR / "train_clips.npz", clips=np.array(train_clips),
                        lengths=np.array([len(m) for m in motions]),
                        motion=np.concatenate(motions).astype(np.float32))

    # [추가] 실험 8: 같은 순서로 이어 붙인 죽도 끝
    np.save(OUTPUT_DIR / "train_clips_tip.npy", np.concatenate(
        [np.load(INPUT_DIR / f"{c}_shinai.npy")[:, 1] for c in train_clips]).astype(np.float32))

    info = pd.DataFrame(split_info)
    info.insert(1, "index", info.groupby("split").cumcount())  # X_{split}.npy 안에서의 순서
    info.to_csv(OUTPUT_DIR / "split_info.csv", index=False, encoding="utf-8-sig")

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    print("\nValidation channels:", sorted(val_channels))
    print("Labels:", labels)


if __name__ == "__main__":
    build_dataset()
    build_dataset(EXTRA_DIR, extra=True)
