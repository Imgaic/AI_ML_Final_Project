# scripts/p3_2_learning_curve.py
# 학습에 쓰는 사람(채널) 수를 바꾸면 검증 점수가 어떻게 달라지는지 본다.
# "데이터를 더 모으면 좋아질까?"를 영상을 모으기 전에 짐작해 보는 실험.
#
# 모델은 실험 6의 3겹 CNN + 증강. 검증 데이터는 항상 같고, 테스트는 읽지 않는다.
# 사람이 적어도 학습 횟수(에포크 30 × 창 71개)는 똑같이 맞춘다. 그래야 사람 수의 효과만 남는다.
#
# 사용: python scripts/p3_2_learning_curve.py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from p3_1_run_experiment import (
    ROOT, DATA_DIR, BATCH_SIZE, EPOCHS, LEARNING_RATE, HandAugmenter, load, make_model,
)

FRACTIONS = [0.25, 0.5, 0.75, 1.0]
REPEATS = 20


def pick_channels(info, fraction, rng):
    """채널을 무작위로 고른다. 세 동작이 모두 들어갈 때까지 다시 뽑는다."""
    channels = sorted(info["person"].unique())
    k = round(len(channels) * fraction)
    while True:
        chosen = set(rng.choice(channels, k, replace=False))
        if info[info["person"].isin(chosen)]["label"].nunique() == 3:
            return chosen


def main():
    info = pd.read_csv(DATA_DIR / "split_info.csv", encoding="utf-8-sig")
    info = info[info["split"] == "train"].reset_index(drop=True)
    info["person"] = info["channel"].str.split(" (", regex=False).str[0]
    Xt, yt = load("train", "hands")
    Xv, yv = load("val", "hands")
    n = len(yt)

    rows = []
    for fraction in FRACTIONS:
        for seed in range(42, 42 + REPEATS):
            rng = np.random.default_rng(seed)
            chosen = pick_channels(info, fraction, rng)
            keep = np.flatnonzero(info["person"].isin(chosen))
            torch.manual_seed(seed)
            augment = HandAugmenter(seed)
            model = make_model("cnn", Xt, layers=3)
            optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
            criterion = nn.CrossEntropyLoss()
            accs, recalls = [], []
            for _ in range(EPOCHS):
                # 고른 창을 되풀이해 항상 n개를 채운다. 증강은 매번 새로 하므로 같은 값이 아니다.
                parts, need = [], n
                while need > 0:
                    parts.append(augment()[keep][:need] if need < len(keep) else augment()[keep])
                    need -= len(keep)
                idx = np.concatenate([keep] * len(parts))[:n]
                if len(parts) > 1 and n % len(keep):  # 마지막에 잘린 부분이 한 동작에 몰리지 않게
                    tail = rng.permutation(len(keep))[: n % len(keep)]
                    parts[-1] = augment()[keep][tail]
                    idx[-len(tail):] = keep[tail]
                X, y = torch.cat(parts), yt[idx]
                order = torch.randperm(n)
                model.train()
                for s in range(0, n, BATCH_SIZE):
                    b = order[s:s + BATCH_SIZE]
                    optimizer.zero_grad()
                    criterion(model(X[b]), y[b]).backward()
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    pred = model(Xv).argmax(1)
                accs.append((pred == yv).float().mean().item())
                recalls.append([(pred[yv == c] == c).float().mean().item() for c in range(3)])
            best = int(np.argmax(accs))
            rows.append({"fraction": fraction, "seed": seed, "people": len(chosen),
                         "clips": info.loc[keep, "clip"].nunique(), "windows": len(keep),
                         "best_val_acc": accs[best], "last_val_acc": accs[-1],
                         "last10_val_acc": float(np.mean(accs[-10:])),
                         "do": recalls[best][0], "kote": recalls[best][1], "men": recalls[best][2]})
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results" / "learning_curve_people.csv", index=False)
    cols = ["people", "clips", "windows", "best_val_acc", "last10_val_acc", "last_val_acc", "do", "kote", "men"]
    print(table.groupby("fraction")[cols].mean().round(3).to_string())
    print(table.groupby("fraction")[["best_val_acc", "last10_val_acc"]].std().round(3).to_string())


if __name__ == "__main__":
    main()
