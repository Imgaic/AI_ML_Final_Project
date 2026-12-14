# scripts/p3_1_run_experiment.py
# 같은 조건을 시드만 바꿔 여러 번 학습해 평균과 흔들림을 본다.
# 모델·에포크·학습률·배치는 p3_train_mlp.py의 값을 그대로 가져온다.
# 테스트 데이터는 여기서 절대 읽지 않는다 (마지막 모델이 정해진 뒤 한 번만 사용).
#
# 사용: python scripts/p3_1_run_experiment.py exp0_baseline
#       python scripts/p3_1_run_experiment.py exp1_shinai --add shinai    ← 관절 + 죽도 끝
#       python scripts/p3_1_run_experiment.py exp2_facing --base facing   ← 방향을 맞춘 관절
#       python scripts/p3_1_run_experiment.py exp3_hands --base hands     ← 두 손의 위치만
#       python scripts/p3_1_run_experiment.py exp4_cnn --base hands --model cnn   ← 모델만 1D-CNN
#       python scripts/p3_1_run_experiment.py exp5_augment --base hands --model cnn --augment
#       (실험 6은 여기에 --layers 1 또는 3)
#       python scripts/p3_1_run_experiment.py exp7_more_people --base hands --model cnn --augment --layers 3 --data dataset_extra
#       python scripts/p3_1_run_experiment.py exp8_shinai_cnn --base hands --add tip --model cnn --augment --layers 3 --data dataset_extra
#       (실험 9는 실험 7 명령에 --dropout 0.2 또는 0.5)
#       python scripts/p3_1_run_experiment.py exp10_rnn --base hands --model rnn --hidden 32 --augment --data dataset_extra
# 결과는 results/<이름>_*.csv, 시드 42의 모델은 checkpoints/<이름>_seed42.pth
import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from p3_train_mlp import ActionMLP, BATCH_SIZE, EPOCHS, LEARNING_RATE, DATA_DIR

from p2_create_dataset import SEQ_LENGTH, align_facing, hand_features, tip_feature

ActionCNN1D = import_module("p3_0_models").ActionCNN1D
ActionRNN = import_module("p3_0_models").ActionRNN

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results"
SEEDS = range(42, 52)


def load(split, base="", extras=()):
    X = np.load(DATA_DIR / (f"X_{split}_{base}.npy" if base else f"X_{split}.npy"))
    for e in extras:  # 프레임마다 값을 뒤에 이어 붙인다: (N,30,99) → (N,30,99+3)
        X = np.concatenate([X, np.load(DATA_DIR / f"X_{split}_{e}.npy")], axis=2)
    y = np.load(DATA_DIR / f"y_{split}.npy")
    return torch.tensor(X), torch.tensor(y)


SHIFT, ROTATE, NOISE = 5, 10.0, 0.03  # 시점 ±5프레임, 방향 ±10도, 흔들림(몸통 길이의 3%)


class HandAugmenter:
    """
    실험 5: 에포크마다 학습 창을 조금씩 다르게 다시 만든다. 창 개수와 라벨은 그대로다.
    검증·테스트에는 쓰지 않는다. 좌우는 뒤집지 않는다.
    """
    def __init__(self, seed, tip=False):  # tip: 실험 8, 죽도 끝도 함께 만든다
        d = np.load(DATA_DIR / "train_clips.npz")
        ends = np.cumsum(d["lengths"])
        motion = {c: d["motion"][e - n:e] for c, n, e in zip(d["clips"], d["lengths"], ends)}
        tips = np.load(DATA_DIR / "train_clips_tip.npy") if tip else None
        self.tips = {c: tips[e - n:e] for c, n, e in zip(d["clips"], d["lengths"], ends)} if tip else {}
        info = pd.read_csv(DATA_DIR / "split_info.csv", encoding="utf-8-sig")
        info = info[info["split"] == "train"]
        self.items = [(motion[c], self.tips.get(c), s) for c, s in zip(info["clip"], info["start_frame"])]
        self.rng = np.random.default_rng(seed)

    def window(self, motion, tip, start):
        w = motion[start:start + SEQ_LENGTH].reshape(SEQ_LENGTH, 99)
        hands = hand_features(align_facing(w))
        if tip is None:
            return hands
        return np.concatenate([hands, tip_feature(w, tip[start:start + SEQ_LENGTH])], axis=1)

    def __call__(self):
        out = []
        for motion, tip, start in self.items:
            shifted = start + self.rng.integers(-SHIFT, SHIFT + 1)
            h = self.window(motion, tip, int(np.clip(shifted, 0, len(motion) - SEQ_LENGTH))).reshape(SEQ_LENGTH, -1, 3)
            a = np.radians(self.rng.uniform(-ROTATE, ROTATE))
            x, z = h[..., 0].copy(), h[..., 2].copy()
            h[..., 0], h[..., 2] = x * np.cos(a) - z * np.sin(a), x * np.sin(a) + z * np.cos(a)
            out.append((h + self.rng.normal(0, NOISE, h.shape)).reshape(SEQ_LENGTH, -1))
        return torch.tensor(np.asarray(out, dtype=np.float32))


def make_model(kind, X, layers=2, dropout=0.0, hidden=32):
    if kind in ("rnn", "lstm"):  # 실험 10
        return ActionRNN(channels=X.shape[2], num_classes=3, hidden=hidden, cell=kind)
    if kind == "cnn":
        return ActionCNN1D(channels=X.shape[2], num_classes=3, layers=layers, dropout=dropout)
    return ActionMLP(input_size=X[0].numel(), num_classes=3)


def train_one(seed, data, kind="mlp", layers=2, augment=False, dropout=0.0, hidden=32):
    """p3와 같은 학습. 검증 정확도가 가장 높았던 에포크의 예측을 돌려준다."""
    Xt, yt, Xv, yv = data
    torch.manual_seed(seed)
    augmenter = HandAugmenter(seed, tip=Xt.shape[2] == 9) if augment else None
    X_epoch = Xt.clone()
    loader = DataLoader(TensorDataset(X_epoch, yt), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(Xv, yv), batch_size=BATCH_SIZE)
    model = make_model(kind, Xt, layers, dropout, hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    best = None
    for epoch in range(EPOCHS):
        model.train()
        if augmenter:
            X_epoch.copy_(augmenter())
        for X, y in loader:
            optimizer.zero_grad()
            criterion(model(X), y).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            # p3처럼 DataLoader로 검증한다. DataLoader를 돌 때마다 난수를 하나 쓰기 때문에,
            # 이렇게 해야 같은 시드에서 p3와 똑같은 결과가 나온다.
            prob = torch.cat([model(X) for X, _ in val_loader]).softmax(1)
            train_acc = (model(Xt).argmax(1) == yt).float().mean().item()
        acc = (prob.argmax(1) == yv).float().mean().item()
        if best is None or acc > best["val_acc"]:
            best = {"val_acc": acc, "epoch": epoch + 1, "prob": prob.numpy(),
                    "state": {k: v.clone() for k, v in model.state_dict().items()}}
    return best, acc, train_acc  # 가장 좋았던 에포크, 마지막 에포크의 검증·학습 정확도


def main():
    global DATA_DIR, EPOCHS
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--base", default="")
    parser.add_argument("--add", nargs="*", default=[])
    parser.add_argument("--model", choices=["mlp", "cnn", "rnn", "lstm"], default="mlp")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=32)  # 실험 10: RNN이 기억하는 숫자의 수
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.0)  # 실험 9
    parser.add_argument("--data", default="dataset")       # 실험 7: dataset_extra
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    DATA_DIR, EPOCHS = ROOT / "data" / args.data, args.epochs
    if args.augment and (args.base != "hands" or args.add not in ([], ["tip"])):
        parser.error("--augment is only defined for --base hands [--add tip]")
    name = args.name
    labels = json.load(open(DATA_DIR / "labels.json"))
    names = sorted(labels, key=labels.get)
    Xt, yt = load("train", args.base, args.add)
    Xv, yv = load("val", args.base, args.add)
    y = yv.numpy()

    runs, confusion = [], np.zeros((3, 3), int)
    probs = []
    for seed in SEEDS:
        best, last_acc, train_acc = train_one(seed, (Xt, yt, Xv, yv), args.model, args.layers, args.augment, args.dropout, args.hidden)
        if seed == SEEDS[0]:
            torch.save(best["state"], ROOT / "checkpoints" / f"{name}_seed{seed}.pth")
        pred = best["prob"].argmax(1)
        np.add.at(confusion, (y, pred), 1)
        recall = [float((pred[y == i] == i).mean()) for i in range(3)]
        runs.append({"seed": seed, "best_val_acc": best["val_acc"], "best_epoch": best["epoch"],
                     "last_val_acc": last_acc, "last_train_acc": train_acc,
                     "macro_recall": float(np.mean(recall)), **dict(zip(names, recall))})
        probs.append(best["prob"])

    table = pd.DataFrame(runs)
    RESULT_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULT_DIR / f"{name}_runs.csv", index=False)
    pd.DataFrame(confusion, index=names, columns=names).to_csv(RESULT_DIR / f"{name}_confusion.csv")

    # 검증 창마다 10번 중 몇 번 맞혔는지 (실패 분석용)
    info = pd.read_csv(DATA_DIR / "split_info.csv", encoding="utf-8-sig")
    info = info[info["split"] == "val"].reset_index(drop=True)
    P = np.stack(probs)
    info["correct_rate"] = (P.argmax(2) == y).mean(0)
    for i, c in enumerate(names):
        info[f"prob_{c}"] = P[:, :, i].mean(0).round(3)
    info.to_csv(RESULT_DIR / f"{name}_val_windows.csv", index=False, encoding="utf-8-sig")

    n_params = sum(p.numel() for p in make_model(args.model, Xt, args.layers, hidden=args.hidden).parameters())
    print("input", tuple(Xt.shape), "| model", args.model, "| params", n_params)
    print(table.round(3).to_string(index=False))
    print("\nmean ± std")
    for c in ["best_val_acc", "last_val_acc", "macro_recall", *names]:
        print(f"  {c:13s} {table[c].mean():.3f} ± {table[c].std():.3f}")
    print("\nconfusion (row = true, column = predicted, 10 seeds)")
    print(pd.DataFrame(confusion, index=names, columns=names))


if __name__ == "__main__":
    main()
