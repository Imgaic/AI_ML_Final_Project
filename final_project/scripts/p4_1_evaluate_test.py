# scripts/p4_1_evaluate_test.py
# 최종 모델이 정해진 뒤 테스트 데이터를 한 번 평가한다. 이 결과를 보고 모델이나 설정을 바꾸지 않는다.
#   1) 최종 모델(실험 7, 시드 42)로 테스트 조각마다 예측 → results/test_final_clips.csv
#   2) 기준 모델과 최종 모델을 시드 10개로 학습해 비교   → results/test_seeds.csv
#      (에포크는 지금까지와 같이 검증 정확도로 고른다. 테스트는 고르는 데 쓰지 않는다)
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import p3_1_run_experiment as p3
import p4_predict as p4

RESULT_DIR = p4.ROOT / "results"


def by_clip(prob, info):
    """창별 확률을 조각마다 평균 내어 조각 하나에 답 하나를 만든다 (p4_predict와 같은 방식)."""
    t = pd.concat([info[["clip", "label"]], pd.DataFrame(prob)], axis=1)
    return t.groupby(["clip", "label"], sort=False)[[0, 1, 2]].mean()


def main():
    model, names = p4.load_model()
    info = pd.read_csv(p4.ROOT / "data" / "dataset_extra" / "split_info.csv", encoding="utf-8-sig")
    info = info[info["split"] == "test"].reset_index(drop=True)

    rows = []
    for (clip, label), _ in info.groupby(["clip", "label"], sort=False):
        _, prob = p4.predict(model, p4.TEST_DIR / f"{clip}.npz")
        avg = prob.mean(axis=0)
        rows.append({"clip": clip, "label": label, "pred": names[avg.argmax()],
                     **{f"prob_{n}": round(float(v), 3) for n, v in zip(names, avg)},
                     "window_preds": " ".join(names[i] for i in prob.argmax(1))})
    clips = pd.DataFrame(rows)
    clips.to_csv(RESULT_DIR / "test_final_clips.csv", index=False, encoding="utf-8-sig")
    print("final model (exp7, seed 42)")
    print(clips.to_string(index=False))
    print(f"correct clips: {(clips.label == clips.pred).sum()} / {len(clips)}\n")

    settings = {
        "baseline": dict(data="dataset", base="", kind="mlp", layers=2, augment=False),
        "final": dict(data="dataset_extra", base="hands", kind="cnn", layers=3, augment=True),
    }
    runs = []
    for name, s in settings.items():
        p3.DATA_DIR = p4.ROOT / "data" / s["data"]
        data = (*p3.load("train", s["base"]), *p3.load("val", s["base"]))
        X, y = p3.load("test", s["base"])
        for seed in p3.SEEDS:
            best, _, _ = p3.train_one(seed, data, s["kind"], s["layers"], s["augment"])
            net = p3.make_model(s["kind"], X, s["layers"])
            net.load_state_dict(best["state"])
            net.eval()
            with torch.no_grad():
                prob = net(X).softmax(1).numpy()
            c = by_clip(prob, info)
            truth = c.index.get_level_values("label").to_numpy()
            hit = np.array(names)[c.to_numpy().argmax(1)] == truth
            runs.append({"model": name, "seed": seed, "val_acc": best["val_acc"],
                         "test_window_acc": float((prob.argmax(1) == y.numpy()).mean()),
                         "test_clip_acc": float(hit.mean()),
                         **{n: float(hit[truth == n].mean()) for n in names}})
    runs = pd.DataFrame(runs)
    runs.to_csv(RESULT_DIR / "test_seeds.csv", index=False)
    print(runs.round(3).to_string(index=False))
    print(runs.groupby("model").mean(numeric_only=True).drop(columns="seed").round(3).to_string())


if __name__ == "__main__":
    main()
