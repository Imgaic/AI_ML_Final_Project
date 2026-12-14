# scripts/p4_3_failure_analysis.py
# 직접 찍은 영상에서 왜 틀렸는지 원인을 나눠 본다. 모델은 그대로 두고 입력만 바꿔 다시 예측한다.
#   hold : 친 뒤 바로 다시 드는 동작을, 친 자세로 멈춘 것으로 바꿈 (치기 4프레임 뒤부터 고정)
#   hand : 오른손목이 왼손목과 위아래로 20cm 넘게 벌어진 프레임(BlazePose가 놓친 것)을 왼손 옆으로 옮김
# 이 결과는 분석용이며 테스트 점수로 쓰지 않는다.
import csv

import numpy as np
import pandas as pd
import torch

import p4_predict as p4


def main():
    with open(p4.ROOT / "data" / "clip_sources.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["use"] == "테스트 (직접 촬영)"]
    model, names = p4.load_model()
    motions = {v: p4.load_motion(p4.TEST_DIR / "my_videos" / f"{v}.npz") for v in {r["video"] for r in rows}}

    def guess(w):
        with torch.no_grad():
            return names[model(torch.from_numpy(p4.create_sequences(w))).argmax(1).item()]

    out = []
    for r in rows:
        start = round(float(r["start"]) * 30)
        hit = round(float(r["hit"]) * 30) - start
        w = motions[r["video"]][start:start + 30]
        height = p4.create_sequences(w)[0].reshape(30, 2, 3)[:, :, 1].mean(axis=1)

        hold = w.copy()
        stop = min(hit + 4, 29)
        hold[stop:] = hold[stop]

        hand, gap = w.copy(), w[:, 16] - w[:, 15]
        lost = np.abs(gap[:, 1]) > 0.2
        if lost.any() and not lost.all():
            hand[lost, 16] = hand[lost, 15] + np.median(gap[~lost], axis=0)

        out.append({"clip": r["clip"], "view": "front" if "front" in r["clip"] else "side", "label": r["label"],
                    "pred": guess(w), "pred_hold": guess(hold), "pred_hand": guess(hand),
                    "right_hand_lost_frames": int(lost.sum()),
                    "height_at_hit": round(float(height[hit:hit + 4].mean()), 2),  # 골반 0, 어깨 1
                    "height_at_end": round(float(height[-1]), 2)})
    table = pd.DataFrame(out)
    table.to_csv(p4.ROOT / "results" / "test_my_videos_analysis.csv", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))
    for c in ("pred", "pred_hold", "pred_hand"):
        print(f"\n{c}")
        print(pd.crosstab([table["view"], table["label"]], table[c]))


if __name__ == "__main__":
    main()
