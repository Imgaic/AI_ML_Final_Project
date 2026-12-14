# scripts/p4_2_predict_my_videos.py
# 직접 찍은 영상 4개(옆 3개, 정면 1개)로 최종 모델을 시험한다. 학습·검증에는 쓰지 않았다.
#   관절은 영상 전체에서 p1의 함수로 뽑았다 → data/test_keypoints/my_videos/*.npz
#   어디가 몇 번째 타격인지는 data/clip_sources.csv의 "테스트 (직접 촬영)" 행에 있다.
#   타격마다 치기 20프레임 전부터 10프레임 뒤까지, 30프레임 창 하나로 예측한다.
#   (약 1초 간격으로 이어서 쳤기 때문에 더 길게 자르면 다음 타격이 섞인다)
import csv

import pandas as pd
import torch

import p4_predict as p4

FPS = 30


def main():
    with open(p4.ROOT / "data" / "clip_sources.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["use"] == "테스트 (직접 촬영)"]
    model, names = p4.load_model()
    motions = {v: p4.load_motion(p4.TEST_DIR / "my_videos" / f"{v}.npz") for v in {r["video"] for r in rows}}

    out = []
    for r in rows:
        start = round(float(r["start"]) * FPS)
        window = motions[r["video"]][start:start + p4.SEQ_LENGTH]
        with torch.no_grad():
            prob = torch.softmax(model(torch.from_numpy(p4.create_sequences(window))), dim=1).numpy()[0]
        out.append({"clip": r["clip"], "view": "front" if "front" in r["clip"] else "side",
                    "label": r["label"], "pred": names[prob.argmax()],
                    **{f"prob_{n}": round(float(p), 3) for n, p in zip(names, prob)}})

    table = pd.DataFrame(out)
    table.to_csv(p4.ROOT / "results" / "test_my_videos.csv", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))
    table["correct"] = table["label"] == table["pred"]
    print(table.pivot_table(index="label", columns="view", values="correct", aggfunc="sum"))
    print(pd.crosstab([table["view"], table["label"]], table["pred"]))
    print(f"correct: {table['correct'].sum()} / {len(table)}")


if __name__ == "__main__":
    main()
