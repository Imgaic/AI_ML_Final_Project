# scripts/download_and_extract.py

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def download_youtube(url):
    yt = YouTube(url)
    name = yt.title.replace(" ", "_").replace("/", "_")
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}")

def main():
    # 검도 영상 목록. 실행할 때마다 활성화된 링크를 전부 다시 받으므로,
    # 새 링크 하나만 활성화하고 이미 받은 링크는 주석으로 남긴다 (출처 기록용).
    # url_list = ["https://youtube.com/shorts/ZJtV4SqBK1A"]  # 머리 1: 과제 3 영상 (키포인트 0~42 사용)
    # url_list = ["https://www.youtube.com/shorts/WcRc78Dcuns"]  # 머리 2: 1동작 빠른 머리치기 (4번째 치기, 105~150 사용)
    # url_list = ["https://youtu.be/p5FOiNWqbUM"]  # 머리 3: 2동작 머리치기 3번 중 가운데 (키포인트 116~161 사용)
    # url_list = ["https://www.youtube.com/shorts/ZuqsJqWB5xk"]  # 손목 1(163~192) + 허리 1(퇴격 허리, 300~342): 손목 연속 → 손목머리 → 퇴격 허리
    # url_list = ["https://youtu.be/XuhNo1w-03Y"]  # 손목 2: 60fps, 81.4~81.7초 손목 (80.8~81.8초, 30fps로 줄여 사용)
    # url_list = ["https://youtu.be/7gCrM_41PlA"]  # 허리 2: 60fps, 91.4~93.0초 옆 촬영 / 허리 3: 166.0~167.85초 다른 각도 (30fps로 줄여 사용)
    url_list = ["https://youtu.be/nOKcAB9SyXI"]  # 손목 3: 정면 촬영, 1동작 손목치기 두 번째 (10.6~12.2초, 영상 프레임 318~365 사용)
    for url in url_list:
        video_path, name = download_youtube(url)
        extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
        # Optional : Diverse Types of Data

if __name__ == "__main__":
    main()
