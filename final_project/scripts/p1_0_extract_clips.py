# scripts/p1_0_extract_clips.py
# 준비한 조각 영상들을 p1의 추출 함수에 그대로 넣는다 (추출 방식은 p1과 똑같다).
# 조각마다 새 프로세스에서 p1을 새로 불러온다:
#   BlazePose는 앞 프레임의 위치를 기억하므로, 앞 영상의 기억이 다음 영상에 섞이지 않게 하려는 것.
#   여러 조각을 동시에 돌릴 수 있어 빠르기도 하다.
import sys
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOBS = [
    (ROOT / "data" / "raw_videos" / "clips", ROOT / "data" / "raw_keypoints"),
    (ROOT / "data" / "raw_videos" / "test_clips", ROOT / "data" / "test_keypoints"),
]


def run(job):
    from p1_create_raw_keypoints import extract_3d_keypoints
    video, out_dir = job
    extract_3d_keypoints(str(video), str(out_dir), video.stem)


def main():
    only = set(sys.argv[1:])  # 조각 이름을 주면 그것만 다시 추출한다
    jobs = [(v, out) for src, out in JOBS for v in sorted(src.glob("*/*.mp4"))
            if not only or v.stem in only]
    with get_context("spawn").Pool(4, maxtasksperchild=1) as pool:
        pool.map(run, jobs, chunksize=1)
    print(f"Done: {len(jobs)} clips")


if __name__ == "__main__":
    main()
