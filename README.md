# 검도 타격 분류 (머리 · 손목 · 허리)

AI&ML 기말 프로젝트입니다. 영상에서 MediaPipe BlazePose로 뽑은 3D 관절을 보고, 검도의 **머리치기(men) · 손목치기(kote) · 허리치기(do)** 를 구분합니다.

## 1. 설치

Python **3.9**에서 확인했습니다.

```bash
git clone https://github.com/Imgaic/AI_ML_Final_Project.git
cd AI_ML_Final_Project
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd final_project
```

아래 명령은 모두 `final_project` 폴더에서 실행합니다. 영상은 필요 없습니다. 저장소에 있는 관절 파일에서 시작합니다.

## 2. 데모 (학습된 모델로 예측)

```bash
python scripts/p4_predict.py                     # 테스트 조각 9개 예측
python scripts/p4_2_predict_my_videos.py         # 직접 찍은 영상 30타격 예측
python scripts/p4_predict.py data/test_keypoints/test_men_1.npz --view   # 3D로 재생 (http://localhost:8080, 끝내기 Ctrl+C)
```

출력 예: `test_men_1 → men (do 0.15 kote 0.04 men 0.81)`

## 3. 학습 다시 하기

순서는 **p1_2 → p2 → p3 → p4** 입니다.

```bash
echo q | python scripts/p1_2_post_processing.py  # 후처리 (q: 3D 재생 없이 끝내기)
python scripts/p2_create_dataset.py              # 데이터셋 만들기
python scripts/p3_train_mlp.py                   # 제공된 기본 MLP
python scripts/p3_1_run_experiment.py exp7_more_people --base hands --model cnn --layers 3 --augment --data dataset_extra   # 최종 모델 (시드 10개)
python scripts/p4_predict.py                     # 예측
```

실험 전체를 한 번에 다시 만들려면 `sh run_all.sh`를 실행합니다. 난수 시드를 고정했습니다.

## 4. 결과 요약

최종 모델: 두 손의 위치(30프레임 × 6개 값) → 3층 1D-CNN. 검증 정확도는 시드 10개의 평균입니다.

| 실험 | 바꾼 것 | 검증 정확도 |
|---|---|---|
| 기준 | 관절 33개 전체, 제공된 MLP | 51.1% |
| 1 | 가상 죽도 끝 추가 | 51.1% |
| 2 | 몸이 향한 방향 맞추기 | 44.4% |
| 3 | 두 손의 위치만 사용 | 50.6% |
| 4 | MLP → 1D-CNN (2층) | 51.1% |
| 5 | 학습 데이터 증강 | 53.1% |
| 6 | CNN 1층 / 3층 | 41.1% / 56.4% |
| **7** | **새 사람 5명의 영상을 학습에 추가 (최종)** | **69.4%** |
| 8 | 가상 죽도 끝 다시 추가 | 60.6% |
| 9 | 드롭아웃 0.2 / 0.5 | 68.9% / 67.5% |
| 10 | 1D-CNN → RNN (파라미터 수 비슷하게) | 66.9% |

실험 10에서 90에포크로 늘리면 RNN 72.2%, 1D-CNN 71.7%로 비슷했습니다. 더 작은 RNN(32개)은 30에포크 63.6%, 90에포크 69.4%, LSTM은 30에포크 63.3%였습니다. 실험 9와 10은 테스트 뒤에 검증 데이터로만 비교했고, 최종 모델은 바꾸지 않았습니다.

| 테스트 (학습·검증에 쓰지 않음) | 맞힌 수 | 머리 | 손목 | 허리 |
|---|---|---|---|---|
| 유튜브 영상 (다른 채널) | 5 / 9 | 3/3 | 0/3 | 2/3 |
| 직접 찍은 영상 | 19 / 30 | 10/10 | 1/10 | 8/10 |

머리는 잘 구분하지만, 손목과 허리는 새로운 사람에게서 구분하지 못합니다. 두 손의 높이가 비슷하고, 차이를 만드는 죽도의 각도가 관절에는 없기 때문으로 봅니다.

## 5. 데이터

- 출처와 자른 구간: `final_project/data/clip_sources.csv` (조각마다 영상 주소, 시작·타격·끝 시각, 남긴 화면 범위)
- 동작마다 학습 영상 13개, 검증 영상 2개이며 **채널 단위로** 나눠 같은 사람이 양쪽에 들어가지 않습니다.
- 원본 영상은 올리지 않고 관절만 올렸습니다.

| 폴더 | 내용 |
|---|---|
| `data/raw_keypoints/` | 학습·검증 조각의 관절 (BlazePose 출력 그대로) |
| `data/test_keypoints/` | 테스트 조각의 관절. `my_videos/`는 직접 찍은 영상 |
| `data/dataset/` | 실험 1~6의 데이터셋 |
| `data/dataset_extra/` | 실험 7~10의 데이터셋 (학습에 새 사람 추가, 검증·테스트는 같음) |
| `checkpoints/` | 실험마다 시드 42의 모델. 최종 모델은 `exp7_more_people_seed42.pth` |
| `results/` | 실험별 시드 10개의 결과, 혼동 행렬, 테스트 결과 |

## 6. 코드

| 파일 (`final_project/scripts/`) | 하는 일 |
|---|---|
| `p1_create_raw_keypoints.py` | 영상 → 관절 33개 (수업 제공 코드) |
| `p1_0_extract_clips.py` | 자른 영상들을 위 함수에 그대로 넣기 (영상이 있을 때만) |
| `p1_2_post_processing.py` | 빠진 프레임 채우기, 바닥 맞추기, 가상 죽도 |
| `p2_create_dataset.py` | 30프레임 창으로 자르기, 채널 단위 분할, 방향 맞추기, 두 손의 위치 |
| `p3_train_mlp.py` / `p3_0_models.py` | 제공된 MLP / 1D-CNN, RNN |
| `p3_1_run_experiment.py` | 실험 실행 (시드 10개) |
| `p3_2_learning_curve.py` | 학습에 쓰는 사람 수를 줄여 본 실험 |
| `p4_predict.py`, `p4_1` ~ `p4_3` | 예측, 테스트 평가, 실패 원인 분석 |

`assignment2_mnist/`, `assignment3_motion/`은 기말 전에 한 과제 2(MNIST)와 과제 3(3D 모션 후처리)입니다.
