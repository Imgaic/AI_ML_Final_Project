# AI_ML_Final_Project

AI&ML 수업 기말 프로젝트 코드입니다. 주제는 **검도 머리·손목·허리 치기 분류**이고, 기말 준비 과제인 과제 2(MNIST)와 과제 3(3D 모션 데이터 후처리)도 함께 들어 있습니다.

## 폴더 구조

```
final_project/                 수업에서 받은 기말 프로젝트 코드 (과제마다 고쳐 가며 사용)
  scripts/
    p1_create_raw_keypoints.py   유튜브 영상 → MediaPipe BlazePose 3D 관절 33개 추출
    p1_2_post_processing.py      후처리 (과제 3에서 수정)
    p2_create_dataset.py         학습용 데이터셋 만들기
    p3_train_mlp.py / p4_predict.py
    ex2_mnist.py, predict_handwriting.py, my_digits/, results/   과제 2 (MNIST)
  utils/viser_test.py            Viser 3D 시각화 (과제 3에서 수정)
  data/raw_keypoints/            추출한 관절 (.npz)
  data/processed/                후처리 결과 (_raw / _target / _shinai)
  environment.yml                conda 환경
assignment2_mnist/               과제 2 원본 코드
assignment3_motion/              과제 3 분석 스크립트, 그림, 원본 코드, Unity 스크립트
```

## 과제 3: 3D Motion Data Post-Processing

영상: Kendo striking practice #shorts #kendobasics (유튜브 쇼츠, 주소는 `p1_create_raw_keypoints.py`의 `url_list`)

### 문제
1. BlazePose는 사람 관절만 찾아서, 분류의 핵심 단서인 **죽도**가 데이터에 없음
2. 손목 두 개로 죽도를 만들었더니, 옆에서 찍은 영상인데도 죽도가 **카메라 쪽으로 기울어짐** (깊이 추정 오차)

### 바꾼 코드
수정한 줄에는 `# [기존]` / `# [추가]` (C#은 `// [추가]`) 주석을 달았습니다. 수정 전 파일은 `assignment3_motion/originals/`에 있습니다.

| 파일 | 바꾼 부분 |
|---|---|
| `final_project/scripts/p1_2_post_processing.py` | `create_shinai`: 왼손목 → 오른손목 방향으로 1.2 m 가상 죽도 계산<br>`DEPTH_SCALE = 0.0`: 죽도 방향의 깊이(z) 성분을 버리고 길이를 다시 1.2 m로 맞춤<br>`SMOOTH_WINDOW = 5`, `smooth_along_time`: 죽도 방향을 앞뒤 2프레임씩, 모두 5프레임 평균<br>`export_shinai_csv`: Unity용 죽도 파일 저장<br>관절 33개 파일은 그대로 두고 `_shinai.npy`, `_shinai.csv`로 따로 저장 |
| `final_project/utils/viser_test.py` | 죽도 그리기, raw(왼쪽)와 후처리 결과 + 죽도(오른쪽)를 나란히 재생, 영상과 같은 방향의 카메라 |
| `assignment3_motion/unity/BlazeDataExtraction.cs` | `_shinai.csv`를 읽어 캐릭터 왼손에 죽도(원기둥)를 붙임. 길이 = 캐릭터 몸통 × 2.52 |
| `assignment3_motion/unity/BlazePoseDataFile.cs` | 파일 목록에서 `_shinai.csv`를 빼고, 선택한 파일 경로를 알려 주는 함수 추가 |

### 깊이 비율·평균 프레임 수를 고른 근거
- `assignment3_motion/compare_depth_scale.py`: 깊이 1.0 / 0.5 / 0을 영상에서 잰 "죽도 길이 ÷ 몸통 길이"와 비교 → 평균 차이 0.72 / 0.49 / 0.39
- `assignment3_motion/compare_smoothing.py`: 평균 프레임 수 1·3·5·7·9 비교 → 5부터 흔들림이 거의 안 줄고, 7부터 진짜 움직임이 앞당겨짐

### 전후 비교 그림
- `assignment3_motion/figures/viser_before_after.png`: Viser (왼쪽 raw, 오른쪽 바닥 맞추기 + 죽도)
- `assignment3_motion/figures/fig_before_after.png`: 같은 순간의 영상 / raw / 후처리 결과 옆모습
- `assignment3_motion/figures/unity_shinai.png`: Unity 캐릭터와 죽도

## 실행 방법

```bash
conda env create -f final_project/environment.yml
conda activate ai_ml_final
cd final_project
python scripts/p1_create_raw_keypoints.py   # 영상 내려받기 + 관절 추출 (data/raw_keypoints에 이미 결과가 있음)
python scripts/p1_2_post_processing.py      # 후처리 + 죽도 → 번호를 고르면 Viser 실행
```

Viser는 브라우저에서 `http://localhost:8080`으로 열립니다 (포트가 사용 중이면 8081, 8082).

Unity는 `assignment3_motion/unity/`의 두 스크립트를 수업에서 받은 Unity 프로젝트의 같은 이름 파일과 바꾸고, `data/processed`의 `_target.csv`와 `_shinai.csv`를 같은 폴더에 둡니다.

## 올리지 않은 파일
- 유튜브 영상 원본 (`data/raw_videos`): 다른 사람이 올린 영상이라 제외. `p1_create_raw_keypoints.py`로 다시 내려받을 수 있습니다
- MNIST 데이터, 학습한 모델 가중치(`.pt`): 크기가 커서 제외. 코드를 실행하면 다시 만들어집니다
