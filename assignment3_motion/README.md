# 과제 3: 3D Motion Data Post-Processing

영상: Kendo striking practice #shorts #kendobasics (유튜브 쇼츠, 주소는 `p1_create_raw_keypoints.py`의 `url_list`)

## 문제
1. BlazePose는 사람 관절만 찾아서, 분류의 핵심 단서인 **죽도**가 데이터에 없음
2. 손목 두 개로 죽도를 만들었더니, 옆에서 찍은 영상인데도 죽도가 **카메라 쪽으로 기울어짐** (깊이 추정 오차)

## 바꾼 코드
수정한 줄에는 `# [기존]` / `# [추가]` (C#은 `// [추가]`) 주석을 달았습니다. 수정 전 파일은 `originals/`에 있습니다.

| 파일 | 바꾼 부분 |
|---|---|
| `final_project/scripts/p1_2_post_processing.py` | `create_shinai`: 왼손목 → 오른손목 방향으로 1.2 m 가상 죽도 계산<br>`DEPTH_SCALE = 0.0`: 죽도 방향의 깊이(z) 성분을 버리고 길이를 다시 1.2 m로 맞춤<br>`SMOOTH_WINDOW = 5`, `smooth_along_time`: 죽도 방향을 앞뒤 2프레임씩, 모두 5프레임 평균<br>`export_shinai_csv`: Unity용 죽도 파일 저장<br>관절 33개 파일은 그대로 두고 `_shinai.npy`, `_shinai.csv`로 따로 저장 |
| `final_project/utils/viser_test.py` | 죽도 그리기, raw(왼쪽)와 후처리 결과 + 죽도(오른쪽)를 나란히 재생, 영상과 같은 방향의 카메라 |
| `unity/BlazeDataExtraction.cs` | `_shinai.csv`를 읽어 캐릭터 왼손에 죽도(원기둥)를 붙임. 길이 = 캐릭터 몸통 × 2.52 |
| `unity/BlazePoseDataFile.cs` | 파일 목록에서 `_shinai.csv`를 빼고, 선택한 파일 경로를 알려 주는 함수 추가 |

## 깊이 비율·평균 프레임 수를 고른 근거
- `compare_depth_scale.py`: 깊이 1.0 / 0.5 / 0을 영상에서 잰 "죽도 길이 ÷ 몸통 길이"와 비교 → 평균 차이 0.72 / 0.49 / 0.39
- `compare_smoothing.py`: 평균 프레임 수 1·3·5·7·9 비교 → 5부터 흔들림이 거의 안 줄고, 7부터 진짜 움직임이 앞당겨짐

## 전후 비교 그림
- `figures/viser_before_after.png`: Viser (왼쪽 raw, 오른쪽 바닥 맞추기 + 죽도)
- `figures/fig_before_after.png`: 같은 순간의 영상 / raw / 후처리 결과 옆모습
- `figures/unity_shinai.png`: Unity 캐릭터와 죽도

## 실행

```bash
cd final_project
python scripts/p1_2_post_processing.py      # 번호를 고르면 Viser 실행 (브라우저에서 http://localhost:8080)
```

Unity는 `unity/`의 두 스크립트를 수업에서 받은 Unity 프로젝트의 같은 이름 파일과 바꾸고, `data/processed`의 `_target.csv`와 `_shinai.csv`를 같은 폴더에 둡니다.
