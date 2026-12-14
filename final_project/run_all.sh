#!/bin/sh
# 관절 파일에서 시작해 보고서의 모든 결과를 다시 만든다. final_project 폴더에서: sh run_all.sh
set -e
echo q | python scripts/p1_2_post_processing.py    # 빠진 프레임 채우기, 바닥 맞추기, 가상 죽도
python scripts/p2_create_dataset.py                # 데이터셋 (기존 / 새 사람 추가)
python scripts/p3_train_mlp.py                     # 제공된 기본 MLP

RUN="python scripts/p3_1_run_experiment.py"
CNN3="--base hands --model cnn --layers 3 --augment"
$RUN exp0_baseline
$RUN exp1_shinai   --add shinai
$RUN exp2_facing   --base facing
$RUN exp3_hands    --base hands
$RUN exp4_cnn      --base hands --model cnn
$RUN exp5_augment  --base hands --model cnn --augment
$RUN exp6_layers1  --base hands --model cnn --augment --layers 1
$RUN exp6_layers3  $CNN3
python scripts/p3_2_learning_curve.py              # 사람 수를 줄여 본 실험
$RUN exp7_more_people    $CNN3 --data dataset_extra                  # 최종 모델
$RUN exp7_control_steps  $CNN3 --epochs 54                           # 학습 횟수만 맞춘 비교
$RUN exp8_shinai_cnn     $CNN3 --data dataset_extra --add tip
$RUN exp9_dropout0.2     $CNN3 --data dataset_extra --dropout 0.2
$RUN exp9_dropout0.5     $CNN3 --data dataset_extra --dropout 0.5

RNN="--base hands --augment --data dataset_extra"
$RUN exp10_rnn                 $RNN --model rnn  --hidden 32
$RUN exp10_rnn_same_size       $RNN --model rnn  --hidden 100        # CNN과 파라미터 수를 맞춤
$RUN exp10_lstm_same_size      $RNN --model lstm --hidden 48
$RUN exp10_rnn_ep90            $RNN --model rnn  --hidden 32  --epochs 90
$RUN exp10_rnn_same_size_ep90  $RNN --model rnn  --hidden 100 --epochs 90
$RUN exp10_cnn_ep90            $CNN3 --data dataset_extra --epochs 90

python scripts/p4_1_evaluate_test.py               # 유튜브 테스트
python scripts/p4_2_predict_my_videos.py           # 직접 찍은 테스트
python scripts/p4_3_failure_analysis.py            # 실패 원인 분석
