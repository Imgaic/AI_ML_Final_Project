import torch
import torch.nn as nn
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import os    # [추가] 결과 파일 경로
import json  # [추가] 학습 기록 저장


# 1. Transform
transform = transforms.ToTensor()
# 2. Download MNIST
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)
test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# 3. Check data
print("Train data X:", train_dataset.data.shape)
print("Train data Y:", train_dataset.targets.shape)
# original data
print(train_dataset.data[0].shape)
print(train_dataset.targets[0].shape)

from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F

# 1. Normalize Image Data
X_train = train_dataset.data.float() / 255.0
X_test = test_dataset.data.float() / 255.0

# 2. One-hot Encoding
y_train = F.one_hot(train_dataset.targets, num_classes=10).float()
y_test = F.one_hot(test_dataset.targets, num_classes=10).float()

# 3. Create TensorDataset
train_data = TensorDataset(X_train, y_train)
test_data = TensorDataset(X_test, y_test)

# 4. Create DataLoader
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# 5. Check Batch
images, labels = next(iter(train_loader))

print(images.shape)  # (64, 28, 28)
print(labels.shape)  # (64, 10)

# [추가] 시드 고정: 초기 가중치, 데이터 섞는 순서, Dropout의 랜덤을 매번 같게
SEED = 42
def set_seed(seed=SEED):
    torch.manual_seed(seed)


# [변경] 기존 "6. Construct the MLP"는 맨 아래 실험 구역(실험 1)으로 옮김

EPOCHS = 10

# [추가] 결과 저장 폴더: 이 스크립트 옆의 results/
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# [변경] 학습 + 검증 루프를 함수로 감쌈 → model만 바꿔 넣으면 같은 조건으로 학습
#        (루프 내용은 기존과 동일, 들여쓰기만 한 단계 늘어남)
def train_and_evaluate(model, name="model", epochs=EPOCHS):
    print(f"\n===== {name} =====")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # [추가] epoch별 결과 기록 (그래프·표용)
    history = {"name": name, "train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()  # [추가] 검증 때 켠 eval 모드를 매 epoch 학습 전에 되돌림
        total_loss = 0.0

        for images, labels in train_loader:

            # Forward propagation
            outputs = model(images)

            # Cross-Entropy between probabilities and One-hot labels
            loss = -torch.sum(
                labels * torch.log(outputs.clamp_min(1e-8)),
                dim=1
            ).mean()

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        train_loss = total_loss / len(train_loader)

        # -------------------------
        # Validation
        # -------------------------
        model.eval()

        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in test_loader:

                # Forward propagation
                outputs = model(images)

                # Cross-Entropy Loss
                loss = -torch.sum(
                    labels * torch.log(outputs.clamp_min(1e-8)),
                    dim=1
                ).mean()

                val_loss += loss.item()

                # Predicted and Ground-truth Labels
                predicted = torch.argmax(outputs, dim=1)
                ground_truth = torch.argmax(labels, dim=1)

                correct += (predicted == ground_truth).sum().item()
                total += labels.size(0)

        val_loss /= len(test_loader)
        val_accuracy = 100 * correct / total

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.2f}%"
        )

        # [기존] 위 줄과 같은 train loss를 한 번 더 출력하던 줄 (중복이라 주석 처리)
        # print(f"Epoch {epoch+1}: Loss = {total_loss / len(train_loader):.4f}")

        # [추가] 기록
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_accuracy)

    return history


# -------------------------
# Prediction Visualization
# -------------------------
# [변경] 시각화도 함수로 감쌈 → 어떤 모델이든 넣어서 확인 (내용은 기존과 동일)
def visualize_predictions(model, name="model"):
    model.eval()

    test_images, labels = next(iter(test_loader))

    with torch.no_grad():
        outputs = model(test_images)
        predicted = torch.argmax(outputs, dim=1)
        ground_truth = torch.argmax(labels, dim=1)

    plt.figure(figsize=(15, 5))
    plt.suptitle(name)  # [추가] 어느 모델의 결과인지 표시

    for i in range(10):

        plt.subplot(2, 5, i + 1)

        plt.imshow(test_images[i].squeeze(), cmap="gray")

        plt.title(
            f"Predicted: {predicted[i].item()}\n"
            f"Actual: {ground_truth[i].item()}",
            color="green" if predicted[i] == ground_truth[i] else "red"
        )

        plt.axis("off")

    plt.tight_layout()
    plt.show()


# -------------------------
# [추가] 실험 실행: 결과 파일이 있으면 학습을 건너뛰고 불러옴
# -------------------------
#   results/<key>.json : epoch별 train loss / val loss / val acc (그래프·표용)
#   results/<key>.pt   : 학습된 가중치 (예측 시각화·손글씨 테스트용)
#   모델 구조를 고쳤다면 해당 key의 두 파일을 지우거나 key 이름을 바꿀 것
def run_experiment(model, key, name=None):
    name = name or key
    history_path = os.path.join(RESULTS_DIR, f"{key}.json")
    weights_path = os.path.join(RESULTS_DIR, f"{key}.pt")

    if os.path.exists(history_path) and os.path.exists(weights_path):
        print(f"\nSkip (already trained) → {key}")
        model.load_state_dict(torch.load(weights_path))
        with open(history_path, encoding="utf-8") as f:
            history = json.load(f)
    else:
        history = train_and_evaluate(model, name)
        torch.save(model.state_dict(), weights_path)
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        print(f"Saved → {history_path}, {weights_path}")

    n_params = sum(p.numel() for p in model.parameters())  # [추가] 보고서용 파라미터 수
    print(f"{name}: 최종 Val Accuracy {history['val_acc'][-1]:.2f}% | 파라미터 {n_params:,}개")
    return history


# -------------------------
# [추가] 모델 비교 그래프 + 요약표
# -------------------------
def plot_comparison(histories, filename="comparison.png"):
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(14, 5))

    for h in histories:
        epochs = range(1, len(h["train_loss"]) + 1)
        line, = ax_loss.plot(epochs, h["val_loss"], marker="o", label=f"{h['name']} (val)")
        ax_loss.plot(epochs, h["train_loss"], linestyle="--", color=line.get_color(),
                     label=f"{h['name']} (train)")
        ax_acc.plot(epochs, h["val_acc"], marker="o", label=h["name"])

    ax_loss.set_title("Loss (solid: val, dashed: train)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.legend(fontsize=8)
    ax_loss.grid(alpha=0.3)

    ax_acc.set_title("Validation Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.legend(fontsize=8)
    ax_acc.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150)
    print(f"\nSaved plot → {path}")
    plt.show()

    print(f"\n{'Model':<32}{'Train Loss':>12}{'Val Loss':>12}{'Val Acc':>10}")
    for h in histories:
        print(f"{h['name']:<32}{h['train_loss'][-1]:>12.4f}{h['val_loss'][-1]:>12.4f}{h['val_acc'][-1]:>9.2f}%")


# =========================================================
# 실험 구역: 실험을 아래로 하나씩 추가
#   각 실험 = set_seed() → 모델 정의 → run_experiment()
# =========================================================

# ----- 실험 1: Baseline MLP -----
# nn.Linear(28 * 28, 128) + nn.Tanh() : Perceptron layer
set_seed()  # 모델을 만들기 직전마다 호출 → 실험 순서와 무관하게 같은 출발점
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 512),
    nn.Tanh(),
    nn.Linear(512, 10),
    nn.Softmax(dim=1)
)
baseline_history = run_experiment(model, "baseline_mlp", "Baseline MLP")


# ----- 실험 2: Conv1 + MLP (Tanh) -----
# 바꾼 것: baseline 앞에 Conv 층 하나만 추가 (Pool 없음). 활성화(Tanh)와 MLP 부분(512→10)은 그대로
#   → 실험 1과의 차이 = "Conv를 넣은 효과"
set_seed()
model_conv1_tanh = nn.Sequential(
    # [CNN 부분: 특징 찾기]
    nn.Flatten(),                                 # (B, 28, 28) → (B, 784)
    nn.Unflatten(1, (1, 28, 28)),                 # (B, 784) → (B, 1, 28, 28): Conv는 채널 축이 필요
    nn.Conv2d(1, 32, kernel_size=3, padding=1),   # 3×3 필터 32개 → (B, 32, 28, 28)
    nn.Tanh(),

    # [MLP 부분: 분류] baseline과 같은 구성
    nn.Flatten(),                                 # (B, 32*28*28) = (B, 25088)
    nn.Linear(32 * 28 * 28, 512),
    nn.Tanh(),
    nn.Linear(512, 10),
    nn.Softmax(dim=1)
)
conv1_tanh_history = run_experiment(model_conv1_tanh, "conv1_tanh", "2. Conv1 (Tanh)")


# ----- 실험 3: Conv1 + MLP (ReLU) -----
# 바꾼 것: 실험 2에서 Tanh를 전부 ReLU로 (출력층 Softmax는 그대로)
#   → 실험 2와의 차이 = "ReLU의 효과"
set_seed()
model_conv1_relu = nn.Sequential(
    nn.Flatten(),
    nn.Unflatten(1, (1, 28, 28)),
    nn.Conv2d(1, 32, kernel_size=3, padding=1),   # → (B, 32, 28, 28)
    nn.ReLU(),

    nn.Flatten(),                                 # → (B, 25088)
    nn.Linear(32 * 28 * 28, 512),
    nn.ReLU(),
    nn.Linear(512, 10),
    nn.Softmax(dim=1)
)
conv1_relu_history = run_experiment(model_conv1_relu, "conv1_relu", "3. Conv1 (ReLU)")


# ----- 실험 4: Conv1 + Pool + MLP (ReLU) -----
# 바꾼 것: 실험 3의 Conv 뒤에 MaxPool 추가
#   이유: Flatten 뒤가 25088칸이라 Linear(25088→512)에만 파라미터 약 1,280만 개
#         → Pool로 가로세로를 절반으로 줄여 파라미터를 약 1/4로
#   → 실험 3과의 차이 = "Pool의 효과"
set_seed()
model_conv1_pool = nn.Sequential(
    nn.Flatten(),
    nn.Unflatten(1, (1, 28, 28)),
    nn.Conv2d(1, 32, kernel_size=3, padding=1),   # → (B, 32, 28, 28)
    nn.ReLU(),
    nn.MaxPool2d(2),                              # 2×2 중 최댓값만 → (B, 32, 14, 14)

    nn.Flatten(),                                 # → (B, 6272)
    nn.Linear(32 * 14 * 14, 512),
    nn.ReLU(),
    nn.Linear(512, 10),
    nn.Softmax(dim=1)
)
conv1_pool_history = run_experiment(model_conv1_pool, "conv1_pool_relu", "4. Conv1 + Pool (ReLU)")


# ----- 실험 5: Conv2 + Pool + MLP (ReLU) -----
# 바꾼 것: 실험 4의 Pool 앞에 Conv 층 하나 더 (채널 32 → 32 유지)
#   채널과 Pool 위치를 그대로 둬서 Flatten 크기(6272)가 같음 → MLP 부분 파라미터도 같음
#   → 실험 4와의 차이 = "Conv 층을 깊게 한 효과" (늘어난 파라미터는 Conv 9,248개뿐)
set_seed()
model_conv2_pool = nn.Sequential(
    nn.Flatten(),
    nn.Unflatten(1, (1, 28, 28)),
    nn.Conv2d(1, 32, kernel_size=3, padding=1),   # → (B, 32, 28, 28)
    nn.ReLU(),
    nn.Conv2d(32, 32, kernel_size=3, padding=1),  # 첫 Conv의 특징 지도 32장을 다시 조합 → (B, 32, 28, 28)
    nn.ReLU(),
    nn.MaxPool2d(2),                              # → (B, 32, 14, 14)

    nn.Flatten(),                                 # → (B, 6272)
    nn.Linear(32 * 14 * 14, 512),
    nn.ReLU(),
    nn.Linear(512, 10),
    nn.Softmax(dim=1)
)
conv2_pool_history = run_experiment(model_conv2_pool, "conv2_pool_relu", "5. Conv2 + Pool (ReLU)")


# ----- 실험 6: Conv2 + Pool + MLP (ReLU) + Dropout -----
# 바꾼 것: 실험 5에 Dropout 2곳 추가 (Pool 뒤 0.25, MLP 은닉층 뒤 0.5)
#   이유: 앞선 실험들에서 일정 epoch 이후 val loss가 다시 오르는 과적합이 보임
#   → 실험 5와의 차이 = "Dropout의 효과"
set_seed()
model_conv2_dropout = nn.Sequential(
    nn.Flatten(),
    nn.Unflatten(1, (1, 28, 28)),
    nn.Conv2d(1, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.Conv2d(32, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),                              # → (B, 32, 14, 14)
    nn.Dropout(0.25),                             # 학습 때 값의 25%를 무작위로 0으로

    nn.Flatten(),                                 # → (B, 6272)
    nn.Linear(32 * 14 * 14, 512),
    nn.ReLU(),
    nn.Dropout(0.5),                              # 학습 때 뉴런의 50%를 무작위로 끔
    nn.Linear(512, 10),
    nn.Softmax(dim=1)
)
conv2_dropout_history = run_experiment(model_conv2_dropout, "conv2_pool_relu_dropout", "6. Conv2 + Pool + Dropout")


# =========================================================
# 결과 확인
# =========================================================
# visualize_predictions(model, "Baseline MLP")
# visualize_predictions(model_conv1_tanh, "2. Conv1 (Tanh)")
visualize_predictions(model_conv2_dropout, "6. Conv2 + Pool + Dropout")

# 전체 실험 비교 (선 12개) → results/comparison.png
plot_comparison([
    baseline_history,
    conv1_tanh_history,
    conv1_relu_history,
    conv1_pool_history,
    conv2_pool_history,
    conv2_dropout_history,
])

# [추가] 핵심 비교: 처음(baseline)과 마지막(실험 6)만 (선 4개) → results/comparison_baseline_vs_final.png
plot_comparison([
    baseline_history,
    conv2_dropout_history,
], filename="comparison_baseline_vs_final.png")
