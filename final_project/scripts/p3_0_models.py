# scripts/p3_0_models.py
# [추가] 기말: 실험 4부터 쓰는 모델. 기본 MLP는 p3_train_mlp.py의 ActionMLP를 그대로 쓴다.
import torch.nn as nn


class ActionCNN1D(nn.Module):
    """
    시간 방향으로만 훑는 1D-CNN.
    입력 (N, 30, C): 30프레임, 프레임마다 값 C개

    과제 2의 Conv2 + Pool 구조를 시간용으로 옮겼다.
    필터 하나가 이어지는 5프레임을 보고, 두 층을 지나면 9프레임(0.3초)의 움직임을 본다.
    마지막에 시간 전체에서 가장 크게 반응한 값만 남겨, 치는 순간이 언제 오든 알아보게 한다.
    """
    def __init__(self, channels, num_classes=3, layers=2, dropout=0.0):
        super().__init__()
        blocks = []
        for i in range(layers):  # 실험 6에서 층 수를 바꾼다
            blocks += [nn.Conv1d(channels if i == 0 else 32, 32, kernel_size=5, padding=2), nn.ReLU()]
        self.conv = nn.Sequential(*blocks)
        # 실험 9: 학습 중에만 32개 값 중 일부를 무작위로 끈다. 0이면 앞 실험과 완전히 같다
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.conv(x.transpose(1, 2))   # (N,30,C) → (N,C,30) → (N,32,30)
        return self.classifier(self.dropout(x.amax(dim=2)))  # 시간 방향 max pooling → (N,32) → (N,3)


class ActionRNN(nn.Module):
    """
    실험 10: 첫 프레임부터 차례로 읽으며 앞의 내용을 기억하는 모델 (11주차 SimpleRNN).
    입력 (N, 30, C)를 다 읽은 뒤의 마지막 기억(hidden)만 보고 답한다.
    """
    def __init__(self, channels, num_classes=3, hidden=32, cell="rnn"):
        super().__init__()
        self.rnn = (nn.LSTM if cell == "lstm" else nn.RNN)(channels, hidden, batch_first=True)
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, x):
        out, _ = self.rnn(x)                 # (N,30,C) → (N,30,hidden)
        return self.classifier(out[:, -1])   # 마지막 프레임까지 읽은 기억 → (N,3)
