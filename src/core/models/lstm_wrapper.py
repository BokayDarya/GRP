import torch
import torch.nn as nn
import numpy as np
from ..base_model import BaseModel


class LSTMNetwork(nn.Module):
    def __init__(self, input_size=2, hidden_size=32):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        return torch.sigmoid(self.fc(hn[-1]))


class LSTMSeqModel(BaseModel):
    def __init__(self):
        self.model = LSTMNetwork()
        self.history = []

    def load(self, model_path: str):
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()

    def predict(self, data: dict) -> dict:
        current_step = [data.get('vibration', 0), data.get('p_out', 0)]
        self.history.append(current_step)

        if len(self.history) < 10:
            return {"safety_score": 0.9, "model_id": "lstm_warmup"}

        window = np.array([self.history[-10:]], dtype=np.float32)
        with torch.no_grad():
            input_tensor = torch.from_numpy(window)
            score = self.model(input_tensor).item()

        return {
            "safety_score": score,
            "rul_hours": 2000.0,
            "confidence": 0.85,
            "model_id": "lstm_real_v1"
        }