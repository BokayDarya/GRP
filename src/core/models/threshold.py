import numpy as np
from ..base_model import BaseModel


class ThresholdRuleModel(BaseModel):
    def load(self, model_path: str):
        pass

    def predict(self, features: dict) -> dict:
        vibration = float(np.real(features.get('vibration', 1.5)))
        p_out = float(np.real(features.get('p_out', 0.15)))

        if vibration > 4.5 or p_out < 0.09:
            score = 0.25 + np.random.uniform(-0.05, 0.05)
        elif vibration > 2.8 or p_out < 0.12:
            score = 0.55 + np.random.uniform(-0.05, 0.05)
        else:
            score = 0.85 + np.random.uniform(-0.05, 0.05)

        return {
            "safety_score": float(max(0.0, min(1.0, score))),
            "rul_hours": 1000.0, "confidence": 0.95, "model_id": "threshold_v1"
        }