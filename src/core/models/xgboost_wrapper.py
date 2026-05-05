import numpy as np
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from ..base_model import BaseModel


class XGBoostWrapper(BaseModel):
    def __init__(self):
        self.model = None
        self.model_path = 'models_weights/xgboost_v1.pkl'

    def load(self, path: str = None):
        try:
            self.model = joblib.load(path or self.model_path)
        except:
            print("Модель XGBoost не найдена. Требуется обучение.")

    def predict(self, data: dict) -> dict:
        if self.model is None:
            return {"safety_score": 0.5, "status": "UNDEFINED"}

        features = np.array([[
            data.get('vibration', 0),
            data.get('p_out', 0),
            data.get('p_in', 0),
            data.get('flow', 0)
        ]])

        probs = self.model.predict_proba(features)[0]
        score = float(probs[0])

        return {
            "safety_score": score,
            "rul_hours": 800.0,
            "confidence": float(np.max(probs)),
            "model_id": "xgboost_real_v1"
        }