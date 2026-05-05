import yaml


class EnsembleAggregator:
    def __init__(self, config_path):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

    def aggregate(self, model_outputs):
        """
        model_outputs = [
            threshold_pred,   # {'safety_score': 0.85, 'confidence': 0.95, 'model_id': 'threshold_v1', ...}
            physics_pred,     # {'safety_score': 0.90, 'confidence': 0.90, 'model_id': 'physics_v1', ...}
            xgboost_pred,     # {'safety_score': 0.88, 'confidence': 0.85, 'model_id': 'xgboost_v1', ...}
            lstm_pred         # {'safety_score': 0.92, 'confidence': 0.80, 'model_id': 'lstm_v1', ...}
        ]
        """
        weights = self.config['models']['weights']

        # 🔹 1. Взвешенная сумма от ВСЕХ 4 моделей (ансамбль)
        score = (
                model_outputs[0]['safety_score'] * weights['threshold_model'] +
                model_outputs[1]['safety_score'] * weights['physics_model'] +
                model_outputs[2]['safety_score'] * weights['xgboost_model'] +
                model_outputs[3]['safety_score'] * weights['lstm_model']
        )

        # 🔹 2. Определение статуса по порогам
        thresholds = self.config['models']['thresholds']
        if score < thresholds['critical']:
            status = "CRITICAL"
        elif score < thresholds['warning']:
            status = "WARNING"
        else:
            status = "NORMAL"

        # 🔹 3. Возвращаем И ансамбль, И индивидуальные предсказания
        return {
            # === АНСАМБЛЬ (итоговое решение) ===
            "final_safety_score": round(score, 3),
            "final_status": status,

            # === ИНДИВИДУАЛЬНЫЕ ПРЕДСКАЗАНИЯ ===
            "individual_predictions": {
                "threshold_model": {
                    "safety_score": model_outputs[0]['safety_score'],
                    "confidence": model_outputs[0].get('confidence', 0.0),
                    "model_id": model_outputs[0].get('model_id', 'threshold'),
                    "rul_hours": model_outputs[0].get('rul_hours', 0)
                },
                "physics_model": {
                    "safety_score": model_outputs[1]['safety_score'],
                    "confidence": model_outputs[1].get('confidence', 0.0),
                    "model_id": model_outputs[1].get('model_id', 'physics'),
                    "rul_hours": model_outputs[1].get('rul_hours', 0)
                },
                "xgboost_model": {
                    "safety_score": model_outputs[2]['safety_score'],
                    "confidence": model_outputs[2].get('confidence', 0.0),
                    "model_id": model_outputs[2].get('model_id', 'xgboost'),
                    "rul_hours": model_outputs[2].get('rul_hours', 0)
                },
                "lstm_model": {
                    "safety_score": model_outputs[3]['safety_score'],
                    "confidence": model_outputs[3].get('confidence', 0.0),
                    "model_id": model_outputs[3].get('model_id', 'lstm'),
                    "rul_hours": model_outputs[3].get('rul_hours', 0)
                }
            },

            # === ВЕСА МОДЕЛЕЙ (для отчётности) ===
            "model_weights": {
                "threshold": weights['threshold_model'],
                "physics": weights['physics_model'],
                "xgboost": weights['xgboost_model'],
                "lstm": weights['lstm_model']
            }
        }