from abc import ABC, abstractmethod

class BaseModel(ABC):
    @abstractmethod
    def load(self, model_path: str):
        """Загрузка весов/параметров модели"""
        pass

    @abstractmethod
    def predict(self, data: dict) -> dict:
        """Возвращает prediction_dict: safety_score, rul_hours, confidence, model_id"""
        pass

    def get_meta(self) -> dict:
        return {"model_name": self.__class__.__name__, "type": "base"}