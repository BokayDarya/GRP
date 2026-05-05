import os
import concurrent.futures
import pandas as pd
import logging
from ..models.threshold import ThresholdRuleModel
from ..models.physics_model import PhysicsInformedModel
from ..models.xgboost_wrapper import XGBoostWrapper
from ..models.lstm_wrapper import LSTMSeqModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Глобальный кэш моделей для каждого дочернего процесса
_worker_models = None


def _init_worker():
    """Вызывается ОДИН РАЗ при запуске каждого процесса-воркера."""
    global _worker_models
    _worker_models = [
        ThresholdRuleModel(),
        PhysicsInformedModel(),
        XGBoostWrapper(),
        LSTMSeqModel()
    ]
    logger.debug(f"[PID {os.getpid()}] Модели инициализированы в воркере.")


def _process_chunk(chunk: pd.DataFrame) -> list:
    """Обрабатывает пакет данных. Использует предзагруженные модели."""
    global _worker_models
    if _worker_models is None:
        _init_worker()

    results = []
    # to_dict('records') в 5-10x быстрее, чем iterrows() + to_dict()
    chunk_records = chunk.to_dict('records')

    for row_dict in chunk_records:
        try:
            preds = [model.predict(row_dict) for model in _worker_models]
            results.append(preds)
        except Exception as e:
            logger.warning(f"Ошибка предсказания для строки. Применён fallback: {e}")
            results.append([
                {"safety_score": 0.5, "rul_hours": 0.0, "confidence": 0.0, "model_id": "fallback"}
                for _ in _worker_models
            ])
    return results


class PredictorOrchestrator:
    def __init__(self, worker_count=4, chunk_size=5000, executor_type='process', timeout=None):
        self.worker_count = max(1, int(worker_count))
        self.chunk_size = max(1, int(chunk_size))
        self.executor_type = executor_type.lower()
        # timeout=None отключает ограничение времени
        self.timeout = timeout if timeout and timeout > 0 else None

    def run_inference_parallel(self, data: pd.DataFrame) -> list:
        """Запуск параллельного инференса с сохранением порядка и кэшированием моделей."""
        if data.empty:
            return []

        chunks = [data.iloc[i:i + self.chunk_size] for i in range(0, len(data), self.chunk_size)]
        ExecutorClass = concurrent.futures.ProcessPoolExecutor if self.executor_type == 'process' else concurrent.futures.ThreadPoolExecutor

        all_preds = []
        # initializer гарантирует однократную загрузку моделей в каждом процессе
        with ExecutorClass(max_workers=self.worker_count, initializer=_init_worker) as executor:
            try:
                # executor.map гарантирует ИСХОДНЫЙ порядок чанков
                # timeout=None позволяет не прерывать долгие бенчмарки потоков
                for chunk_preds in executor.map(_process_chunk, chunks, timeout=self.timeout):
                    all_preds.extend(chunk_preds)
            except concurrent.futures.TimeoutError:
                logger.error(" Превышен лимит времени. Увеличьте timeout или уменьшите chunk_size.")
                raise RuntimeError("Инференс прерван по таймауту.")
            except Exception as e:
                logger.error(f" Критическая ошибка в процессе инференса: {e}")
                raise

        return all_preds