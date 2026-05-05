import time
import psutil
import tracemalloc


def run_performance_test(orchestrator, data):
    """Функция для снятия метрик"""
    tracemalloc.start()
    start_time = time.perf_counter()

    results = orchestrator.run_inference_parallel(data)

    end_time = time.perf_counter()
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    duration = end_time - start_time
    return {
        "time": round(duration, 4),
        "memory_mb": round(peak_mem / (1024 * 1024), 2),
        "cpu_usage": psutil.cpu_percent(),
        "throughput": round(len(data) / duration, 2)
    }