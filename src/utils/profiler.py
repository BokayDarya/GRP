import time
import tracemalloc
import psutil
import os
from src.core.pipeline.predictor import PredictorOrchestrator


class ResourceProfiler:
    @staticmethod
    def benchmark_executor(data, exec_type, workers_list=[1, 2, 4]):
        results = []

        for w in workers_list:
            tracemalloc.start()
            proc = psutil.Process(os.getpid())
            start_mem = proc.memory_info().rss

            t0 = time.perf_counter()

            orch = PredictorOrchestrator(worker_count=w, chunk_size=5000, executor_type=exec_type)
            _ = orch.run_inference_parallel(data)

            t1 = time.perf_counter()
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            duration = t1 - t0

            # Для PROCESS учитываем приблизительное потребление дочерних процессов
            # (tracemalloc не видит память child processes)
            estimated_ram_mb = max(0, (proc.memory_info().rss - start_mem) / (1024 ** 2))
            if exec_type == 'process' and w > 1:
                # Грубая оценка: каждый процесс копирует данные
                estimated_ram_mb = estimated_ram_mb * w * 0.3  # Коэффициент sharing

            results.append({
                "Type": exec_type.upper(),
                "Workers": w,
                "Time_s": round(duration, 3),
                "Throughput": round(len(data) / duration, 2),
                "Peak_RAM_MB": round(estimated_ram_mb, 2)
            })

        return results

    @staticmethod
    def find_min_resources(data, sla_time=120.0, max_ram_mb=1500.0):
        configs = []

        for w in [1, 2, 3, 4]:
            for chunk in [2000, 5000, 10000]:
                try:
                    tracemalloc.start()
                    t0 = time.perf_counter()

                    orch = PredictorOrchestrator(worker_count=w, chunk_size=chunk, executor_type='process')
                    _ = orch.run_inference_parallel(data)

                    duration = time.perf_counter() - t0
                    _, peak_ram = tracemalloc.get_traced_memory()
                    tracemalloc.stop()

                    peak_ram_mb = peak_ram / (1024 ** 2)
                    valid = duration <= sla_time and peak_ram_mb <= max_ram_mb

                    configs.append({
                        "Workers": w,
                        "Chunk": chunk,
                        "Time": duration,
                        "RAM_MB": peak_ram_mb,
                        "Valid": valid
                    })

                except Exception as e:
                    configs.append({
                        "Workers": w,
                        "Chunk": chunk,
                        "Time": 0,
                        "RAM_MB": 0,
                        "Valid": False,
                        "Error": str(e)
                    })

        return configs