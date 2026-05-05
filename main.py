import os
import sys
import signal
import pandas as pd
import numpy as np

# Добавляем корень проекта в путь для корректных импортов
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from src.utils.region_gas_simulator import RegionGasSimulator
from src.core.pipeline.preprocessor import Preprocessor
from src.core.pipeline.predictor import PredictorOrchestrator
from src.core.pipeline.ensemble_aggregator import EnsembleAggregator
from src.utils.metrics import evaluate_performance
from src.utils.visualizer import SystemVisualizer
from src.utils.profiler import ResourceProfiler


def handle_interrupt(signum, frame):
    print("\n[WARN] Прервано пользователем. Завершение работы...")
    sys.exit(0)


signal.signal(signal.SIGINT, handle_interrupt)


def main():
    print("\n" + "=" * 70)
    print("  РАСПРЕДЕЛЁННЫЙ КОМПЛЕКС МОНИТОРИНГА БЕЗОПАСНОСТИ ГРП")
    print("=" * 70)

    config_path = os.path.join(BASE_DIR, 'src', 'config.yaml')

    # ====================================================================
    # [1/4] Загрузка и предобработка данных
    # ====================================================================
    print("\n[1/4] Загрузка и предобработка данных...")
    sim = RegionGasSimulator(num_samples=90_000)  # Оптимально для бенчмарка
    raw_data = sim.get_data()

    preprocessor = Preprocessor()
    processed_data = preprocessor.process(raw_data)

    aggregator = EnsembleAggregator(config_path)
    print(f"[OK] Загружено {len(raw_data)} записей.")

    # ====================================================================
    # [2/4] Оценка эффективности многопроцессорности
    # ====================================================================
    print("\n[2/4] Оценка эффективности многопроцессорности...")
    print("[NOTE] THREADExecutor исключён из бенчмарка: в Python потоки не ускоряют CPU-задачи из-за GIL.")

    profiler = ResourceProfiler()
    perf_results = []

    # Бенчмаркаем только процессы (корректный выбор для CPU-bound инференса)
    print("  Тестируем PROCESSExecutor...")
    results = profiler.benchmark_executor(processed_data, 'process', workers_list=[1, 2, 4])
    perf_results.extend(results)

    perf_df = pd.DataFrame(perf_results)
    print("\nРезультаты бенчмарка:")
    print(perf_df.to_string(index=False))

    # --- ДЕТАЛЬНЫЙ АНАЛИЗ МАСШТАБИРУЕМОСТИ ---
    print("\n" + "=" * 70)
    print("ДЕТАЛЬНЫЙ АНАЛИЗ МАСШТАБИРУЕМОСТИ:")
    print("=" * 70)

    process_results = [r for r in perf_results if r['Type'] == 'PROCESS']

    if len(process_results) >= 2:
        base_time = process_results[0]['Time_s']
        final_time = process_results[-1]['Time_s']
        speedup = base_time / final_time
        ideal_speedup = 4.0
        efficiency = (speedup / ideal_speedup) * 100

        print(f"\nПроцессорная параллелизация (PROCESS):")
        print(f"  - Базовое время (1 воркер)  : {base_time:.2f}с")
        print(f"  - Финальное время (4 воркера): {final_time:.2f}с")
        print(f"  - Фактическое ускорение     : {speedup:.2f}x")
        print(f"  - Идеальное ускорение       : {ideal_speedup:.2f}x")
        print(f"  - Эффективность параллелизации: {efficiency:.1f}%")

        if efficiency > 90:
            print("  -> Отличная масштабируемость!")
        elif efficiency > 70:
            print("  -> Хорошая масштабируемость")
        else:
            print("  -> Эффективность ниже ожидаемой (overhead сериализации IPC).")

    # ====================================================================
    # [3/4] Определение минимально допустимых вычислительных ресурсов
    # ====================================================================
    print("\n" + "=" * 70)
    print("[3/4] Определение минимально допустимых вычислительных ресурсов...")
    print("=" * 70)

    min_res = profiler.find_min_resources(processed_data, sla_time=120.0, max_ram_mb=1500.0)
    valid_configs = [c for c in min_res if c['Valid']]

    if valid_configs:
        best = min(valid_configs, key=lambda x: x['RAM_MB'])
        print(f"\n[OK] Минимальная корректная конфигурация:")
        print(f"   - Workers : {best['Workers']} ядра")
        print(f"   - Chunk   : {best['Chunk']} записей")
        print(f"   - Время   : {best['Time']:.2f}с (SLA: 120с)")
        print(f"   - RAM     : {best['RAM_MB']:.0f}МБ (лимит: 1500МБ)")
        min_workers, min_chunk = best['Workers'], best['Chunk']
    else:
        print("\n[WARN] Требуется увеличение ресурсов")
        min_workers, min_chunk = 2, 5000

    # ====================================================================
    # [4/4] Агрегация решений, анализ переходов и верификация
    # ====================================================================
    print("\n" + "=" * 70)
    print("[4/4] Агрегация решений и верификация безопасности ГРП...")
    print("=" * 70)

    orch = PredictorOrchestrator(worker_count=min_workers, chunk_size=min_chunk, executor_type='process')
    raw_preds = orch.run_inference_parallel(processed_data)
    decisions = [aggregator.aggregate(p) for p in raw_preds]

    y_true = raw_data['ground_truth_state'].tolist()
    y_pred = [d['final_status'] for d in decisions]
    metrics = evaluate_performance(y_true, y_pred)

    final_speedup = process_results[0]['Time_s'] / process_results[-1]['Time_s'] if len(process_results) >= 2 else 1.0
    print(f"\n[RESULTS] Итоговые метрики качества:")
    print(f"  - Accuracy  : {metrics['accuracy']:.2%}")
    print(f"  - F1-Score  : {metrics['f1']:.2%}")
    print(f"  - Speedup   : {final_speedup:.2f}x")

    # Привязка результатов к DataFrame
    processed_data['final_status'] = [d['final_status'] for d in decisions]
    processed_data['safety_score'] = [d['final_safety_score'] for d in decisions]
    processed_data['status_code'] = pd.Series(y_pred).map({'NORMAL': 1, 'WARNING': 0.5, 'CRITICAL': 0}).values

    # --- АНАЛИЗ ВРЕМЕННЫХ ПЕРЕХОДОВ ---
    print("\n[ANALYSIS] Анализ временных переходов состояний:")
    status_series = processed_data['final_status']
    transitions = status_series[status_series != status_series.shift()].dropna()
    print(f"  Найдено смен состояний: {len(transitions)}")
    print("  Первые 5 переходов:")
    for ts, state in list(transitions.items())[:5]:
        print(f"    {ts.strftime('%H:%M:%S')} -> {state}")

    # Поиск длительных критических периодов
    status_groups = (status_series != status_series.shift()).cumsum()
    crit_periods = []
    for (gid, state), grp in processed_data.groupby([status_groups, 'final_status']):
        if state == 'CRITICAL':
            crit_periods.append({"start": grp.index[0], "end": grp.index[-1],
                                 "duration": (grp.index[-1] - grp.index[0]).total_seconds()})

    print(f"  Обнаружено критических периодов: {len(crit_periods)}")
    for i, p in enumerate(crit_periods[:3], 1):
        print(f"    {i}. {p['start'].strftime('%H:%M:%S')} -> {p['end'].strftime('%H:%M:%S')} ({p['duration']:.0f}с)")

    # Экспорт таймлайна для внешних систем
    os.makedirs("reports", exist_ok=True)
    export_df = processed_data[['final_status', 'safety_score']].copy()
    export_df.index.name = 'timestamp'
    export_df.to_csv('reports/predictions_timeline.csv')
    print("\n[EXPORT] Таймлайн предсказаний сохранён в reports/predictions_timeline.csv")

    # Визуализация
    print("\n[PROCESS] Генерация графического отчета...")
    SystemVisualizer.show_advanced_analytics(processed_data, process_results, metrics['confusion_matrix'])

    print("\n" + "=" * 70)
    print("SUCCESS: Проект успешно выполнен. Отчеты сохранены в папке reports/")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()