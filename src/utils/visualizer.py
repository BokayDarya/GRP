import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os


class SystemVisualizer:
    @staticmethod
    def show_advanced_analytics(df, perf_log, cm):
        fig, axes = plt.subplots(2, 2, figsize=(16, 11))
        sns.set_theme(style="whitegrid")

        workers = [r['Workers'] for r in perf_log]
        tp = [r['Throughput'] for r in perf_log]
        axes[0, 0].plot(workers, tp, marker='o', markersize=10, linewidth=3, color='#2980b9')
        axes[0, 0].set_title("Бенчмарк: Масштабируемость системы", fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel("Количество воркеров (процессов)")
        axes[0, 0].set_ylabel("Записей в секунду")

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1],
                    xticklabels=["NORM", "WARN", "CRIT"], yticklabels=["NORM", "WARN", "CRIT"])
        axes[0, 1].set_title("Матрица верификации состояний", fontsize=14, fontweight='bold')

        numeric_df = df.select_dtypes(include=[np.number])
        sns.heatmap(numeric_df.corr(), cmap='coolwarm', ax=axes[1, 0], annot=True, fmt='.2f')
        axes[1, 0].set_title("Корреляция физических параметров ГРП", fontsize=14, fontweight='bold')

        if 'safety_score' in df.columns:
            axes[1, 1].plot(df['safety_score'].tail(500).values, color='#c0392b', linewidth=2)
            axes[1, 1].axhline(y=0.40, color='black', linestyle='--', label='Критический порог')
            axes[1, 1].set_title("Динамика Safety Score (Последние 500 тактов)", fontsize=14, fontweight='bold')
            axes[1, 1].set_ylim(0, 1.1)
            axes[1, 1].legend()

        plt.tight_layout()
        os.makedirs("reports", exist_ok=True)
        plt.savefig("reports/final_analytics_dashboard.png", dpi=150)
        print("[INFO] Дашборд сохранен в 'reports/final_analytics_dashboard.png'")
        plt.show()