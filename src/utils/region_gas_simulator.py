import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta


class RegionGasSimulator:
    def __init__(self, num_samples=3000, storage_path="tests/grp_data.csv"):
        self.num_samples = num_samples
        self.storage_path = storage_path

    def get_data(self) -> pd.DataFrame:
        if os.path.exists(self.storage_path):
            print(f"[STORAGE] Загрузка существующего набора: {self.storage_path}")
            return pd.read_csv(self.storage_path, index_col=0, parse_dates=True)
        print(f"[SIM] Генерация данных (N={self.num_samples})...")
        df = self._generate_physics()
        os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
        df.to_csv(self.storage_path)
        return df

    def _generate_physics(self) -> pd.DataFrame:
        N = self.num_samples
        time_index = [datetime.now() + timedelta(seconds=i) for i in range(N)]

        # Наверное нормальные параметры ГРП
        p_in = np.random.normal(0.60, 0.02, N)
        p_out = np.random.normal(0.15, 0.005, N)
        flow = np.random.normal(2500, 100, N)
        vibration = np.random.normal(1.5, 0.2, N)
        vib_freq = np.random.normal(30, 2, N)
        valve_pos = np.random.normal(50, 1.5, N)

        df = pd.DataFrame({
            'p_in': p_in, 'p_out': p_out, 'vibration': vibration,
            'vib_freq': vib_freq, 'flow': flow, 'valve_pos': valve_pos
        }, index=time_index)

        # Инъекция аномалий (последние 20% данных)
        start_anom = int(N * 0.8)
        warn_count = int(N * 0.1)
        crit_count = int(N * 0.1)

        # WARNING: умеренная вибрация (2.5-4.0), p_out 0.11-0.13
        df.iloc[start_anom:start_anom + warn_count, df.columns.get_loc('vibration')] = np.random.normal(3.2, 0.3,
                                                                                                        warn_count)
        df.iloc[start_anom:start_anom + warn_count, df.columns.get_loc('p_out')] = np.random.normal(0.12, 0.005,
                                                                                                    warn_count)

        # CRITICAL: сильная вибрация (>4.5), p_out < 0.09
        df.iloc[start_anom + warn_count:start_anom + warn_count + crit_count,
        df.columns.get_loc('vibration')] = np.random.normal(5.5, 0.5, crit_count)
        df.iloc[start_anom + warn_count:start_anom + warn_count + crit_count,
        df.columns.get_loc('p_out')] = np.random.normal(0.075, 0.005, crit_count)

        # Разметка Ground Truth
        ground_truth = ['NORMAL'] * N
        ground_truth[start_anom:start_anom + warn_count] = ['WARNING'] * warn_count
        ground_truth[start_anom + warn_count:start_anom + warn_count + crit_count] = ['CRITICAL'] * crit_count
        df['ground_truth_state'] = ground_truth

        return df