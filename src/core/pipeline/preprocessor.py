import pandas as pd
import numpy as np


class Preprocessor:
    def process(self, df: pd.DataFrame) -> pd.DataFrame:
        df_clean = df.copy()
        numeric_cols = ['p_in', 'p_out', 'vibration', 'vib_freq', 'flow', 'valve_pos']
        for col in numeric_cols:
            df_clean[col] = df_clean[col].astype(float)

        dp = (df_clean['p_in'] - df_clean['p_out']).abs()
        df_clean['delta_p'] = dp
        df_clean['cv_factor'] = df_clean['flow'] / (np.sqrt(df_clean['delta_p']) + 1e-7)
        df_clean[numeric_cols + ['delta_p', 'cv_factor']] = df_clean[
            numeric_cols + ['delta_p', 'cv_factor']].interpolate(method='linear').ffill().bfill()

        return df_clean