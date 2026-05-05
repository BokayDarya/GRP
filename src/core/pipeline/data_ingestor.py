import pandas as pd
from ...utils.region_gas_simulator import RegionGasSimulator

class DataIngestor:
    def __init__(self, mode: str = 'simulator'):
        self.mode = mode
        self.simulator = RegionGasSimulator()

    def fetch_data(self, samples: int = 100) -> pd.DataFrame:
        """Получение данных типо от прибора «регионгаз»"""
        if self.mode == 'simulator':
            return self.simulator.get_data()
        return pd.DataFrame()