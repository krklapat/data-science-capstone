from LP_single_schedule import milp
from LP_double_schedule import dual_milp
import pandas as pd
import numpy as np

data = pd.read_parquet('Data/cleaned_data/merged.parquet')
dam_prices = data['lmp_dam'].iloc[:288]
rtm_prices = data['lmp_rtm'].iloc[:288]

dam_prices = np.nan_to_num(dam_prices, nan=0.0)
rtm_prices = np.nan_to_num(rtm_prices, nan=0.0)

single_history, single_profit = milp(rtm_prices)
dual_history, dual_profit = dual_milp(dam_prices, rtm_prices)

print('Total Profit of Single Schedule:', single_profit)
print('Total Profit of Dual Scheudles:', dual_profit)