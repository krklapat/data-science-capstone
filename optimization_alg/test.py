from LP_single_schedule import milp
from LP_double_schedule import dual_milp
import pandas as pd

data = pd.read_parquet('Data/cleaned_data/merged')
dam_prices = data['lmp_dam']
rtm_prices = data['lmp_rtm']


single_history, single_profit = milp(dam_prices)
dual_history, dual_profit = dual_milp(dam_prices, rtm_prices)

print('Total Profit of Single Schedule:', single_profit)
print('Total Profit of Dual Scheudles:', dual_profit)