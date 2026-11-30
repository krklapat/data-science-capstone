from LP_single_schedule import milp
from LP_double_schedule import dual_milp
import pandas as pd

dam_prices = pd.read_parquet('Data/cleaned_data/dam.parquet')
rtm_prices = pd.read_parquet('Data/cleaned_data/rtm.parquet')
dam_prices = dam_prices['lmp']
rtm_prices = rtm_prices['lmp']


single_history, single_profit = milp(dam_prices)
dual_history, dual_profit = dual_milp(dam_prices, rtm_prices)

print('Total Profit of Single Schedule:', single_profit)
print('Total Profit of Dual Scheudles:', dual_profit)