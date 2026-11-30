import pandas as pd
import numpy as np
import pulp

def dual_milp(dam_prices, rtm_prices):
    dam_prices = np.asarray(dam_prices, dtype=float)
    rtm_prices = np.asarray(rtm_prices, dtype=float)
    n = len(rtm_prices)

    #create the optimizatiom model
    model = pulp.LpProblem('Dual_MISO', pulp.LpMaximize)

    #Decisioin Variables
    buy_dam = {i: model.add_variable(f'Buy_dam_{i}', cat='Binary') for i in range(n)}
    buy_rtm = {i: model.add_variable(f'Buy_rtm_{i}', cat='Binary') for i in range(n)}
    sell_dam = {i: model.add_variable(f'Sell_dam_{i}', cat='Binary') for i in range(n)}
    sell_rtm = {i: model.add_variable(f'Sell_rtm_{i}', cat='Binary') for i in range(n)}
    battery = {i: model.add_variable(f'Battery_{i}', cat='Binary') for i in range(n + 1)}

    #Objective Function
    model += pulp.lpSum(dam_prices[i] * sell_dam[i] + rtm_prices[i] * sell_rtm[i]
                        - dam_prices[i] * buy_dam[i] - rtm_prices[i] * buy_rtm[i]
                        for i in range(n)
    )

    #Start full and end empty
    model += battery[0]==1
    model += battery[n]==0

    #battery constraints
    for i in range(n):

        #cannot buy and sell at the same time
        model += buy_dam[i] + buy_rtm[i] + sell_dam[i] + sell_rtm[i] <= 1

        #update battery
        model += (battery[i+1] == battery[i] + buy_dam[i] + buy_rtm[i] - sell_dam[i] - sell_rtm[i])

    #solve model
    model.solve(pulp.PULP_CBC_CMD(msg=False))

    history = []
    total_profit = 0

    for i in range(n):
        #buying form dam
        if pulp.value(buy_dam[i]) > 0.5:
            action = "Buy" 
            market = 'Dam' 
            profit = -dam_prices[i]

        #buying from rtm
        elif pulp.value(buy_rtm[i]) > 0.5:
            action = "Buy"
            market = 'RTM'
            profit = -rtm_prices[i]

        #selling from dam
        elif pulp.value(sell_dam[i]) > 0.5:
            action = 'Sell'
            market = 'DAM'
            profit = dam_prices[i]
        #selling from rtm
        elif pulp.value(sell_rtm[i]) > 0.5:
                    action = 'Sell'
                    market = 'RTM'
                    profit = rtm_prices[i]

        else:
            action = 'Hold'
            market = '-'
            profit  = 0

        total_profit += profit

        history.append({
            'Interval': i + 1,
            'DAM Price': dam_prices[i],
            'RTM rice': rtm_prices[i],
            'Action': action,
            'Market': market,
            'Battery': round(pulp.value(battery[i + 1])),
            'Profit': profit,
            'Cumulative Profit': total_profit
        })
    history = pd.DataFrame(history)

    return history, total_profit
                 

