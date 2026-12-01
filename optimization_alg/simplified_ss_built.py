#Library Imports

import pandas as pd
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
from gymnasium import spaces
from collections import deque
import json

#Saved weights for simple architecture full schedule
saved_weights = {"net.0.weight": [[-0.1322421133518219, 0.26281970739364624, -87.19857025146484], [-0.6452824473381042, 1.6268410682678223, -88.05819702148438], [-1.7821695804595947, 3.8823463916778564, 18.993791580200195], [-0.15909770131111145, 0.05147700756788254, 8.351544380187988], [2.0568861961364746, -1.6621599197387695, 60.48615264892578], [0.852855384349823, -0.8317689299583435, 52.93486022949219], [3.495589256286621, -2.2769088745117188, -17.2606201171875], [4.088387966156006, -3.619629383087158, -17.709636688232422]], "net.0.bias": [36.21276092529297, 1.796870231628418, -42.97705841064453, -9.4787015914917, 17.98252296447754, -44.44937515258789, 10.328938484191895, 28.639665603637695], "net.2.weight": [[-5.8002095222473145, -3.8994922637939453, 0.014033338986337185, 0.18965183198451996, -0.503851056098938, -3.038580894470215, -1.339990496635437, -0.8997951149940491], [-0.22617024183273315, 0.012765258550643921, -0.35616621375083923, -0.42069315910339355, -0.13709411025047302, -0.23462429642677307, 0.11434289813041687, -0.15271787345409393], [-11.859766960144043, 4.2321038246154785, -0.865298330783844, -2.597285270690918, -0.3473905920982361, 9.984952926635742, 2.674980878829956, -2.145801305770874], [6.727107048034668, -5.186364650726318, 2.16225004196167, -0.39100414514541626, -0.472013384103775, 12.0911226272583, 1.794113039970398, -3.2143664360046387], [-0.7029504776000977, -1.0923385620117188, -0.23042328655719757, -0.2368200272321701, -1.4215829372406006, 0.970259428024292, -3.243077516555786, 0.7274445295333862], [-39.640846252441406, 5.99970817565918, 0.39987993240356445, 0.35324931144714355, 3.017949342727661, -13.337930679321289, -0.745140790939331, -0.25383323431015015], [-6.229129791259766, -0.0849991962313652, -0.009542582556605339, -0.22356900572776794, -0.24480028450489044, 0.02375001087784767, -1.048855185508728, -0.34545111656188965], [0.007714462000876665, -0.09671682119369507, -0.1905815750360489, -0.03160703182220459, -0.21558307111263275, 0.1053139716386795, -0.3832363188266754, -0.10237433016300201]], "net.2.bias": [-8.7102689743042, -0.3319489061832428, -45.99504852294922, -54.06668472290039, -7.274255275726318, -53.014244079589844, -5.001010417938232, -0.43686947226524353], "net.4.weight": [[-0.7302497029304504, 0.2795209586620331, -0.3551865220069885, 0.3934228718280792, -0.031870052218437195, -0.4770267903804779, -0.4406009018421173, 0.28109148144721985], [0.21558637917041779, 0.0071359677240252495, -0.03430158644914627, 0.2544076442718506, 0.8361011147499084, 0.20226021111011505, 0.937075138092041, -0.28492385149002075], [-1.8616310358047485, 0.14693821966648102, 0.13175134360790253, 0.14758756756782532, 0.6678173542022705, 0.07602746039628983, 0.3209421634674072, 0.2036692202091217]], "net.4.bias": [117.0135269165039, 126.82160186767578, 144.81932067871094]}


ACTION_MAP = {0:-1, 1:0, 2:1}

total_rewards = []
total_profits = []


# 1. Custom Gymnasium Environment
class BatteryEnv(gym.Env):
    def __init__(self):
        super().__init__()
        # State space: 3 dimensions
            # First 2 dimensions
                # Continuous vector from -infinity to infinity containing
                # Represents a 2 hour energy price schedule
                # This could be bounded if the training time is too high using a floor/ceiling. 
                # If the price is negative, you'll buy and if the price is really high, you'll sell. We're more interested in the middle range
            # 3rd dimension
                # Capacity of the battery 

        low = np.append(np.full(2, -np.inf, dtype=np.float32), 0.0)
        high = np.append(np.full(2, np.inf, dtype=np.float32), 1.0)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        # Action space: -1, 0, 1. Buy: -1, Hold: 0, Sell: 1. Represents the multiplier for the reward.  
            # Mapped by Action Map to get from {0,1,2} to {-1,0,1}
        self.action_space = spaces.Discrete(3)
        self.hours_passed = 0
        self.state = np.append([0,0], 0) #Append an empty battery capacity to the 2h schedule to form the state space

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = np.append([0,0],0) #Append an empty battery capacity to the 2h schedule to form the state space
        self.hours_passed = 0
        return self.state, {}

    def get_action_mask(self, state):
        capacity = state[2]
        #print("state: ", state)
        #print("capacity: ", capacity)
        mask = np.array([True, True, True], dtype=bool)
        if capacity == 0:
            mask[2] = False     #Disallow selling if the battery is empty
        elif capacity == 1:
            mask[0] = False     #Disallow buying if the battery is full
        else:
            print("Zack Warning: The capacity was neither 0 nor 1")
        #print(mask)
        return mask


    def step(self, action):
        current_price = self.state[0]
        #print(price_schedule)

        #print(action_schedule)
        actual_action = ACTION_MAP[action]   #Convert from action space {0,1,2} to reward multiplier {-1,0,1}
    
        #Calculate the reward of the decisions we made
        profit = actual_action * current_price
        reward = profit
        #print(f"Action: {actual_action}, reward: {reward}, profit: {profit}")

        old_capacity = self.state[2]
        new_capacity = old_capacity - actual_action     
            #If the old capacity is 0 (empty), actual action is -1 (buy), new capacity = 0 - (-1) = 1 (full)
            #If old capacity is 1 (full), actual action is 1 (sell), new capacity = 1 - (1) = 0 (empty)
        #print("Old Capacity: ", old_capacity)
        #print("Actual Action: ", actual_action)
        #print("New Capacity: ", new_capacity)

        #self.state = np.append(dam["lmp"][self.hours_passed : self.hours_passed+2],new_capacity)   #Move the schedule to the next 2 forecast as well as update the battery capacity
        
        
        return self.state, reward, profit, {}

    def get_batch_action_mask(self, states_tensor):
        """
        states_tensor: shape (batch_size, 3) where index 2 is battery capacity (0.0 or 1.0).
        Returns a boolean tensor of shape (batch_size, 3).
        """
        batch_size = states_tensor.shape[0]
        mask = torch.ones((batch_size, 3), dtype=torch.bool, device=states_tensor.device)
        cap = states_tensor[:, 2]

        mask[cap == 0, 2] = False  # Cannot sell when empty
        mask[cap == 1, 0] = False  # Cannot buy when full
        return mask





class DQN(nn.Module):
    def __init__(self, state_dim=3, action_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 8),
            nn.ReLU(),
            nn.Linear(8, 8),
            nn.ReLU(),
            nn.Linear(8, action_dim)
        )

    def forward(self, x):
        return self.net(x)


# Convert lists to tensors and load into the model
state_dict = {key: torch.tensor(val, dtype=torch.float32) for key, val in saved_weights.items()}

model = DQN(state_dim=3, action_dim=3)
model.load_state_dict(state_dict)
model.eval()  # Switch to inference model


import numpy as np

env = BatteryEnv()

capacity = 0
last_action = 1

profit = 0


def decide(current_price, next_price, capacity):
    state = np.array([current_price, next_price, capacity], dtype=np.float32)  # [price_t, price_t+1, capacity]
    mask = env.get_action_mask(state)                      # boolean array of shape (3,)

    with torch.no_grad():
        q_values = model(torch.from_numpy(state))
        q_values[~torch.tensor(mask, dtype=torch.bool)] = float("-inf")
        best_action_idx = int(q_values.argmax().item())
        #print(f"Action: {ACTION_MAP[best_action_idx]}, current price: {current_price}, next price: {next_price}, capacity: {capacity}")
        best_action = best_action_idx -1
        profit += current_price * (best_action)
    return best_action, profit

