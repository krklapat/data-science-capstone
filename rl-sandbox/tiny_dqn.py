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



#Global Constants

TRAINING_ITERATIONS = 1000
ACTION_MAP = {0:-1, 1:0, 2:1} 
#This is used to convert indices which need to be used in the replay buffer and tensor qnet into (Buy:-1, Hold:0, Sell:1) to work as a multiplier for the reward function



#Data Import 
dam = {}
dam["lmp"] = [24,26,17,19,34,38,101,54,17,-4,4,20,24,33,44,44,40,39,35,30,27,29,28,28.5]
avg_lmp = np.mean(dam["lmp"])
dam["lmp"]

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
        self.state = np.append(dam["lmp"][0:2], 0) #Append an empty battery capacity to the 2h schedule to form the state space

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = np.append(dam["lmp"][0:2],0) #Append an empty battery capacity to the 2h schedule to form the state space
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
        if actual_action == -1: #Action: Buy
            reward = avg_lmp - current_price
        elif actual_action == 0:    #Action: Hold
            reward = 0
        elif actual_action == 1:    #Action: Sell
            reward = current_price - avg_lmp
        else:
            raise Exception(f"{actual_action} is not a real action")
        profit = actual_action * current_price
        #reward = profit
        #print(f"Action: {actual_action}, reward: {reward}, profit: {profit}")


        self.hours_passed += 1
        if self.hours_passed + 2 >= len(dam["lmp"]):
            terminated = True   #End the episode when we've reached the end of the data
            truncated = False   #Truncated is only for artifical stoppages, which we will not have
        else:
            terminated = False   #Single step
            truncated = False

        old_capacity = self.state[2]
        new_capacity = old_capacity - actual_action     
            #If the old capacity is 0 (empty), actual action is -1 (buy), new capacity = 0 - (-1) = 1 (full)
            #If old capacity is 1 (full), actual action is 1 (sell), new capacity = 1 - (1) = 0 (empty)
        #print("Old Capacity: ", old_capacity)
        #print("Actual Action: ", actual_action)
        #print("New Capacity: ", new_capacity)

        self.state = np.append(dam["lmp"][self.hours_passed : self.hours_passed+2],new_capacity)   #Move the schedule to the next 2 forecast as well as update the battery capacity
        
        
        return self.state, reward, profit, terminated, truncated, {}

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


# 2. Q-Network Architecture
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
        self.state_dim = state_dim
        self.action_dim = action_dim

    def forward(self, x):
        
        out = self.net(x)
        #print("forward 1: ", out)
        #out = out.view(-1, self.state_dim, self.action_dim)
        #print("forward 2: ", out)
        return out


# 3. Environment & Model Initialization
env = BatteryEnv()
q_net = DQN()
target_net = DQN()
target_net.load_state_dict(q_net.state_dict())

optimizer = optim.Adam(q_net.parameters(), lr=1e-3)
memory = deque(maxlen=5000)

gamma = 0.99
epsilon = 1
epsilon_min = 0.01
epsilon_decay = 0.99
batch_size = 32


# 4. Training Loop
for episode in range(TRAINING_ITERATIONS):
    total_reward = 0
    total_profit = 0
    if (episode % 25) == 0:
        pass
        #print(f"Episode {episode}/{TRAINING_ITERATIONS}")
    state, _ = env.reset()
    done = False
    
    while not done:
        state = env.state
        #print(env.hours_passed)
        action_mask = env.get_action_mask(state)
        valid_action_indices = np.where(action_mask)[0]

        # Epsilon-greedy action selection
        #print("Epsilon: ", epsilon)
        if random.random() < epsilon:
            action = np.random.choice(valid_action_indices)
            #print("type 1: ", action)
        else:
            with torch.no_grad():
                state_t = torch.FloatTensor(state)
                #print("state ", state_t)
                #print("qnet ", q_net(state_t))
                #print(q_net(state_t).shape)
                a = state_t
                #print("a: ", a)
                b = q_net(a)
                b[~action_mask] = float('-inf')
                #print("b: ", b)
                c = b.argmax()
                #print("c: ", c)
                d = c.squeeze(0)
                #print("d: ", d)
                e = d.tolist()
                #print("e: ", e)
                action = e
                #print("type 2 ", action)


        next_state, reward, profit, terminated, truncated, _ = env.step(action)
        total_reward += reward
        total_profit += profit
        done = terminated or truncated
        memory.append((state, action, reward, next_state, done))

        # Replay Buffer Sampling & Network Update
        if len(memory) >= batch_size:
            batch = random.sample(memory, batch_size)
            s_arr, a_arr, r_arr, ns_arr, d_arr = zip(*batch)

            states = torch.FloatTensor(np.array(s_arr))
            actions = torch.LongTensor(a_arr).unsqueeze(1)
            rewards = torch.FloatTensor(r_arr)
            next_states = torch.FloatTensor(np.array(ns_arr))
            dones = torch.FloatTensor(d_arr)

            # Compute current Q(s, a)
            z = states
            #print("z: ", z)
            y = q_net(z)
            #print("y: ", y)
            x = y.gather(1,actions)
            w = x.squeeze(1)
            q_values = w
        

            # Target Q-value using Bellman Equation
            with torch.no_grad():
                next_q_values = target_net(next_states)  # shape: (batch_size, 3)
                next_masks = env.get_batch_action_mask(next_states)

                # Mask invalid actions in next_state before taking max
                masked_next_q = next_q_values.masked_fill(~next_masks, -1e9)
                max_next_q = masked_next_q.max(dim=1)[0]

                # When done == 1, future Q is 0 regardless of mask
                targets = rewards + gamma * max_next_q * (1.0 - dones)

            loss = nn.MSELoss()(q_values, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    if episode % 20 == 0:
        target_net.load_state_dict(q_net.state_dict())
    params_dict = {k: v.tolist() for k, v in q_net.state_dict().items()}

    total_rewards.append(float(total_reward))
    total_profits.append(float(total_profit))

    if episode % 25 == 0:
        print(f"Episode {episode/25}/{TRAINING_ITERATIONS/25}")
        print("Total Reward: ", total_reward)
        print("Total Profit: ", total_profit)
print("SAVED_WEIGHTS =", json.dumps(params_dict))
print(total_rewards)
pd.DataFrame(total_profits).to_csv("profit.csv")


