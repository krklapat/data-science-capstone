# Project Overview

This project focuses on analyzing and predicting real-time electricity prices within the
Midcontinent Independent System Operator (MISO) energy market to support more effective battery energy
storage trading decisions. Electricity prices fluctuate due to factors such as energy demand, renewable energy
generation, and power plant outages, creating challenges and opportunities for energy storage systems.
The project uses historical MISO electricity market data from 2023 through 2026, including real-time
and day-ahead electricity prices, load forecasts, wind and solar generation, and outage information. Data
preprocessing techniques were applied to clean and combine datasets, and identify unusual electricity prices.
The cleaned data supports the development of predictive models for future electricity prices. Additionally,
battery trading strategies were explored using rule-based decision-making, reinforcement learning, and
mathematical optimization to determine when to purchase, store, or sell electricity. The project aims to
demonstrate how data science, predictive modeling, and optimization techniques can improve electricity
market analysis and support more informed battery trading decisions.

# Project Setup

See [requirements.txt](https://github.com/krklapat/data-science-capstone/blob/main/final_code_report/requirements.txt)

# Overview of Code

Our code is organized in folders in the GitHub, below are hyperlinks to important model development notebooks, as well as our final pipeline.

## Data Preprocessing

[Pre-Processing Pipeline](https://github.com/krklapat/data-science-capstone/blob/main/Data/cleanDATA.ipynb)

## LMP Predictions

[Baseline Model](https://github.com/krklapat/data-science-capstone/blob/main/RT_Predictions/moving_window_baseline.ipynb)

[SARIMAX Model](https://github.com/krklapat/data-science-capstone/blob/main/RT_Predictions/sarimax.ipynb)

[LSTM Model](https://github.com/krklapat/data-science-capstone/blob/main/modelTesting/lstm_final.ipynb)

[ExtraTrees Model](https://github.com/krklapat/data-science-capstone/blob/main/modelTesting/ExtraTreesTest.ipynb)

## Optimization

[Linear Programming](https://github.com/krklapat/data-science-capstone/blob/main/optimization_alg/LP_single_schedule.py)

[Reenforcement Learning](https://github.com/krklapat/data-science-capstone/tree/main/rl-sandbox)

## Final Pipeline

[Pipeline](https://github.com/krklapat/data-science-capstone/blob/main/optimization_alg/pipeline.ipynb)
