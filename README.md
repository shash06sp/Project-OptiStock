# Project OptiStock: Inventory Optimization Predictive System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Libraries](https://img.shields.io/badge/Libraries-Prophet%2C%20Pandas%2C%20SciPy-brightgreen)

![Status](https://img.shields.io/badge/Status-Development-orange)

Two-stage stochastic optimization model that forecasts future product demand using Meta's Prophet library and then suggests the lowest cost weekly ordering policy to minimize total inventory costs.

---

## 1. Project Overview

For any firm that carries inventory, managing the stock is a delicate balancing act. Excess holding costs arise from over-ordering merchandise, while under-ordering can result in stockouts and associated lost sales. It is further complicated by uncertain future demand.

Project OptiStock avoids this problem by formulating it as a two-stage problem. It first forecasts future demand from history and then uses these forecasts in a sophisticated optimization model to select the most cost-effective ordering plan for the next few weeks.

## 2. The Problem: Volatile Demand

The principal difficulty begins with the prediction and understanding of future sales. The past demand of the product is seasonally distributed and has large weekly swings, as indicated below. A good inventory method must possess the capability to forecast these trends.

![Historical Demand Data](hist_demand.png)

## 3. The Solution Pipeline

The project is designed to be a two-module sequential pipeline to address the issue.

### Module A: Demand Forecasting with Prophet

The first is the development of a solid demand forecast. This project uses **Prophet**, a high-level time-series forecasting library developed by Meta. Prophet is intended to precisely model seasonality, holidays, and trends in business data. The model is then trained on historical data to develop a multi-step forecast for the future planning horizon, with ranges of uncertainty.

The output produced by the forecasting module indicates a clear level of anticipated future demand:

![Demand Forecasting Using Prophet](forecast_plot.png)

### Module B: Inventory Optimization
The forecast for demand derived from Module A is then used as a key ingredient for a stochastic optimum inventory model. The primary goal of the model is to **optimize the overall cost**, which is based on:
* **Ordering Costs:** The fixed cost of placing an order.
* **Holding Costs:** The expense of carrying merchandise in stock week-to-week.
* **Stockout Costs:** The financial effect or missed sales due to an inability to fulfill customer demand.

The output of the model is a clear-cut, actionable weekly plan that suggests the best amount to order every week.

## 4. Findings and Business Implications

The final outcome is a sophisticated ordering plan that balances cost and service levels. The following table is an example output, indicating the recommended order quantity for each week from the forecast. This shift allows a firm to move from a reactive "best-guess" ordering practice to a proactive, fact-driven approach.

| Week | Demand Forecast | Optimal Order Quantity | End of Week Inventory | Stockout Quantity |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 126 | 106 | 0 | 20 |
| 2 | 127 | 127 | 0 | 0 |
| 3 | 131 | 131 | 0 | 0 |
| 4 | 133 | 133 | 0 | 0 |
*Note: This serves as a revised and illustrative example of the anticipated ultimate output.*

**Minimum Total Possible Expenditure:** $200.00

## 5. Technical Stack

* **Language:** Python
* **Base Libraries:**
* **Prophet:** For time-series forecasting.
* **Pandas & NumPy:** For data manipulation.
* **SciPy / PuLP:** For mathematical optimization.
* **Matplotlib:** For plotting.

## 6. Present Condition and Subsequent Actions

The project is currently in the final stage of its development.

*  **Module A (Forecasting):** In full working condition.
*  **Module B (Optimization):** The fundamental optimization algorithm has been executed. * ???? **Results Simulation:** The last part of the script, which simulates the weekly inventory flow and prints the results, raises a `NameError` on line 102 of `final.py` that must be fixed. To be followed is to debug this post-optimization report code.

## 7. How to Run

1. Ensure that all required libraries are installed correctly: `pip install pandas numpy scipy prophet matplotlib` 2. Run your command line interface with the main script: ```bash
``` python final.py ```