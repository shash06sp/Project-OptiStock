# ==============================================================================
# PROJECT: Optimizing Inventory Costs through Predictive Analytics
# REVISED VERSION 3: Forcing a non-interactive backend for maximum compatibility.
# ==============================================================================

# --- SECTION 1: IMPORTS AND SETUP ---
import os
import matplotlib
# --- CRITICAL CHANGE: Force a non-interactive backend BEFORE importing pyplot ---
# This often solves issues where plots don't save correctly on different systems.
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from prophet import Prophet
from ortools.sat.python import cp_model
import time

print("--- Script Start: Optimizing Inventory Costs through Predictive Analytics (Debug Mode) ---")

# --- Define absolute paths for output files ---
script_directory = os.path.dirname(os.path.abspath(__file__))
print(f"Script is running from: {script_directory}")
print(f"Plots will be saved to this directory.")

historical_plot_path = os.path.join(script_directory, 'historical_demand_plot.png')
forecast_plot_path = os.path.join(script_directory, 'forecast_plot.png')

# --- SECTION 2: GLOBAL CONFIGURATION ---
N_YEARS_HISTORY = 2
WEEKS_TO_FORECAST = 4
BASE_DEMAND = 100
TREND_FACTOR = 0.5
SEASONALITY_AMPLITUDE = 25
NOISE_LEVEL = 10
REFERENCE_DATE = pd.to_datetime('2025-08-13') 
HOLDING_COST = 2
STOCKOUT_COST = 10
FIXED_ORDER_COST = 50
INITIAL_INVENTORY = 20

# ==============================================================================
# --- MODULE A: DATA SCIENCE - DEMAND FORECASTING ---
# ==============================================================================
print("\n--- Starting Module A: Demand Forecasting ---")

# --- Step A1: Generate Synthetic Historical Sales Data ---
print("Step A1: Generating synthetic historical data...")
total_weeks = N_YEARS_HISTORY * 52
start_date = REFERENCE_DATE - pd.DateOffset(weeks=total_weeks)
dates = pd.date_range(start=start_date, periods=total_weeks, freq='W-SUN')

demand_data = []
for i in range(total_weeks):
    trend = TREND_FACTOR * i
    week_of_year = dates[i].isocalendar().week
    seasonality = SEASONALITY_AMPLITUDE * np.sin(2 * np.pi * week_of_year / 52)
    noise = np.random.normal(0, NOISE_LEVEL)
    weekly_demand = BASE_DEMAND + trend + seasonality + noise
    demand_data.append(max(0, int(weekly_demand)))
history_df = pd.DataFrame({'ds': dates, 'y': demand_data})

# Save the historical data plot
history_df.plot(x='ds', y='y', figsize=(10, 5), title='Generated Weekly Product Demand (Historical)')
plt.grid(True)
print(f"Attempting to save historical plot to: {historical_plot_path}")
plt.savefig(historical_plot_path)
plt.close() # Close the plot object to free up memory
print("Historical data plot save command executed.")

# --- Step A2: Train Prophet Model and Forecast ---
print("Step A2: Training Prophet model...")
model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
model.fit(history_df)
print("Prophet model training finished.")
future_df = model.make_future_dataframe(periods=WEEKS_TO_FORECAST, freq='W-SUN')
forecast_df = model.predict(future_df)

# Save the forecast plot
model.plot(forecast_df)
plt.title('Demand Forecast with Prophet')
print(f"Attempting to save forecast plot to: {forecast_plot_path}")
plt.savefig(forecast_plot_path)
plt.close()
print("Forecast plot save command executed.")

# --- Step A3: Extract Forecast ---
demand_forecast_values = forecast_df['yhat'].tail(WEEKS_TO_FORECAST).round().astype(int).tolist()
print("\n>>> FORECAST COMPLETE <<<")
print(f"DEMAND FORECAST: {demand_forecast_values}")


# ==============================================================================
# --- MODULE B: OPERATIONS RESEARCH - INVENTORY OPTIMIZATION ---
# (This section is unchanged as it was working correctly)
# ==============================================================================
print("\n--- Starting Module B: Inventory Optimization ---")
or_model = cp_model.CpModel()
n_weeks = len(demand_forecast_values)
max_inventory = sum(demand_forecast_values) + INITIAL_INVENTORY
inventory_vars = [or_model.NewIntVar(0, max_inventory, f'inv_{t}') for t in range(n_weeks)]
order_vars = [or_model.NewIntVar(0, max_inventory, f'ord_{t}') for t in range(n_weeks)]
stockout_vars = [or_model.NewIntVar(0, max_inventory, f'so_{t}') for t in range(n_weeks)]
order_binary_vars = [or_model.NewBoolVar(f'ord_bin_{t}') for t in range(n_weeks)]
for t in range(n_weeks):
    previous_inventory = INITIAL_INVENTORY if t == 0 else inventory_vars[t-1]
    or_model.Add(inventory_vars[t] == previous_inventory + order_vars[t] + stockout_vars[t] - demand_forecast_values[t])
    or_model.Add(order_vars[t] > 0).OnlyEnforceIf(order_binary_vars[t])
    or_model.Add(order_vars[t] == 0).OnlyEnforceIf(order_binary_vars[t].Not())
total_holding_cost = sum(HOLDING_COST * iv for iv in inventory_vars)
total_stockout_cost = sum(STOCKOUT_COST * sv for sv in stockout_vars)
total_ordering_cost = sum(FIXED_ORDER_COST * bv for bv in order_binary_vars)
or_model.Minimize(total_holding_cost + total_stockout_cost + total_ordering_cost)
solver = cp_model.CpSolver()
status = solver.Solve(or_model)
print("Optimization finished.")

# ==============================================================================
# --- FINAL RESULTS: THE INTEGRATED SOLUTION ---
# ==============================================================================
print("\n--- Final Results and Business Insights ---")
if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
    results = []
    for t in range(n_weeks):
        results.append({
            'Week': t + 1,
            'Forecasted Demand': demand_forecast_values[t],
            'Optimal Order Quantity': solver.Value(order_vars[t]),
            'Inventory at End of Week': solver.Value(inventory_vars[t]),
            'Stockout Quantity': solver.Value(stockout_vars[t])
        })
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    print(f"\nMinimum Possible Total Cost: ${solver.ObjectiveValue():.2f}")
else:
    print("No optimal solution could be found for the given parameters.")

print("\n--- Script End ---")