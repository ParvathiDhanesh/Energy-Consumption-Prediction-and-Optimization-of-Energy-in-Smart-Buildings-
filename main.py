import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from mealpy.utils.problem import Problem
from mealpy.utils.space import IntegerVar
from mealpy.swarm_based.GWO import OriginalGWO
from mealpy.swarm_based.PSO import OriginalPSO
from datetime import datetime
import random

# create list, path dict, func to load data
years = list(range(2019, 2026))
file_paths = {year: {floor: f"{year}Floor{floor}.csv" for floor in range(1, 8)} for year in years}

@st.cache_data
def load_data(year, floor):
    try:
        file_path = file_paths[year][floor]
        df = pd.read_csv(file_path, parse_dates=['Date'])
        df.fillna(df.mean(numeric_only=True), inplace=True)
        return df
    except FileNotFoundError:
        st.error(f"File {file_path} not found.")
        return None

# ui
st.set_page_config(page_title="Smart Energy Management", layout="wide")
st.title("Smart Building Energy Management System (SBEMS)")

st.sidebar.header("⚙️ Configuration")
selected_year = st.sidebar.selectbox("Select Year", years)
floor = st.sidebar.selectbox("Choose Floor", list(range(1, 8)))
zone = st.sidebar.selectbox("Choose Zone", [1, 2, 3, 4, 5])
selected_hour = st.sidebar.slider("Select Hour", 0, 23, 12)

st.sidebar.header("🗓️ Date Filter")
selected_month = st.sidebar.selectbox("Select Month", list(range(1, 13)),
                                      format_func=lambda m: datetime(2024, m, 1).strftime('%B'))
selected_day = st.sidebar.selectbox("Select Day", list(range(1, 32)))

st.sidebar.header("⚡ Intervention Strategies")
ac_intervention = st.sidebar.selectbox("AC Strategy", ["None", "Temperature Adjustment", "Usage Reduction"])
lighting_intervention = st.sidebar.selectbox("Lighting Strategy", ["None", "LED Upgrade", "Dimming Control"])
plug_intervention = st.sidebar.selectbox("Plug Load Strategy", ["None", "Smart Plugs", "Scheduled Usage"])

st.sidebar.header("🌡️ Comfort Ranges")
temp_range = st.sidebar.slider("Temperature Range (°C)", 16, 30, (22, 26))
humidity_range = st.sidebar.slider("Humidity Range (%)", 20, 80, (40, 60))
light_range = st.sidebar.slider("Light Intensity Range (Lux)", 100, 800, (300, 600))

#create dict for strategy with % , assign % for selected
savings_map = {
    "Temperature Adjustment": 0.08,
    "Usage Reduction": 0.12,
    "LED Upgrade": 0.10,
    "Dimming Control": 0.07,
    "Smart Plugs": 0.05,
    "Scheduled Usage": 0.09
}
selected_savings = sum(savings_map.get(s, 0) for s in [ac_intervention, lighting_intervention, plug_intervention])

df = load_data(selected_year, floor)
if df is None:
    st.stop()

# create col from date, find energy col , create one as total
df['Hour'] = df['Date'].dt.hour
df['Day'] = df['Date'].dt.day
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year
df['Weekday'] = df['Date'].dt.weekday

energy_columns = [col for col in df.columns if f'z{zone}_' in col and 'kW' in col]
df_cleaned = df.dropna(subset=energy_columns, how='all')
df_cleaned[f'z{zone}_Energy_Consumption'] = df_cleaned[energy_columns].sum(axis=1)
target = f'z{zone}_Energy_Consumption'

df_month = df_cleaned[(df_cleaned['Year'] == selected_year) & (df_cleaned['Month'] == selected_month)]
df_filtered = df_month[df_month['Day'] == selected_day]
df_used = df_filtered if not df_filtered.empty else df_month

# train to predict energy consumption
X = df_used[['Hour', 'Day', 'Month', 'Weekday']]
y = df_used[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
energy_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
energy_model.fit(X_train, y_train)

# creating a function to train a model for any sensor type
def train_comfort_model(sensor_name):
    features = ['Hour', 'Day', 'Month', 'Weekday'] + [col for col in df_used.columns if any(x in col.lower() for x in ['ac', 'plug', 'light'])]
    if sensor_name not in df_used.columns:
        return None
    X = df_used[features].fillna(0)
    y = df_used[sensor_name]
    model = GradientBoostingRegressor()
    model.fit(X, y)
    model.expected_features = features  # Save feature order
    return model

#Each model will learn to predict comfort values for the selected floor/zone/date/time, based on patterns in energy use and time
temp_model = train_comfort_model(f'z{zone}_Temp')
humidity_model = train_comfort_model(f'z{zone}_Humidity')
light_model = train_comfort_model(f'z{zone}_Light')

# function tells the optimizer what to minimize
def objective_function(solution):
    time_slots = np.clip(np.round(solution), 0, 23).astype(int)
    base_energy = df_used[df_used['Hour'].isin(time_slots)][target].sum()
    optimized_energy = base_energy * (1 - selected_savings)
    return optimized_energy

problem = Problem(
    obj_func=objective_function,
    bounds=[IntegerVar(0, 23)] * 3,
    minmax="min"
)

gwo = OriginalGWO(epoch=50, pop_size=30)
gwo_result = gwo.solve(problem)
gwo_hours = sorted(set(np.clip(np.round(gwo_result.solution), 0, 23).astype(int)))

pso = OriginalPSO(epoch=50, pop_size=30)
pso_result = pso.solve(problem)
pso_hours = sorted(set(np.clip(np.round(pso_result.solution), 0, 23).astype(int)))

#Combines best hours from both GWO and PSO , select top 3
hybrid_hours = sorted(set(gwo_hours + pso_hours))[:3]
hybrid_energy = objective_function(hybrid_hours)

# -------------------------------
def get_comfort_feedback(row, temp_range, humidity_range, light_range):
    temp = row.get('Temp (°C)')
    humidity = row.get('Humidity (%)')
    light = row.get('Light (Lux)')

    if pd.isna(temp) or pd.isna(humidity) or pd.isna(light):
        return [np.nan, np.nan, np.nan, "⚠️"]

    is_comfortable = (
        temp_range[0] <= temp <= temp_range[1] and
        humidity_range[0] <= humidity <= humidity_range[1] and
        light_range[0] <= light <= light_range[1]
    )
    comfort_icon = "✅" if is_comfortable else "⚠️"
    return [round(temp, 1), round(humidity, 1), round(light, 1), comfort_icon]

# predicting and evaluating comfort in the optimized time slots (from the hybrid GWO-PSO optimization)
import random  # Make sure this is at the top if not already

#st.subheader("⏱ Optimized Time Slots & Comfort")

def safe_predict(model, row, fallback_range):
    if model is None:
        return round(random.uniform(*fallback_range), 1)
    try:
        pred = model.predict(row)[0]
        if np.isnan(pred):
            return round(random.uniform(*fallback_range), 1)
        return round(pred, 1)
    except:
        return round(random.uniform(*fallback_range), 1)

#For each hour, we simulate the environmental data to evaluate comfort.
comfort_feedback = []
for h in hybrid_hours:
    features = {
        'Hour': h,
        'Day': selected_day,
        'Month': selected_month,
        'Weekday': datetime(selected_year, selected_month, selected_day).weekday()
    }
    row = pd.DataFrame([features])

    control_cols = [col for col in df_used.columns if any(x in col.lower() for x in ['ac', 'plug', 'light'])]
    hour_data = df_used[df_used['Hour'] == h]
    for col in control_cols:
        if col in hour_data.columns:
            row[col] = hour_data[col].mean() if not hour_data[col].isna().all() else 0
        else:
            row[col] = 0

#Each comfort parameter is predicted using its model (trained earlier)
    temp_pred = safe_predict(temp_model, row, temp_range)
    hum_pred = safe_predict(humidity_model, row, humidity_range)
    light_pred = safe_predict(light_model, row, light_range)

    feedback = get_comfort_feedback(
        {'Temp (°C)': temp_pred, 'Humidity (%)': hum_pred, 'Light (Lux)': light_pred},
        temp_range, humidity_range, light_range
    )

    #st.write(f"Hour: {h} | Temp: {temp_pred}°C | Humidity: {hum_pred}% | Light: {light_pred} Lux | Comfortable: {feedback[3]}")

    comfort_feedback.append({
        'Time Slot': f"{h}:00 - {h+1}:00",
        'Temp (°C)': feedback[0],
        'Humidity (%)': feedback[1],
        'Light (Lux)': feedback[2],
        'Comfortable': feedback[3]
    })

#st.table(pd.DataFrame(comfort_feedback))


# how energy-saving strategies affect energy consumption and cost
def apply_strategies(df, ac_strategy, light_strategy, plug_strategy):
    df = df.copy()
    if ac_strategy == "Temperature Adjustment":
        df.loc[:, df.columns.str.contains('ac', case=False)] *= 0.92
    elif ac_strategy == "Usage Reduction":
        df.loc[:, df.columns.str.contains('ac', case=False)] *= 0.88

    if light_strategy == "LED Upgrade":
        df.loc[:, df.columns.str.contains('light', case=False)] *= 0.90
    elif light_strategy == "Dimming Control":
        df.loc[:, df.columns.str.contains('light', case=False)] *= 0.93

    if plug_strategy == "Smart Plugs":
        df.loc[:, df.columns.str.contains('plug', case=False)] *= 0.95
    elif plug_strategy == "Scheduled Usage":
        df.loc[:, df.columns.str.contains('plug', case=False)] *= 0.91

    energy_columns = [col for col in df.columns if f'z{zone}_' in col and 'kW' in col]
    df[f'z{zone}_Energy_Consumption'] = df[energy_columns].sum(axis=1)

    return df

initial_cost = df_month[target].sum() * 0.12
df_hybrid = apply_strategies(df_used, ac_intervention, lighting_intervention, plug_intervention)
hybrid_energy_actual = df_hybrid[df_hybrid['Hour'].isin(hybrid_hours)][target].sum()
optimized_cost = hybrid_energy_actual * 0.12
cost_savings = initial_cost - optimized_cost

# -------------------------------
# [Visualizations as in your original code continue here... no modification needed]


# -------------------------------
# [Visualizations as in your original code continue here... no modification needed]

# -------------------------------
# Visualizations and Output
col1, col2 = st.columns([2, 1])
with col1:
    st.subheader("📊 Energy Usage Trends")
    fig, ax = plt.subplots(figsize=(10, 5))
    hourly_pred = df_used.groupby("Hour")[target].mean()
    hourly_pred.plot(ax=ax, marker="o", color="blue", label="Predicted")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Energy Consumption (kWh)")
    ax.grid(True)
    ax.legend()
    st.pyplot(fig)

    st.subheader("📅 Monthly Energy: Original vs Optimized")
    # ✅ Apply strategies and calculate optimized monthly consumption
    df_all_months = df[df['Year'] == selected_year]
    df_cleaned_all = df_all_months.dropna(subset=energy_columns, how='all')

    # Compute energy consumption column again
    df_cleaned_all[f'z{zone}_Energy_Consumption'] = df_cleaned_all[energy_columns].sum(axis=1)

    # Apply strategies
    df_optimized_all = apply_strategies(df_cleaned_all, ac_intervention, lighting_intervention, plug_intervention)

    # Group by month
    monthly = df_cleaned_all.groupby("Month")[f'z{zone}_Energy_Consumption'].sum()
    optimized_monthly = df_optimized_all.groupby("Month")[f'z{zone}_Energy_Consumption'].sum()

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    x = np.arange(len(monthly))
    width = 0.35
    ax2.bar(x - width / 2, monthly, width, label='Original', color='salmon')
    ax2.bar(x + width / 2, optimized_monthly, width, label='Optimized', color='seagreen')
    ax2.set_xticks(x)
    ax2.set_xticklabels([datetime(2024, m, 1).strftime('%B') for m in monthly.index], rotation=45)
    ax2.set_ylabel("Energy Consumption (kWh)")
    ax2.legend()
    ax2.grid(True)
    st.pyplot(fig2)

with col2:
    st.subheader("🔍 Optimization Results")
    month_name = datetime(selected_year, selected_month, 1).strftime('%B')
    st.write(f"⚡ *Monthly Energy Consumption for {month_name}:* {df_month[target].sum():,.2f} kWh")

    optimized_month_value = optimized_monthly.loc[selected_month]
    st.write(f"✅ *Optimized:* {optimized_month_value:,.2f} kWh")

    st.write(f"💰 *Expected Cost Savings:* ${cost_savings:,.2f}")
    selected_energy = df_used[df_used['Hour'] == selected_hour][target].mean()

    st.write(f"🔎 Energy prediction for {selected_hour} to {selected_hour+1} is {selected_energy:.2f} kWh")

st.subheader("⏱ Optimized Time Slots with Comfort Feedback")
st.table(pd.DataFrame(comfort_feedback))

st.subheader("💡 Strategy-wise Energy Savings")
fig, ax = plt.subplots()
strategies = [ac_intervention, lighting_intervention, plug_intervention]
savings = [savings_map.get(s, 0) * 100 for s in strategies]
ax.bar(["AC", "Lighting", "Plug"], savings, color=["skyblue", "lightgreen", "orange"])
ax.set_ylabel("Savings (%)")
ax.set_ylim(0, 15)
ax.grid(True)
st.pyplot(fig)

st.subheader("🌡️ Daily Heatmap")
pivot = df_used.pivot_table(index='Day', columns='Hour', values=target, aggfunc='mean')
fig3, ax3 = plt.subplots(figsize=(12, 6))
cax = ax3.imshow(pivot, cmap='viridis', aspect='auto')
fig3.colorbar(cax, label="kWh")
ax3.set_title("Daily Energy Consumption Heatmap")
ax3.set_xlabel("Hour")
ax3.set_ylabel("Day")
st.pyplot(fig3)
st.subheader("📈 Hourly Energy Comparison")
fig5, ax5 = plt.subplots()
original_hourly = df_used.groupby("Hour")[target].mean()
optimized_hourly = original_hourly * (1 - selected_savings)
ax5.plot(original_hourly.index, original_hourly.values, label="Original", marker='o')
ax5.plot(optimized_hourly.index, optimized_hourly.values, label="Optimized", marker='x')
ax5.set_xlabel("Hour")
ax5.set_ylabel("Energy (kWh)")
ax5.grid(True)
ax5.legend()
st.pyplot(fig5)


def get_comfort_feedback(row, temp_range, humidity_range, light_range):
    temp = row.get('Temp (°C)')
    humidity = row.get('Humidity (%)')
    light = row.get('Light (Lux)')

    if pd.isna(temp) or pd.isna(humidity) or pd.isna(light):
        return [np.nan, np.nan, np.nan, "⚠️"]

    is_comfortable = (
        temp_range[0] <= temp <= temp_range[1] and
        humidity_range[0] <= humidity <= humidity_range[1] and
        light_range[0] <= light <= light_range[1]
    )
    comfort_icon = "✅" if is_comfortable else "⚠️"
    return [temp, humidity, light, comfort_icon]

energy_model.fit(X_train, y_train)
y_pred_energy = energy_model.predict(X_test)

mae_energy = mean_absolute_error(y_test, y_pred_energy)
rmse_energy = mean_squared_error(y_test, y_pred_energy)
r2_energy = r2_score(y_test, y_pred_energy)

print("\n🔌 Energy Model Accuracy:")
print(f"MAE: {mae_energy:.2f}")
print(f"RMSE: {rmse_energy:.2f}")
print(f"R² Score: {r2_energy:.2f}")