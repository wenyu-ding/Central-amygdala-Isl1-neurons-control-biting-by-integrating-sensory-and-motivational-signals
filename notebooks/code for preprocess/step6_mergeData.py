import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
os.chdir("C:/Users/ding/Documents/WenyuAnalysis/WenyuAnalysis/data/processed/")
traces = pd.read_csv('228_cold_celltraces.csv', index_col=0)
df = pd.read_csv("228_cold_behavior.csv",index_col="Time")
df.columns = df.columns.get_level_values(0)
model = joblib.load('228_cold_behavior_time_to_ca_time_model.joblib')
behavior = df
# Reset the index to make Time a column
behavior = behavior.reset_index()

# Use the Time column for prediction
behavior = behavior.dropna(subset=["Time"])
behavior["CaTime"] = model.predict(behavior[["Time"]].values)
f = traces.melt(ignore_index=False, var_name='Cell', value_name='F')
f2 = f.reset_index().copy()
print(f2.columns)  # confirm Time exists
print(behavior[["Time", "CaTime", "lick"]].query("lick == 1.0"))

f2['lick'] = 0.0

Time_step = 0.099920

for _, row in behavior.iterrows():
    ca_time = row["CaTime"]
    lick_val = row["lick"]
    #bite_flag = row["biting"]
    
    # Match Time values in f2 within ± Time_step/2 of CaTime
    mask = abs(f2["Time"] - ca_time) < (Time_step / 2)
    
    # Only assign if there's a match
    if mask.any():
        if (f2.loc[mask, "lick"] != 1.0).any():
            f2.loc[mask, "lick"] = lick_val
            #f2.loc[mask, "bite"] = bite_flag
            
        if lick_val == 1.0:
            print("lick at 1.0 assigned at CaTime:", ca_time)

f2.to_csv('C:/Users/ding/Documents/WenyuAnalysis/WenyuAnalysis/data/final/228_cold_lick_label.csv', index=False)
