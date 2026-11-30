# F1 Pit Strategy Optimization

Jack O'Connor

# Introduction
In Formula 1 strategy there is one decision that every team has to make every single race, and that is **when to pit and how many times**.

It sounds simple, but it is one of the most important decisions of the weekend. You can have the fastest car on the grid and still lose the race because you stopped one time too many, or one time too few.

To understand why this is such a hard question, first we need to understand the basic trade-off behind it.

# The Basic Trade-Off
Imagine you are the race strategist for a team at the Bahrain Grand Prix. It is lap 17 and your driver radios in: "the tires are going off."

You check your screen and you have two options:

- **Stay out.** You don't lose any time in the pit lane, but every lap on these old tires is slower than the last.
- **Pit now.** You lose around 25 seconds driving through the pit lane, but you come out on fresh tires that are much faster.

So far so good...

However, the tires don't fall off a cliff all at once. They lose a little bit of time every single lap, and those little bits add up. If a set of tires gets 0.1 seconds slower every lap, then after 30 laps you are losing 3 seconds *per lap* compared to new tires. Pit too often and you throw away 25 seconds every time. Pit too little and you bleed time on worn-out tires.

That is the fundamental question of race strategy: **is the time I lose by stopping smaller than the time I lose by not stopping?**

# A question more complicated
Now teams don't only decide one stop. They decide the number of stops and the length of every stint, and the answer changes from track to track. Let's imagine how this would look like on a strategist's screen for a 57-lap race.


```python
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
```


```python
race_laps = 57
deg_per_lap = 0.10   # seconds slower per lap of tire age (made up for now)
pit_loss = 25        # seconds lost in the pit lane (made up for now)

def time_lost(stints):
    tire_time = sum(deg_per_lap * L * (L - 1) / 2 for L in stints)
    pit_time = pit_loss * (len(stints) - 1)
    return tire_time, pit_time

strategies = {
    "0 stops": [57],
    "1 stop": [29, 28],
    "2 stops": [19, 19, 19],
    "3 stops": [15, 14, 14, 14],
}

toy = pd.DataFrame(
    [(name, *time_lost(stints)) for name, stints in strategies.items()],
    columns=["strategy", "Tire wear", "Pit lane"]
).set_index("strategy")

toy.plot(kind="bar", stacked=True, figsize=(8, 5), color=["#e67e22", "#2c3e50"])
plt.title("Time Lost per Strategy (Made-Up Numbers)")
plt.ylabel("Seconds lost")
plt.xlabel("")
plt.xticks(rotation=0)
plt.show()
```


    
![png](README_files/README_3_0.png)
    


Let's imagine we have this on our screen. Each extra stop adds 25 seconds of pit lane time (dark), but cuts the tire wear time (orange) a lot, because the stints get shorter. The best strategy is the shortest bar.

With these made-up numbers, it is close between 1 and 2 stops. But "made up" is the problem. The real answer depends on two numbers that change at every track:

1. **How fast the tires wear** (degradation), and
2. **How much a pit stop costs** (pit loss).

If we can measure those two numbers from real data, we can let an optimization model find the best strategy for us, and then check it against what the real teams did. That is what this project does!

# Pit Strategy Optimization

## The Data
For this worked example we will use the Formula 1 World Championship dataset (the Ergast data that is on Kaggle), which covers every race from 1950 until today. It looks a lot like a real database, with separate tables that connect with IDs, so let's check it out.

_Importing some libraries_


```python
import statsmodels.formula.api as smf
import pulp

sns.set_theme(style="whitegrid")
NA = "\\N"  # the dataset uses \N for missing values

races = pd.read_csv("data/races.csv", na_values=NA)
results = pd.read_csv("data/results.csv", na_values=NA)
pit_stops = pd.read_csv("data/pit_stops.csv", na_values=NA)
lap_times = pd.read_csv("data/lap_times.csv", na_values=NA)
drivers = pd.read_csv("data/drivers.csv", na_values=NA)
```

The three tables that matter most for us are:

- `lap_times`: one row for every lap of every driver
- `pit_stops`: one row for every pit stop, with the lap it happened on and how long it took
- `races`: the name, year and round of each race


```python
lap_times.head()
```




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>raceId</th>
      <th>driverId</th>
      <th>lap</th>
      <th>position</th>
      <th>time</th>
      <th>milliseconds</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>479</td>
      <td>137</td>
      <td>1</td>
      <td>1</td>
      <td>1:42.085</td>
      <td>102085</td>
    </tr>
    <tr>
      <th>1</th>
      <td>479</td>
      <td>137</td>
      <td>2</td>
      <td>2</td>
      <td>1:36.287</td>
      <td>96287</td>
    </tr>
    <tr>
      <th>2</th>
      <td>479</td>
      <td>137</td>
      <td>3</td>
      <td>2</td>
      <td>1:34.627</td>
      <td>94627</td>
    </tr>
    <tr>
      <th>3</th>
      <td>479</td>
      <td>137</td>
      <td>4</td>
      <td>2</td>
      <td>1:34.041</td>
      <td>94041</td>
    </tr>
    <tr>
      <th>4</th>
      <td>479</td>
      <td>137</td>
      <td>5</td>
      <td>2</td>
      <td>1:33.699</td>
      <td>93699</td>
    </tr>
  </tbody>
</table>
</div>




```python
pit_stops.head()
```




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>raceId</th>
      <th>driverId</th>
      <th>stop</th>
      <th>lap</th>
      <th>time</th>
      <th>duration</th>
      <th>milliseconds</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>258</td>
      <td>100</td>
      <td>1</td>
      <td>1</td>
      <td>14:01:34</td>
      <td>49.111</td>
      <td>49111.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>258</td>
      <td>79</td>
      <td>1</td>
      <td>17</td>
      <td>14:20:46</td>
      <td>28.482</td>
      <td>28482.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>258</td>
      <td>57</td>
      <td>1</td>
      <td>18</td>
      <td>14:22:35</td>
      <td>43.745</td>
      <td>43745.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>258</td>
      <td>71</td>
      <td>1</td>
      <td>18</td>
      <td>14:23:00</td>
      <td>21.992</td>
      <td>21992.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>258</td>
      <td>105</td>
      <td>1</td>
      <td>19</td>
      <td>14:24:39</td>
      <td>27.693</td>
      <td>27693.0</td>
    </tr>
  </tbody>
</table>
</div>



As you can see, the `milliseconds` column in `lap_times` is the lap time, and the `milliseconds` column in `pit_stops` is the total time the driver spent in the pit lane, from the entry line to the exit line. That second number is exactly our **pit loss**.

For this project we will focus on the **2024 season**. First we create a small helper function that gives us the laps and the stops for any race, so we don't have to filter every time.


```python
season = races[races["year"] == 2024].sort_values("round")

def get_race(race_name: str, year: int = 2024):
    race_id = races.query("year == @year and name == @race_name")["raceId"].iloc[0]
    laps = lap_times[lap_times["raceId"] == race_id].copy()
    stops = pit_stops[pit_stops["raceId"] == race_id].copy()
    return race_id, laps, stops

season[["round", "name", "date"]].head(10)
```




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>round</th>
      <th>name</th>
      <th>date</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1101</th>
      <td>1</td>
      <td>Bahrain Grand Prix</td>
      <td>2024-03-02</td>
    </tr>
    <tr>
      <th>1102</th>
      <td>2</td>
      <td>Saudi Arabian Grand Prix</td>
      <td>2024-03-09</td>
    </tr>
    <tr>
      <th>1103</th>
      <td>3</td>
      <td>Australian Grand Prix</td>
      <td>2024-03-24</td>
    </tr>
    <tr>
      <th>1104</th>
      <td>4</td>
      <td>Japanese Grand Prix</td>
      <td>2024-04-07</td>
    </tr>
    <tr>
      <th>1105</th>
      <td>5</td>
      <td>Chinese Grand Prix</td>
      <td>2024-04-21</td>
    </tr>
    <tr>
      <th>1106</th>
      <td>6</td>
      <td>Miami Grand Prix</td>
      <td>2024-05-05</td>
    </tr>
    <tr>
      <th>1107</th>
      <td>7</td>
      <td>Emilia Romagna Grand Prix</td>
      <td>2024-05-19</td>
    </tr>
    <tr>
      <th>1108</th>
      <td>8</td>
      <td>Monaco Grand Prix</td>
      <td>2024-05-26</td>
    </tr>
    <tr>
      <th>1109</th>
      <td>9</td>
      <td>Canadian Grand Prix</td>
      <td>2024-06-09</td>
    </tr>
    <tr>
      <th>1110</th>
      <td>10</td>
      <td>Spanish Grand Prix</td>
      <td>2024-06-23</td>
    </tr>
  </tbody>
</table>
</div>



Now let's answer our first question: how many times do drivers actually stop in a race?

One detail: we leave out stops on **lap 1**. Those are not strategy, they are cars changing tires during a red flag (like Japan 2024, where the race was stopped on the first lap and 18 cars changed tires) or repairing first-lap damage.


```python
season_stops = (
    pit_stops[pit_stops["raceId"].isin(season["raceId"]) & (pit_stops["lap"] > 1)]
    .groupby(["raceId", "driverId"])
    .size()
    .rename("stops")
    .reset_index()
)

stop_counts = season_stops["stops"].value_counts().sort_index()

plt.figure(figsize=(8, 5))
sns.barplot(x=stop_counts.index, y=stop_counts.values, color="lightblue")
plt.title("Number of Pit Stops per Driver per Race (2024)")
plt.xlabel("Pit stops")
plt.ylabel("Count")
plt.show()
```


    
![png](README_files/README_12_0.png)
    


Most races are 1-stop or 2-stop races. 3 stops or more usually means something went wrong (damage, a safety car, rain). So the real decision teams make most weekends is **1 stop or 2 stops?**

## Pit Loss
Now let's look at the first of our two numbers. How much does a pit stop cost at each track?

We remove stops longer than 60 seconds, since those are red flags or repairs, not normal stops.


```python
pit_loss_table = (
    pit_stops[pit_stops["raceId"].isin(season["raceId"]) & (pit_stops["milliseconds"] < 60000)]
    .groupby("raceId")["milliseconds"]
    .median()
    .div(1000)
    .rename("pit_loss")
    .reset_index()
    .merge(season[["raceId", "round", "name"]], on="raceId")
    .sort_values("pit_loss", ascending=False)
)
pit_loss_table["name"] = pit_loss_table["name"].str.replace(" Grand Prix", "")

plt.figure(figsize=(8, 8))
sns.barplot(data=pit_loss_table, y="name", x="pit_loss", color="#2c3e50")
plt.title("Median Pit Loss per Track (2024)")
plt.xlabel("Seconds in the pit lane")
plt.ylabel("")
plt.show()
```


    
![png](README_files/README_14_0.png)
    


As we can see, a stop costs between roughly 18 and 30 seconds depending on the track. A long pit lane (like Imola or Singapore) makes every extra stop expensive, while a short one (like Melbourne) makes stopping cheap. Same decision, very different price!

## Tire Degradation
Now the second number, and the harder one. How much slower do the tires get every lap?

To answer that, we first need to know how old the tires are on every lap. The dataset doesn't tell us that directly, but we can build it: every time a driver pits, a new **stint** starts and the tire age goes back to 1.

_Helper function to build the stints_


```python
def add_stints(laps: pd.DataFrame, stops: pd.DataFrame) -> pd.DataFrame:
    out = []
    for driver, g in laps.sort_values("lap").groupby("driverId"):
        pit_laps = sorted(stops.loc[stops["driverId"] == driver, "lap"])
        g = g.copy()
        # a stop on lap k ends the stint, so lap k+1 starts a new one
        g["stint"] = np.searchsorted(pit_laps, g["lap"].values, side="left") + 1
        g["tire_age"] = g["lap"] - g.groupby("stint")["lap"].transform("min") + 1
        # the in-lap and out-lap include the pit stop, so we flag them
        g["pit_affected"] = g["lap"].isin(pit_laps) | g["lap"].isin([p + 1 for p in pit_laps])
        out.append(g)
    return pd.concat(out)
```

Let's try it on the **2024 Bahrain Grand Prix**, a dry race with no safety car.


```python
race_id, laps, stops = get_race("Bahrain Grand Prix")
laps = add_stints(laps, stops)
laps["secs"] = laps["milliseconds"] / 1000
total_laps = laps["lap"].max()

laps[["driverId", "lap", "secs", "stint", "tire_age", "pit_affected"]].head(20)
```




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>driverId</th>
      <th>lap</th>
      <th>secs</th>
      <th>stint</th>
      <th>tire_age</th>
      <th>pit_affected</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>813029</th>
      <td>1</td>
      <td>1</td>
      <td>103.122</td>
      <td>1</td>
      <td>1</td>
      <td>False</td>
    </tr>
    <tr>
      <th>813030</th>
      <td>1</td>
      <td>2</td>
      <td>98.273</td>
      <td>1</td>
      <td>2</td>
      <td>False</td>
    </tr>
    <tr>
      <th>813031</th>
      <td>1</td>
      <td>3</td>
      <td>98.303</td>
      <td>1</td>
      <td>3</td>
      <td>False</td>
    </tr>
    <tr>
      <th>813032</th>
      <td>1</td>
      <td>4</td>
      <td>98.287</td>
      <td>1</td>
      <td>4</td>
      <td>False</td>
    </tr>
    <tr>
      <th>813033</th>
      <td>1</td>
      <td>5</td>
      <td>98.350</td>
      <td>1</td>
      <td>5</td>
      <td>False</td>
    </tr>
    <tr>
      <th>813034</th>
      <td>1</td>
      <td>6</td>
      <td>98.183</td>
      <td>1</td>
      <td>6</td>
      <td>False</td>
    </tr>
    <tr>
      <th>813035</th>
      <td>1</td>
      <td>7</td>
      <td>97.839</td>
      <td>1</td>
      <td>7</td>
      <td>False</td>
    </tr>
    <tr>
      <th>813036</th>
      <td>1</td>
      <td>8</td>
      <td>98.221</td>
      <td>1</td>
      <td>8</td>
      <td>False</td>
    </tr>
    <tr>
      <th>813037</th>
      <td>1</td>
      <td>9</td>
      <td>98.645</td>
      <td>1</td>
      <td>9</td>
      <td>False</td>
    </tr>
    <tr>
      <th>813038</th>
      <td>1</td>
      <td>10</td>
      <td>98.037</td>
      <td>1</td>
      <td>10</td>
      <td>False</td>
    </tr>
    <tr>
      <th>813039</th>
      <td>1</td>
      <td>11</td>
      <td>98.236</td>
      <td>1</td>
      <td>11</td>
      <td>False</td>
    </tr>
    <tr>
      <th>813040</th>
      <td>1</td>
      <td>12</td>
      <td>100.889</td>
      <td>1</td>
      <td>12</td>
      <td>True</td>
    </tr>
    <tr>
      <th>813041</th>
      <td>1</td>
      <td>13</td>
      <td>118.645</td>
      <td>2</td>
      <td>1</td>
      <td>True</td>
    </tr>
    <tr>
      <th>813042</th>
      <td>1</td>
      <td>14</td>
      <td>97.178</td>
      <td>2</td>
      <td>2</td>
      <td>False</td>
    </tr>
    <tr>
      <th>813043</th>
      <td>1</td>
      <td>15</td>
      <td>97.264</td>
      <td>2</td>
      <td>3</td>
      <td>False</td>
    </tr>
    <tr>
      <th>813044</th>
      <td>1</td>
      <td>16</td>
      <td>97.091</td>
      <td>2</td>
      <td>4</td>
      <td>False</td>
    </tr>
    <tr>
      <th>813045</th>
      <td>1</td>
      <td>17</td>
      <td>97.111</td>
      <td>2</td>
      <td>5</td>
      <td>False</td>
    </tr>
    <tr>
      <th>813046</th>
      <td>1</td>
      <td>18</td>
      <td>96.850</td>
      <td>2</td>
      <td>6</td>
      <td>False</td>
    </tr>
    <tr>
      <th>813047</th>
      <td>1</td>
      <td>19</td>
      <td>96.694</td>
      <td>2</td>
      <td>7</td>
      <td>False</td>
    </tr>
    <tr>
      <th>813048</th>
      <td>1</td>
      <td>20</td>
      <td>96.264</td>
      <td>2</td>
      <td>8</td>
      <td>False</td>
    </tr>
  </tbody>
</table>
</div>



Now we can visualize this for one driver. Let's take the race winner.


```python
winner_id = results.query("raceId == @race_id and positionOrder == 1")["driverId"].iloc[0]
winner = drivers.set_index("driverId").loc[winner_id]
w = laps[(laps["driverId"] == winner_id) & ~laps["pit_affected"] & (laps["lap"] > 1)]

plt.figure(figsize=(10, 5))
sns.scatterplot(data=w, x="lap", y="secs", hue="stint", palette="deep", s=40)
for lap in stops.loc[stops["driverId"] == winner_id, "lap"]:
    plt.axvline(lap, color="grey", linestyle="--", linewidth=1)
plt.title(f"{winner['forename']} {winner['surname']} Lap Times, 2024 Bahrain GP")
plt.xlabel("Lap")
plt.ylabel("Lap time (seconds)")
plt.show()
```


    
![png](README_files/README_20_0.png)
    


This is the trade-off from the introduction, in real data! Inside each stint (each color) the lap times creep up as the tires wear, and right after each pit stop (dashed lines) they drop back down on fresh tires.

But there is a catch. The car is also getting **lighter** every lap as it burns fuel, and a lighter car is faster. So two things are happening at the same time:

- **Fuel burns off**, so the car gets faster every lap
- **Tires wear**, so the car gets slower every lap of tire age

If we only looked at lap times, the fuel effect would hide part of the tire wear. The good news is that lap number and tire age are not the same thing (tire age resets after every stop), so a regression can separate both effects.

$$\text{lap time} = \beta_0 + \beta_1 \cdot \text{lap} + \beta_2 \cdot \text{tire age} + \text{driver effect}$$

The driver effect is there because some cars are just faster than others, and we don't want that to mess with our numbers.

First we clean the laps: no lap 1 (standing start), no in-laps or out-laps, and nothing slower than 107% of the median lap (traffic, mistakes, blue flags).


```python
def clean_laps(laps: pd.DataFrame) -> pd.DataFrame:
    clean = laps[(laps["lap"] > 1) & ~laps["pit_affected"]]
    return clean[clean["secs"] < clean["secs"].median() * 1.07]

clean = clean_laps(laps)
print(f"{len(clean)} clean laps out of {len(laps)}")
```

    1024 clean laps out of 1129



```python
model = smf.ols("secs ~ lap + tire_age + C(driverId)", data=clean).fit()

fuel_effect = model.params["lap"]
deg = model.params["tire_age"]

print(f"Fuel effect:       {fuel_effect:+.3f} seconds per lap")
print(f"Tire degradation:  {deg:+.3f} seconds per lap of tire age")
print(f"R-squared:         {model.rsquared:.2f}")
```

    Fuel effect:       -0.075 seconds per lap
    Tire degradation:  +0.114 seconds per lap of tire age
    R-squared:         0.86


Both numbers make a lot of sense. Every lap of fuel burned makes the car about **0.08 seconds faster**, and every lap of tire age makes it about **0.11 seconds slower**. And the model explains most of the variation in lap times (R-squared of 0.86).

Now let's build the average "tire curve" for this race: how much slower a lap is, on average, as the tires get older, after removing the fuel effect and the driver effect.


```python
clean = clean.copy()
clean["fuel_corrected"] = clean["secs"] - fuel_effect * clean["lap"]
clean["delta"] = clean["fuel_corrected"] - clean.groupby(["driverId", "stint"])["fuel_corrected"].transform("min")

tire_curve = clean.groupby("tire_age")["delta"].mean().reset_index()

sns.relplot(data=tire_curve[tire_curve["tire_age"] <= 30], x="tire_age", y="delta", kind="line", height=5, aspect=1.5)
plt.title("Average Tire Curve, 2024 Bahrain GP")
plt.xlabel("Tire age (laps)")
plt.ylabel("Seconds slower than the stint's best lap")
plt.show()
```


    
![png](README_files/README_25_0.png)
    


This is the shape we expected: the older the tires, the slower the lap, in an almost straight line.

Another question we have to ask ourselves is **how does this change from track to track?** Bahrain is famous for its rough track surface that eats tires. Let's run the same steps on every race of 2024 with a little loop.


```python
season_rows = []
season_curves = []

for _, race in season.iterrows():
    r_laps = lap_times[lap_times["raceId"] == race["raceId"]].copy()
    r_stops = pit_stops[pit_stops["raceId"] == race["raceId"]].copy()

    r_laps = add_stints(r_laps, r_stops)
    r_laps["secs"] = r_laps["milliseconds"] / 1000
    r_clean = clean_laps(r_laps).copy()

    r_model = smf.ols("secs ~ lap + tire_age + C(driverId)", data=r_clean).fit()

    r_clean["fuel_corrected"] = r_clean["secs"] - r_model.params["lap"] * r_clean["lap"]
    r_clean["delta"] = r_clean["fuel_corrected"] - r_clean.groupby(["driverId", "stint"])["fuel_corrected"].transform("min")
    curve = r_clean.groupby("tire_age")["delta"].mean().reset_index()
    curve["race"] = race["name"].replace(" Grand Prix", "")
    season_curves.append(curve)

    season_rows.append({
        "raceId": race["raceId"],
        "round": race["round"],
        "race": race["name"].replace(" Grand Prix", ""),
        "laps": r_laps["lap"].max(),
        "deg": r_model.params["tire_age"],
        "fuel": r_model.params["lap"],
        "r2": r_model.rsquared,
        "actual_stops": r_stops[r_stops["lap"] > 1].groupby("driverId").size().mode().iloc[0],
    })

season_df = pd.DataFrame(season_rows).merge(pit_loss_table[["raceId", "pit_loss"]], on="raceId")
all_curves = pd.concat(season_curves, ignore_index=True)

season_df.round(3)
```




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>raceId</th>
      <th>round</th>
      <th>race</th>
      <th>laps</th>
      <th>deg</th>
      <th>fuel</th>
      <th>r2</th>
      <th>actual_stops</th>
      <th>pit_loss</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1121</td>
      <td>1</td>
      <td>Bahrain</td>
      <td>57</td>
      <td>0.114</td>
      <td>-0.075</td>
      <td>0.863</td>
      <td>2</td>
      <td>24.819</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1122</td>
      <td>2</td>
      <td>Saudi Arabian</td>
      <td>50</td>
      <td>0.017</td>
      <td>-0.084</td>
      <td>0.770</td>
      <td>1</td>
      <td>22.162</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1123</td>
      <td>3</td>
      <td>Australian</td>
      <td>58</td>
      <td>0.048</td>
      <td>-0.050</td>
      <td>0.612</td>
      <td>2</td>
      <td>18.001</td>
    </tr>
    <tr>
      <th>3</th>
      <td>1124</td>
      <td>4</td>
      <td>Japanese</td>
      <td>53</td>
      <td>0.120</td>
      <td>-0.094</td>
      <td>0.846</td>
      <td>2</td>
      <td>23.358</td>
    </tr>
    <tr>
      <th>4</th>
      <td>1125</td>
      <td>5</td>
      <td>Chinese</td>
      <td>56</td>
      <td>0.092</td>
      <td>-0.080</td>
      <td>0.670</td>
      <td>2</td>
      <td>22.949</td>
    </tr>
    <tr>
      <th>5</th>
      <td>1126</td>
      <td>6</td>
      <td>Miami</td>
      <td>57</td>
      <td>0.018</td>
      <td>-0.052</td>
      <td>0.674</td>
      <td>1</td>
      <td>22.621</td>
    </tr>
    <tr>
      <th>6</th>
      <td>1127</td>
      <td>7</td>
      <td>Emilia Romagna</td>
      <td>63</td>
      <td>0.051</td>
      <td>-0.031</td>
      <td>0.649</td>
      <td>1</td>
      <td>30.149</td>
    </tr>
    <tr>
      <th>7</th>
      <td>1128</td>
      <td>8</td>
      <td>Monaco</td>
      <td>78</td>
      <td>0.027</td>
      <td>-0.085</td>
      <td>0.737</td>
      <td>1</td>
      <td>24.239</td>
    </tr>
    <tr>
      <th>8</th>
      <td>1129</td>
      <td>9</td>
      <td>Canadian</td>
      <td>70</td>
      <td>-0.056</td>
      <td>-0.230</td>
      <td>0.792</td>
      <td>2</td>
      <td>24.751</td>
    </tr>
    <tr>
      <th>9</th>
      <td>1130</td>
      <td>10</td>
      <td>Spanish</td>
      <td>66</td>
      <td>0.083</td>
      <td>-0.057</td>
      <td>0.780</td>
      <td>2</td>
      <td>22.300</td>
    </tr>
    <tr>
      <th>10</th>
      <td>1131</td>
      <td>11</td>
      <td>Austrian</td>
      <td>71</td>
      <td>0.067</td>
      <td>-0.025</td>
      <td>0.671</td>
      <td>2</td>
      <td>21.692</td>
    </tr>
    <tr>
      <th>11</th>
      <td>1132</td>
      <td>12</td>
      <td>British</td>
      <td>52</td>
      <td>0.133</td>
      <td>-0.056</td>
      <td>0.553</td>
      <td>2</td>
      <td>29.341</td>
    </tr>
    <tr>
      <th>12</th>
      <td>1133</td>
      <td>13</td>
      <td>Hungarian</td>
      <td>70</td>
      <td>0.078</td>
      <td>-0.046</td>
      <td>0.654</td>
      <td>2</td>
      <td>21.812</td>
    </tr>
    <tr>
      <th>13</th>
      <td>1134</td>
      <td>14</td>
      <td>Belgian</td>
      <td>44</td>
      <td>0.064</td>
      <td>-0.100</td>
      <td>0.860</td>
      <td>2</td>
      <td>23.078</td>
    </tr>
    <tr>
      <th>14</th>
      <td>1135</td>
      <td>15</td>
      <td>Dutch</td>
      <td>72</td>
      <td>0.043</td>
      <td>-0.044</td>
      <td>0.735</td>
      <td>1</td>
      <td>21.232</td>
    </tr>
    <tr>
      <th>15</th>
      <td>1136</td>
      <td>16</td>
      <td>Italian</td>
      <td>53</td>
      <td>0.043</td>
      <td>-0.062</td>
      <td>0.796</td>
      <td>1</td>
      <td>24.699</td>
    </tr>
    <tr>
      <th>16</th>
      <td>1137</td>
      <td>17</td>
      <td>Azerbaijan</td>
      <td>51</td>
      <td>0.037</td>
      <td>-0.075</td>
      <td>0.677</td>
      <td>1</td>
      <td>20.632</td>
    </tr>
    <tr>
      <th>17</th>
      <td>1138</td>
      <td>18</td>
      <td>Singapore</td>
      <td>62</td>
      <td>0.063</td>
      <td>-0.046</td>
      <td>0.663</td>
      <td>1</td>
      <td>29.601</td>
    </tr>
    <tr>
      <th>18</th>
      <td>1139</td>
      <td>19</td>
      <td>United States</td>
      <td>56</td>
      <td>0.035</td>
      <td>-0.069</td>
      <td>0.798</td>
      <td>1</td>
      <td>24.228</td>
    </tr>
    <tr>
      <th>19</th>
      <td>1140</td>
      <td>20</td>
      <td>Mexico City</td>
      <td>71</td>
      <td>0.038</td>
      <td>-0.046</td>
      <td>0.732</td>
      <td>1</td>
      <td>22.690</td>
    </tr>
    <tr>
      <th>20</th>
      <td>1141</td>
      <td>21</td>
      <td>São Paulo</td>
      <td>69</td>
      <td>-0.107</td>
      <td>-0.016</td>
      <td>0.634</td>
      <td>2</td>
      <td>25.564</td>
    </tr>
    <tr>
      <th>21</th>
      <td>1142</td>
      <td>22</td>
      <td>Las Vegas</td>
      <td>50</td>
      <td>0.078</td>
      <td>-0.088</td>
      <td>0.717</td>
      <td>2</td>
      <td>21.294</td>
    </tr>
    <tr>
      <th>22</th>
      <td>1143</td>
      <td>23</td>
      <td>Qatar</td>
      <td>57</td>
      <td>-0.042</td>
      <td>-0.060</td>
      <td>0.770</td>
      <td>3</td>
      <td>28.687</td>
    </tr>
    <tr>
      <th>23</th>
      <td>1144</td>
      <td>24</td>
      <td>Abu Dhabi</td>
      <td>58</td>
      <td>0.056</td>
      <td>-0.053</td>
      <td>0.687</td>
      <td>1</td>
      <td>22.501</td>
    </tr>
  </tbody>
</table>
</div>



Before we use these numbers, we need to be careful. A few races have **negative** degradation, which doesn't make sense physically (tires don't get faster as they get older). These are the races where something else was going on:

- **Canada** and **São Paulo** were wet races, so the track got faster as it dried
- **Qatar** had multiple safety cars and tire problems that messed up the stints

The model can't separate rain from tire wear, so we remove these races, the same way you would remove outliers in any analysis.


```python
dry = season_df[season_df["deg"] > 0].reset_index(drop=True)
print(f"{len(dry)} dry races kept out of {len(season_df)}")
```

    21 dry races kept out of 24


Now let's view the tire curves side by side for some tracks.


```python
show = ["Bahrain", "Japanese", "Chinese", "Spanish", "Hungarian", "Austrian", "Miami", "Italian"]

g = sns.relplot(
    data=all_curves[all_curves["race"].isin(show) & (all_curves["tire_age"] <= 30)],
    x="tire_age",
    y="delta",
    col="race",
    col_order=show,
    kind="line",
    col_wrap=4,
    height=3.5,
    aspect=1.2,
)
g.fig.suptitle("Tire Curve per Track (2024)", y=1.05)
g.set_titles(col_template="{col_name}")

for ax in g.axes.flat:
    ax.set_ylim(-0.5, 4)
    ax.set_xlabel("Tire age (laps)")
    ax.set_ylabel("Seconds slower")

plt.show()
```


    
![png](README_files/README_31_0.png)
    


We can clearly see that tracks are very different! Bahrain and Suzuka (Japan) have steep curves, so the tires wear fast. Miami is almost flat, so the tires barely wear out, and Monza (Italy) and Austria are somewhere in between.

Now we can also view how long the stints actually are at each track, to see if the teams react to these differences.


```python
stint_lengths = []
for _, race in season.iterrows():
    r_laps = add_stints(
        lap_times[lap_times["raceId"] == race["raceId"]],
        pit_stops[pit_stops["raceId"] == race["raceId"]],
    )
    lengths = r_laps.groupby(["driverId", "stint"]).size().rename("stint_length").reset_index()
    lengths["race"] = race["name"].replace(" Grand Prix", "")
    stint_lengths.append(lengths)

stint_lengths = pd.concat(stint_lengths, ignore_index=True)

plt.figure(figsize=(12, 5))
sns.boxplot(data=stint_lengths[stint_lengths["race"].isin(show)], x="race", y="stint_length", order=show, color="lightblue")
plt.title("Stint Length per Track (2024)")
plt.xlabel("")
plt.ylabel("Laps per stint")
plt.show()
```


    
![png](README_files/README_33_0.png)
    


They do! The high-wear tracks (Bahrain, Japan, China) have the shortest stints, while lower-wear tracks like Hungary, Austria and Miami have longer ones, because teams can run one set of tires for a big part of the race. (The very short stints at Japan are the red flag tire changes on lap 1.)

## Optimal Strategy Calculation
Now we have everything we need: the **degradation** and the **pit loss** for every track. Let's build the optimization model.

The time lost to tire wear in a stint of length $L$ is:

$$d \cdot (0 + 1 + 2 + \dots + (L-1)) = d \cdot \frac{L(L-1)}{2}$$

So long stints get expensive very quickly. Every extra stint costs us one more pit loss $P$.

**Decision variables:** $n_L$ = the number of stints of length $L$ that we run (an integer).

**Objective:** minimize the total time lost

$$\min \sum_L n_L \cdot d\frac{L(L-1)}{2} \;+\; P\left(\sum_L n_L - 1\right)$$

**Constraints:**

- The stints have to add up to the race distance: $\sum_L L \cdot n_L = N$
- The rules say every driver has to use two different tire compounds, so at least one stop: $\sum_L n_L \ge 2$
- A set of tires can't last forever: $L \le 35$ laps (our assumption)

Notice that the fuel effect is not in the model. That is on purpose: the fuel burns the same no matter when you stop, so it doesn't change the decision.


```python
MAX_STINT = 35

def optimal_strategy(total_laps, deg, pit_loss, max_stint=MAX_STINT):
    lengths = range(5, max_stint + 1)

    n = {L: pulp.LpVariable(f"n_{L}", lowBound=0, cat="Integer") for L in lengths}

    model = pulp.LpProblem("Pit_Strategy", pulp.LpMinimize)

    tire_cost = pulp.lpSum(n[L] * deg * L * (L - 1) / 2 for L in lengths)
    pit_cost = pit_loss * (pulp.lpSum(n.values()) - 1)
    model += tire_cost + pit_cost, "Total_Time_Lost"

    model += pulp.lpSum(L * n[L] for L in lengths) == total_laps, "Race_Distance"
    model += pulp.lpSum(n.values()) >= 2, "Mandatory_Stop"

    model.solve(pulp.PULP_CBC_CMD(msg=False))

    stints = sorted(
        [L for L in lengths for _ in range(int(round(n[L].value() or 0)))],
        reverse=True,
    )
    return {
        "stops": len(stints) - 1,
        "stints": stints,
        "time_lost": round(pulp.value(model.objective), 1),
    }
```

Let's try it on Bahrain first.


```python
bahrain = dry[dry["race"] == "Bahrain"].iloc[0]
print(f"Laps: {bahrain['laps']} | Degradation: {bahrain['deg']:.3f} s/lap | Pit loss: {bahrain['pit_loss']:.1f} s")

optimal_strategy(bahrain["laps"], bahrain["deg"], bahrain["pit_loss"])
```

    Laps: 57 | Degradation: 0.114 s/lap | Pit loss: 24.8 s





    {'stops': 2, 'stints': [19, 19, 19], 'time_lost': np.float64(108.3)}



The model says: **2 stops, three stints of 19 laps.** Let's see how close the other options were.


```python
def best_with_stops(k, total_laps, deg, pit_loss):
    # for a fixed number of stops, equal stints are always best
    base, extra = divmod(total_laps, k + 1)
    stints = [base + 1] * extra + [base] * (k + 1 - extra)
    tire = sum(deg * L * (L - 1) / 2 for L in stints)
    return round(tire, 1), round(pit_loss * k, 1), stints

compare = pd.DataFrame(
    [(k, *best_with_stops(k, bahrain["laps"], bahrain["deg"], bahrain["pit_loss"])) for k in [1, 2, 3]],
    columns=["stops", "tire_wear", "pit_lane", "stints"],
)
compare["total"] = compare["tire_wear"] + compare["pit_lane"]
compare
```




<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>stops</th>
      <th>tire_wear</th>
      <th>pit_lane</th>
      <th>stints</th>
      <th>total</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>89.7</td>
      <td>24.8</td>
      <td>[29, 28]</td>
      <td>114.5</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>58.7</td>
      <td>49.6</td>
      <td>[19, 19, 19]</td>
      <td>108.3</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>43.3</td>
      <td>74.5</td>
      <td>[15, 14, 14, 14]</td>
      <td>117.8</td>
    </tr>
  </tbody>
</table>
</div>



Look at that: 2 stops beats 1 stop by about 6 seconds and 3 stops by about 9 seconds. In F1, 6 seconds is the difference between winning and finishing third.

And what did the real teams do?


```python
stops.groupby("driverId").size().value_counts().rename("drivers")
```




    2    17
    3     3
    Name: drivers, dtype: int64



17 of the 20 drivers did 2 stops. Our simple model, using only two numbers from the data, found the same strategy as the real teams' strategy departments!

Now let's run it for every dry race of the season.


```python
dry["model_stops"] = [
    optimal_strategy(r["laps"], r["deg"], r["pit_loss"])["stops"]
    for _, r in dry.iterrows()
]
dry["match"] = dry["model_stops"] == dry["actual_stops"]

print(f"The model matched the most common real strategy in {dry['match'].sum()} of {len(dry)} races")
dry[["round", "race", "laps", "deg", "pit_loss", "actual_stops", "model_stops", "match"]].round(3)
```

    The model matched the most common real strategy in 15 of 21 races





<div>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>round</th>
      <th>race</th>
      <th>laps</th>
      <th>deg</th>
      <th>pit_loss</th>
      <th>actual_stops</th>
      <th>model_stops</th>
      <th>match</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>Bahrain</td>
      <td>57</td>
      <td>0.114</td>
      <td>24.819</td>
      <td>2</td>
      <td>2</td>
      <td>True</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>Saudi Arabian</td>
      <td>50</td>
      <td>0.017</td>
      <td>22.162</td>
      <td>1</td>
      <td>1</td>
      <td>True</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>Australian</td>
      <td>58</td>
      <td>0.048</td>
      <td>18.001</td>
      <td>2</td>
      <td>1</td>
      <td>False</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>Japanese</td>
      <td>53</td>
      <td>0.120</td>
      <td>23.358</td>
      <td>2</td>
      <td>2</td>
      <td>True</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>Chinese</td>
      <td>56</td>
      <td>0.092</td>
      <td>22.949</td>
      <td>2</td>
      <td>2</td>
      <td>True</td>
    </tr>
    <tr>
      <th>5</th>
      <td>6</td>
      <td>Miami</td>
      <td>57</td>
      <td>0.018</td>
      <td>22.621</td>
      <td>1</td>
      <td>1</td>
      <td>True</td>
    </tr>
    <tr>
      <th>6</th>
      <td>7</td>
      <td>Emilia Romagna</td>
      <td>63</td>
      <td>0.051</td>
      <td>30.149</td>
      <td>1</td>
      <td>1</td>
      <td>True</td>
    </tr>
    <tr>
      <th>7</th>
      <td>8</td>
      <td>Monaco</td>
      <td>78</td>
      <td>0.027</td>
      <td>24.239</td>
      <td>1</td>
      <td>2</td>
      <td>False</td>
    </tr>
    <tr>
      <th>8</th>
      <td>10</td>
      <td>Spanish</td>
      <td>66</td>
      <td>0.083</td>
      <td>22.300</td>
      <td>2</td>
      <td>2</td>
      <td>True</td>
    </tr>
    <tr>
      <th>9</th>
      <td>11</td>
      <td>Austrian</td>
      <td>71</td>
      <td>0.067</td>
      <td>21.692</td>
      <td>2</td>
      <td>2</td>
      <td>True</td>
    </tr>
    <tr>
      <th>10</th>
      <td>12</td>
      <td>British</td>
      <td>52</td>
      <td>0.133</td>
      <td>29.341</td>
      <td>2</td>
      <td>2</td>
      <td>True</td>
    </tr>
    <tr>
      <th>11</th>
      <td>13</td>
      <td>Hungarian</td>
      <td>70</td>
      <td>0.078</td>
      <td>21.812</td>
      <td>2</td>
      <td>2</td>
      <td>True</td>
    </tr>
    <tr>
      <th>12</th>
      <td>14</td>
      <td>Belgian</td>
      <td>44</td>
      <td>0.064</td>
      <td>23.078</td>
      <td>2</td>
      <td>1</td>
      <td>False</td>
    </tr>
    <tr>
      <th>13</th>
      <td>15</td>
      <td>Dutch</td>
      <td>72</td>
      <td>0.043</td>
      <td>21.232</td>
      <td>1</td>
      <td>2</td>
      <td>False</td>
    </tr>
    <tr>
      <th>14</th>
      <td>16</td>
      <td>Italian</td>
      <td>53</td>
      <td>0.043</td>
      <td>24.699</td>
      <td>1</td>
      <td>1</td>
      <td>True</td>
    </tr>
    <tr>
      <th>15</th>
      <td>17</td>
      <td>Azerbaijan</td>
      <td>51</td>
      <td>0.037</td>
      <td>20.632</td>
      <td>1</td>
      <td>1</td>
      <td>True</td>
    </tr>
    <tr>
      <th>16</th>
      <td>18</td>
      <td>Singapore</td>
      <td>62</td>
      <td>0.063</td>
      <td>29.601</td>
      <td>1</td>
      <td>1</td>
      <td>True</td>
    </tr>
    <tr>
      <th>17</th>
      <td>19</td>
      <td>United States</td>
      <td>56</td>
      <td>0.035</td>
      <td>24.228</td>
      <td>1</td>
      <td>1</td>
      <td>True</td>
    </tr>
    <tr>
      <th>18</th>
      <td>20</td>
      <td>Mexico City</td>
      <td>71</td>
      <td>0.038</td>
      <td>22.690</td>
      <td>1</td>
      <td>2</td>
      <td>False</td>
    </tr>
    <tr>
      <th>19</th>
      <td>22</td>
      <td>Las Vegas</td>
      <td>50</td>
      <td>0.078</td>
      <td>21.294</td>
      <td>2</td>
      <td>1</td>
      <td>False</td>
    </tr>
    <tr>
      <th>20</th>
      <td>24</td>
      <td>Abu Dhabi</td>
      <td>58</td>
      <td>0.056</td>
      <td>22.501</td>
      <td>1</td>
      <td>1</td>
      <td>True</td>
    </tr>
  </tbody>
</table>
</div>



Now we have a full season of optimal strategies. But this is more appreciated in a vizz.


```python
fig, ax = plt.subplots(figsize=(14, 6))

x = np.arange(len(dry))

ax.bar(
    x,
    dry["actual_stops"],
    color="lightblue",
    label="Real strategy (most common)",
)

ax.scatter(
    x,
    dry["model_stops"],
    color="darkred",
    s=120,
    zorder=3,
    label="Model's optimal strategy",
)

for i in range(len(dry)):
    deg_value = dry["deg"].iloc[i]
    ax.annotate(
        f"{deg_value:.2f}",
        xy=(x[i], max(dry["actual_stops"].iloc[i], dry["model_stops"].iloc[i])),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        fontsize=9,
        fontweight="bold",
        color="darkred" if dry["match"].iloc[i] else "grey",
    )

ax.set_xticks(x)
ax.set_xticklabels(dry["race"], rotation=60, ha="right")
ax.set_yticks([0, 1, 2, 3])
ax.set_ylim(0, 3.5)
ax.set_ylabel("Pit stops")
ax.set_title("Real vs. Optimal Pit Strategy, 2024 Season (labels = tire degradation, s/lap)", fontsize=14)
ax.legend(loc="upper right", frameon=True)
plt.tight_layout()
plt.show()
```


    
![png](README_files/README_45_0.png)
    


Where the dot sits on top of the bar, the model and the teams agree. The model gets most of the season right, and the races it misses are interesting on their own:

- **Long races (Monaco, Zandvoort, Mexico):** these races are 70+ laps, and our rule that a set of tires can't last more than 35 laps forces a second stop. The real teams managed their tires (driving slower on purpose) to make one stop work.
- **Monaco** is also special: it is almost impossible to overtake there, so teams will do anything to keep track position, even run very old tires.
- **Australia, Belgium and Las Vegas:** here the teams stopped one more time than the model says. Our model assumes tires wear in a straight line, but in real life tires can wear faster and faster, or suffer problems like graining on a cold track (Las Vegas). Australia also has the cheapest pit lane of the year (18 seconds), so an extra stop was almost free and teams used it.

## When does the answer change?
Last question: since the whole decision depends on two numbers, we can map out the optimal strategy for **any** combination of degradation and pit loss. This is like a hurdle rate: above some pit loss, an extra stop is just not worth it.


```python
pit_grid = np.arange(15, 36, 1)
deg_grid = np.round(np.arange(0.02, 0.21, 0.01), 2)

strategy_map = pd.DataFrame(
    [[optimal_strategy(57, d, p)["stops"] for p in pit_grid] for d in deg_grid],
    index=deg_grid,
    columns=pit_grid,
)

plt.figure(figsize=(12, 7))
ax = sns.heatmap(strategy_map, annot=True, fmt="d", cmap="Reds", cbar=False)
ax.invert_yaxis()

ax.scatter(
    np.searchsorted(pit_grid, bahrain["pit_loss"]) + 0.5,
    np.abs(deg_grid - bahrain["deg"]).argmin() + 0.5,
    s=500, facecolors="none", edgecolors="black", linewidths=2,
)
plt.title("Optimal Number of Stops for a 57-Lap Race (circle = Bahrain 2024)", fontsize=14)
plt.xlabel("Pit loss (seconds)")
plt.ylabel("Tire degradation (seconds per lap)")
plt.show()
```


    
![png](README_files/README_47_0.png)
    


This map is basically a strategist's cheat sheet. High tire wear and a cheap pit lane (top left) push you to more stops. Low tire wear or an expensive pit lane (bottom right) push you to fewer stops. Bahrain 2024 sits right in the 2-stop zone, which is exactly what the teams did.

# Conclusion
With just two numbers measured from the data, **how fast the tires wear** and **how much a pit stop costs**, a simple integer program finds the same strategy that real F1 teams used in most races of the 2024 season.

There are things this model doesn't capture: the dataset doesn't tell us which tire compound each driver used, we assume the tires wear in a straight line, and we ignore traffic, undercuts and safety cars. Real strategy software handles all of these. But the core trade-off is the same one from the introduction: **the time you lose by stopping vs. the time you lose by not stopping.**

Pretty cool!!
