# F1 Pit Strategy Optimization
Jack O’Connor

# Introduction

One of the biggest decisions in Formula 1 is **when to pit and how many
times** during a race.

I chose Formula 1 because I used to race and have always loved cars, and
I wanted to learn more about the strategy behind it.

A team can have the fastest car and still lose because of a bad pit
strategy. Stopping too many times costs time, but staying out too long
on worn tires can cost even more.

# The Basic Trade-Off

Imagine you are the strategist for a team at the Bahrain Grand Prix. It
is lap 17, and your driver says the tires are wearing out.

You have two options:

- **Stay out.** You save time by not entering the pit lane, but the
  tires keep getting slower.
- **Pit now.** You lose around 25 seconds in the pit lane, but get fresh
  tires.

Tires lose performance gradually. If they get 0.1 seconds slower every
lap, after 30 laps they are 3 seconds per lap slower than new tires.

The main question is: **is the time lost by stopping less than the time
lost by staying out?**

# A question more complicated

Teams also decide how many stops to make, and the best answer changes by
track. Here is a simple example for a 57-lap race.

`deg` is how much slower the tires get each lap and `pit_loss` is the
time lost per stop (both made up here). Each strategy lists its stint
lengths, and the loop adds up the time lost for each one.

``` python
deg = 0.10
pit_loss = 25
strategies = {"0 stops": [57], "1 stop": [29, 28], "2 stops": [19, 19, 19], "3 stops": [15, 14, 14, 14]}

rows = []
for name, stints in strategies.items():
    tire_time = 0
    for L in stints:
        tire_time = tire_time + deg * L * (L - 1) / 2
    rows.append([name, tire_time, pit_loss * (len(stints) - 1)])

toy = pd.DataFrame(rows, columns=["strategy", "Tire wear", "Pit lane"]).set_index("strategy")
toy.plot(kind="bar", stacked=True, color=["orange", "navy"], rot=0, title="Time Lost per Strategy (Made-Up Numbers)")
plt.show()
```

![](readme_files/figure-commonmark/cell-3-output-1.png)

Each extra stop adds 25 seconds in the pit lane but cuts tire wear
because the stints are shorter. The shortest bar is the best strategy,
and here 1 and 2 stops are close. The real answer depends on two things:

1.  **Tire degradation:** how quickly the tires wear.
2.  **Pit loss:** how much time a pit stop costs.

This project uses real F1 data to measure both and find the best
strategy for each track.

# Pit Strategy Optimization

## The Data

This project uses the Formula 1 World Championship dataset from Kaggle
(1950 to today). The dataset uses `\N` for missing values, so
`na_values` tells pandas to treat them as blank.

``` python
races = pd.read_csv("data/races.csv", na_values="\\N")
pit_stops = pd.read_csv("data/pit_stops.csv", na_values="\\N")
lap_times = pd.read_csv("data/lap_times.csv", na_values="\\N")
```

- `lap_times`: every lap time for every driver.
- `pit_stops`: each pit stop and how long it took.
- `races`: the race name, year, and round.

``` python
lap_times.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | raceId | driverId | lap | position | time     | milliseconds |
|-----|--------|----------|-----|----------|----------|--------------|
| 0   | 479    | 137      | 1   | 1        | 1:42.085 | 102085       |
| 1   | 479    | 137      | 2   | 2        | 1:36.287 | 96287        |
| 2   | 479    | 137      | 3   | 2        | 1:34.627 | 94627        |
| 3   | 479    | 137      | 4   | 2        | 1:34.041 | 94041        |
| 4   | 479    | 137      | 5   | 2        | 1:33.699 | 93699        |

</div>

``` python
pit_stops.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | raceId | driverId | stop | lap | time     | duration | milliseconds |
|-----|--------|----------|------|-----|----------|----------|--------------|
| 0   | 258    | 100      | 1    | 1   | 14:01:34 | 49.111   | 49111.0      |
| 1   | 258    | 79       | 1    | 17  | 14:20:46 | 28.482   | 28482.0      |
| 2   | 258    | 57       | 1    | 18  | 14:22:35 | 43.745   | 43745.0      |
| 3   | 258    | 71       | 1    | 18  | 14:23:00 | 21.992   | 21992.0      |
| 4   | 258    | 105      | 1    | 19  | 14:24:39 | 27.693   | 27693.0      |

</div>

In `pit_stops`, `milliseconds` is the time from pit entry to pit exit.
This is the **pit loss** used in the model.

The project focuses on the **2024 season**. I also remove ” Grand Prix”
from the names to keep the charts clean.

``` python
season = races[races["year"] == 2024].copy()
season["name"] = season["name"].str.replace(" Grand Prix", "")
```

## Pit Loss

The first number we need is how much a pit stop costs at each track.
Stops over 60 seconds are removed since those usually mean repairs, not
a normal stop.

``` python
pits = pit_stops[pit_stops["raceId"].isin(season["raceId"]) & (pit_stops["milliseconds"] < 60000)]
pit_loss_table = pits.groupby("raceId")["milliseconds"].median().reset_index()
pit_loss_table["pit_loss"] = pit_loss_table["milliseconds"] / 1000
pit_loss_table = pit_loss_table.merge(season[["raceId", "name"]], on="raceId").sort_values("pit_loss")

pit_loss_table.plot(kind="barh", x="name", y="pit_loss", color="navy", legend=False, figsize=(8, 8), title="Median Pit Loss per Track (2024)")
plt.xlabel("Seconds in the pit lane")
plt.show()
```

![](readme_files/figure-commonmark/cell-8-output-1.png)

A pit stop costs roughly 18 to 30 seconds depending on the track. Long
pit lanes like Imola (Emilia Romagna) and Singapore make stops
expensive, while short ones like Melbourne make them cheaper.

## Tire Degradation

The second number is how much slower the tires get each lap. The dataset
does not record tire age, so the function below builds it: for each lap,
tire age is the current lap minus the driver’s last pit lap.

It then removes laps that would mess up the results: lap 1, in-laps and
out-laps (they include pit lane time), and any lap more than 107% of the
median, which usually means traffic or a mistake.

``` python
def get_clean_laps(race_id):
    laps = lap_times[lap_times["raceId"] == race_id].copy()
    stops = pit_stops[pit_stops["raceId"] == race_id]
    laps["secs"] = laps["milliseconds"] / 1000

    tire_age = []
    in_lap = []
    for driver, lap in zip(laps["driverId"], laps["lap"]):
        driver_pits = list(stops[stops["driverId"] == driver]["lap"])
        last_pit = 0
        for p in driver_pits:
            if p < lap:
                last_pit = p
        tire_age.append(lap - last_pit)
        in_lap.append(lap in driver_pits)

    laps["tire_age"] = tire_age
    laps["in_lap"] = in_lap
    clean = laps[(laps["lap"] > 1) & (laps["tire_age"] > 1) & (laps["in_lap"] == False)]
    clean = clean[clean["secs"] < clean["secs"].median() * 1.07]
    return clean.copy()
```

Let’s test it on the **2024 Bahrain Grand Prix**, a dry race with no
safety car.

``` python
bahrain_id = season[season["name"] == "Bahrain"]["raceId"].iloc[0]
clean = get_clean_laps(bahrain_id)
clean[["driverId", "lap", "secs", "tire_age"]].head(10)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|        | driverId | lap | secs   | tire_age |
|--------|----------|-----|--------|----------|
| 812574 | 830      | 2   | 96.296 | 2        |
| 812575 | 830      | 3   | 96.753 | 3        |
| 812576 | 830      | 4   | 96.647 | 4        |
| 812577 | 830      | 5   | 97.173 | 5        |
| 812578 | 830      | 6   | 97.092 | 6        |
| 812579 | 830      | 7   | 97.038 | 7        |
| 812580 | 830      | 8   | 97.024 | 8        |
| 812581 | 830      | 9   | 97.229 | 9        |
| 812582 | 830      | 10  | 96.960 | 10       |
| 812583 | 830      | 11  | 97.085 | 11       |

</div>

Tire wear is not the only thing changing: the car also gets lighter and
faster as fuel burns off. Tire age resets after each stop but lap number
does not, so a regression with both can separate the two effects.

$$\text{lap time} = \beta_0 + \beta_1 \cdot \text{lap} + \beta_2 \cdot \text{tire age}$$

``` python
model = smf.ols("secs ~ lap + tire_age", data=clean).fit()
model.params.round(3)
```

    Intercept    97.984
    lap          -0.075
    tire_age      0.109
    dtype: float64

Burning fuel makes the car about **0.08 seconds faster per lap**, and
tire age makes it about **0.11 seconds slower per lap**.

Tire wear varies by track, so the loop below runs the same regression on
every 2024 race. It also saves each track’s tire curve (lap times with
the fuel effect removed) and the most common number of stops teams
actually made. Lap 1 stops are not counted, since they usually come from
a red flag or crash (in Japan, 18 cars changed tires after a lap-1
stoppage).

``` python
rows = []
curves = []
for _, race in season.iterrows():
    clean = get_clean_laps(race["raceId"])
    model = smf.ols("secs ~ lap + tire_age", data=clean).fit()

    clean["no_fuel"] = clean["secs"] - model.params["lap"] * clean["lap"]
    curve = clean.groupby("tire_age")["no_fuel"].mean().reset_index()
    curve["seconds_slower"] = curve["no_fuel"] - curve["no_fuel"].iloc[0]
    curve["race"] = race["name"]
    curves.append(curve)

    stops = pit_stops[(pit_stops["raceId"] == race["raceId"]) & (pit_stops["lap"] > 1)]
    actual_stops = stops.groupby("driverId").size().value_counts().sort_index().idxmax()
    rows.append([race["raceId"], race["name"], clean["lap"].max(), model.params["tire_age"], actual_stops])

season_df = pd.DataFrame(rows, columns=["raceId", "race", "laps", "deg", "actual_stops"])
season_df = season_df.merge(pit_loss_table[["raceId", "pit_loss"]], on="raceId")
season_df.round(3)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | raceId | race           | laps | deg    | actual_stops | pit_loss |
|-----|--------|----------------|------|--------|--------------|----------|
| 0   | 1121   | Bahrain        | 57   | 0.109  | 2            | 24.819   |
| 1   | 1122   | Saudi Arabian  | 50   | 0.011  | 1            | 22.162   |
| 2   | 1123   | Australian     | 57   | 0.049  | 2            | 18.001   |
| 3   | 1124   | Japanese       | 53   | 0.119  | 2            | 23.358   |
| 4   | 1125   | Chinese        | 56   | 0.056  | 2            | 22.949   |
| 5   | 1126   | Miami          | 57   | 0.016  | 1            | 22.621   |
| 6   | 1127   | Emilia Romagna | 63   | 0.054  | 1            | 30.149   |
| 7   | 1128   | Monaco         | 78   | 0.020  | 1            | 24.239   |
| 8   | 1129   | Canadian       | 70   | -0.039 | 2            | 24.751   |
| 9   | 1130   | Spanish        | 66   | 0.086  | 2            | 22.300   |
| 10  | 1131   | Austrian       | 71   | 0.070  | 2            | 21.692   |
| 11  | 1132   | British        | 52   | 0.118  | 2            | 29.341   |
| 12  | 1133   | Hungarian      | 70   | 0.088  | 2            | 21.812   |
| 13  | 1134   | Belgian        | 44   | 0.078  | 2            | 23.078   |
| 14  | 1135   | Dutch          | 72   | 0.035  | 1            | 21.232   |
| 15  | 1136   | Italian        | 53   | 0.058  | 1            | 24.699   |
| 16  | 1137   | Azerbaijan     | 50   | 0.060  | 1            | 20.632   |
| 17  | 1138   | Singapore      | 62   | 0.058  | 1            | 29.601   |
| 18  | 1139   | United States  | 56   | 0.030  | 1            | 24.228   |
| 19  | 1140   | Mexico City    | 71   | 0.037  | 1            | 22.690   |
| 20  | 1141   | São Paulo      | 69   | -0.103 | 2            | 25.564   |
| 21  | 1142   | Las Vegas      | 50   | 0.086  | 2            | 21.294   |
| 22  | 1143   | Qatar          | 57   | -0.045 | 3            | 28.687   |
| 23  | 1144   | Abu Dhabi      | 58   | 0.050  | 1            | 22.501   |

</div>

Some races show **negative** degradation, which is impossible. Canada
and São Paulo were wet, so the track got faster as it dried, and Qatar
had multiple safety cars and tire problems. We drop them.

``` python
dry = season_df[season_df["deg"] > 0].copy()
len(dry)
```

    21

Now let’s compare tire curves from a few tracks.

``` python
all_curves = pd.concat(curves)
show = all_curves[all_curves["race"].isin(["Bahrain", "Japanese", "Italian", "Miami"]) & (all_curves["tire_age"] <= 30)]

sns.lineplot(data=show, x="tire_age", y="seconds_slower", hue="race")
plt.title("Tire Curve per Track (2024)")
plt.show()
```

![](readme_files/figure-commonmark/cell-14-output-1.png)

Bahrain and Suzuka wear tires fast, Miami is much flatter, and Monza is
in between. The curves are close to straight lines, which supports the
model’s assumption that wear is linear. This is why one strategy does
not fit every track.

## Optimal Strategy Calculation

Now we have both numbers: **tire degradation** and **pit loss**. The
time lost to tire wear in a stint of length $L$ is:

$$d \cdot (0 + 1 + 2 + \dots + (L-1)) = d \cdot \frac{L(L-1)}{2}$$

The function below tries 1 to 6 stops, splits the race into equal
stints, and keeps the fastest option. Every driver must stop at least
once (two tire compounds are required), and no stint can be longer than
35 laps (my assumption). Fuel is left out because it burns the same no
matter when you stop.

``` python
def optimal_strategy(laps, deg, pit_loss):
    best_stops = None
    best_time = None
    for stops in range(1, 7):
        stint = laps / (stops + 1)
        if stint > 35:
            continue
        time_lost = (stops + 1) * deg * stint * (stint - 1) / 2 + pit_loss * stops
        if best_time is None or time_lost < best_time:
            best_stops = stops
            best_time = time_lost
    return best_stops
```

First, Bahrain:

``` python
bahrain = dry[dry["race"] == "Bahrain"].iloc[0]
optimal_strategy(bahrain["laps"], bahrain["deg"], bahrain["pit_loss"])
```

    2

The model says **2 stops**, three stints of 19 laps. Here is what the
drivers actually did (number of stops: number of drivers):

``` python
pit_stops[pit_stops["raceId"] == bahrain_id].groupby("driverId").size().value_counts()
```

    2    17
    3     3
    Name: count, dtype: int64

17 of 20 drivers made 2 stops, so the model matched most teams. Now
let’s run it on every dry race.

``` python
model_stops = []
for _, r in dry.iterrows():
    model_stops.append(optimal_strategy(r["laps"], r["deg"], r["pit_loss"]))

dry["model_stops"] = model_stops
dry["match"] = dry["model_stops"] == dry["actual_stops"]
print("Matched", dry["match"].sum(), "of", len(dry), "races")

plt.figure(figsize=(14, 6))
plt.bar(dry["race"], dry["actual_stops"], color="lightblue", label="Real strategy (most common)")
plt.scatter(dry["race"], dry["model_stops"], color="darkred", s=120, zorder=3, label="Model's optimal strategy")
plt.title("Real vs. Optimal Pit Strategy, 2024 Season")
plt.xticks(rotation=60)
plt.yticks([0, 1, 2, 3])
plt.legend()
plt.show()
```

    Matched 13 of 21 races

![](readme_files/figure-commonmark/cell-18-output-2.png)

The model matches most real strategies. Where it misses shows its
limits:

- **Long races (Monaco, Zandvoort, Mexico):** These are over 70 laps.
  The 35-lap max stint forces a second stop, while real teams managed
  their tires to make one stop work.
- **Monaco:** Overtaking is so hard that track position matters more
  than tires, so teams stay out longer.
- **Australia, China, Britain, Belgium, and Las Vegas:** Teams made one
  more stop than the model. Real tires can wear unevenly or grain,
  Britain had rain, and Australia had the cheapest pit lane of the
  season (about 18 seconds), making an extra stop cheap.

## When does the answer change?

The best strategy depends on just two numbers, so we can test every
combination. The chart below shows the optimal number of stops for a
57-lap race.

``` python
deg_values = np.arange(0.02, 0.21, 0.01).round(2)
pit_values = range(15, 36)

grid = pd.DataFrame(index=deg_values, columns=pit_values)
for d in deg_values:
    for p in pit_values:
        grid.loc[d, p] = optimal_strategy(57, d, p)

plt.figure(figsize=(12, 7))
sns.heatmap(grid.astype(int), annot=True, cmap="Reds", cbar=False).invert_yaxis()
plt.title("Optimal Number of Stops for a 57-Lap Race")
plt.xlabel("Pit loss (seconds)")
plt.ylabel("Tire degradation (seconds per lap)")
plt.show()
```

![](readme_files/figure-commonmark/cell-19-output-1.png)

High tire wear and a cheap pit lane favor more stops, while low wear or
an expensive pit lane favor fewer. Bahrain 2024 (about 0.11 s/lap and 25
s of pit loss) sits in the 2-stop zone, which matches what most teams
did.

# Conclusion

Using two numbers from real F1 data, **how fast tires wear and how much
a pit stop costs**, the model found the fastest strategy and matched
what most teams did in most dry races of 2024.

It has limits: the data does not show tire compounds, it assumes linear
tire wear, and it ignores traffic, undercuts, and safety cars. Real
teams use more detailed models, but the core idea is the same: **compare
the time lost by stopping with the time lost by staying out.**
