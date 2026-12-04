# %% [markdown]
# # Global CO₂ Emissions — CRISP-DM Data Visualization Project
# **Course:** CSCC 44 — Final Project
# **Group members:** *(write the complete names of all members here)*
# **Dataset:** Our World in Data — CO₂ and Greenhouse Gas Emissions (`visualizing_global_co2_data.csv`)
#
# ---
# ## Phase 1 — Business Understanding
# **Problem statement:** Which countries and energy sources drive global CO₂ emissions, how have emissions changed over time, and how do population and wealth (GDP) relate to emissions?
#
# **Objectives**
# 1. Describe how global CO₂ emissions have changed over time.
# 2. Identify the largest emitters (total and per person).
# 3. Show which fuels (coal, oil, gas, cement, flaring) contribute most.
# 4. Examine the relationship between GDP, population and CO₂.
# 5. Group countries with similar emission profiles (clustering) and predict emissions (regression).
#
# **Success criteria:** clear, reproducible visualizations that answer each question, and models evaluated with silhouette score (clustering) and R² / RMSE (regression).

# %%
# Setup
import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, r2_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
os.makedirs("figures", exist_ok=True)

def save(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## Phase 2 — Data Understanding
# Load the dataset. **In Google Colab**, run the cell and upload `visualizing_global_co2_data.csv` when prompted.

# %%
CSV = "visualizing_global_co2_data.csv"
if not os.path.exists(CSV):
    try:
        from google.colab import files   # only works in Colab
        print("Please upload", CSV)
        files.upload()
    except ImportError:
        CSV = "/mnt/user-data/uploads/visualizing_global_co2_data.csv"   # fallback path

df = pd.read_csv(CSV)
print("Shape:", df.shape)
print("Years:", df.year.min(), "-", df.year.max())
print("Unique entities:", df.country.nunique())
df.head()

# %%
# Data types and summary statistics of key columns
key_cols = ["co2", "co2_per_capita", "gdp", "population", "coal_co2", "oil_co2",
            "gas_co2", "cement_co2", "flaring_co2", "energy_per_capita", "methane"]
display(df[key_cols].describe().T.round(2)) if "display" in globals() else print(df[key_cols].describe().T.round(2))

# %%
# Missing values: which columns are usable?
missing = (df.isna().mean() * 100).sort_values(ascending=False)
print("Columns with >50% missing:", (missing > 50).sum(), "of", len(missing))
plt.figure(figsize=(8, 4.5))
m = df[key_cols].isna().mean().mul(100).sort_values()
sns.barplot(x=m.values, y=m.index, color="#4c78a8")
plt.xlabel("% missing"); plt.title("Missing values in key columns (all rows)")
save("01_missing_values")

# %% [markdown]
# **Findings:** `gdp` and `methane` have a lot of missing data, mostly in early years, and the dataset mixes real countries with regional aggregates (World, Asia, OECD, ...). Both issues are handled in the next phase.

# %% [markdown]
# ## Phase 3 — Data Preparation
# Steps:
# 1. Separate **World** totals from **country-level** rows (rows with an `iso_code`; this removes continents and income groups).
# 2. Keep country data from **1990 onward**, where reporting is most complete.
# 3. Drop rows with no `co2` value.
# 4. Create derived features: GDP per capita, fuel shares, decade.

# %%
world = df[df.country == "World"].copy()

c = df[df.iso_code.notna() & (df.year >= 1990)].copy()
c = c.dropna(subset=["co2"])

c["gdp_per_capita"] = c["gdp"] / c["population"]
for fuel in ["coal", "oil", "gas", "cement", "flaring"]:
    c[f"{fuel}_share"] = c[f"{fuel}_co2"] / c["co2"] * 100
c["decade"] = (c["year"] // 10) * 10

print("Country-level rows kept:", c.shape[0], "| countries:", c.country.nunique())
latest_gdp_year = int(c.dropna(subset=["gdp"]).year.max())
latest_year = int(c.year.max())
print("Latest year with CO2:", latest_year, "| latest year with GDP:", latest_gdp_year)

clean_cols = ["country", "iso_code", "year", "decade", "population", "gdp", "gdp_per_capita", "co2",
              "co2_per_capita", "coal_co2", "oil_co2", "gas_co2", "cement_co2", "flaring_co2",
              "coal_share", "oil_share", "gas_share", "cement_share", "flaring_share",
              "energy_per_capita", "share_global_co2", "cumulative_co2"]
c[clean_cols].to_csv("co2_cleaned.csv", index=False)
print("Saved co2_cleaned.csv")

# %% [markdown]
# ## Phase 4a — Exploratory Visualizations (answering the guiding questions)
# ### Q1. How have global emissions changed over time?

# %%
w = world[world.year >= 1900]
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(w.year, w.co2 / 1000, color="#d62728", lw=2.2)
ax.fill_between(w.year, w.co2 / 1000, alpha=.15, color="#d62728")
ax.set_ylabel("Billion tonnes CO₂"); ax.set_xlabel("Year")
ax.set_title("Global CO₂ emissions, 1900–" + str(int(w.year.max())))
save("02_global_trend")

# %% [markdown]
# ### Q2. Who are the largest emitters?

# %%
latest = c[c.year == latest_year]
top10 = latest.nlargest(10, "co2")
fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=top10, y="country", x="co2", color="#4c78a8", ax=ax)
for i, (v, s) in enumerate(zip(top10.co2, top10.share_global_co2)):
    ax.text(v, i, f"  {s:.1f}%", va="center", fontsize=9)
ax.set_xlabel("Million tonnes CO₂ (label = share of global)"); ax.set_ylabel("")
ax.set_title(f"Top 10 CO₂ emitters, {latest_year}")
save("03_top10_emitters")

# %%
top5 = latest.nlargest(5, "co2").country.tolist()
fig, ax = plt.subplots(figsize=(9, 4.8))
for ctry in top5:
    d = c[c.country == ctry]
    ax.plot(d.year, d.co2, lw=2, label=ctry)
ax.set_ylabel("Million tonnes CO₂"); ax.legend(); ax.set_title("Emission trends of the top 5 emitters since 1990")
save("04_top5_trends")

# %% [markdown]
# ### Q3. Who emits the most *per person*?
# Only countries with a population above 1 million are shown, so tiny states do not dominate.

# %%
pc = latest[latest.population > 1e6].nlargest(10, "co2_per_capita")
fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=pc, y="country", x="co2_per_capita", color="#f58518", ax=ax)
ax.set_xlabel("Tonnes CO₂ per person"); ax.set_ylabel("")
ax.set_title(f"Highest per-capita emitters, {latest_year} (population > 1M)")
save("05_per_capita")

# %% [markdown]
# ### Q4. Which fuels drive emissions?

# %%
fuels = ["coal_co2", "oil_co2", "gas_co2", "cement_co2", "flaring_co2"]
wf = world[(world.year >= 1900)].set_index("year")[fuels].dropna(how="all").fillna(0)
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.stackplot(wf.index, (wf / 1000).T, labels=[f.replace("_co2", "").title() for f in fuels],
             colors=["#444444", "#c9a227", "#4c78a8", "#9d9d9d", "#e45756"])
ax.set_ylabel("Billion tonnes CO₂"); ax.legend(loc="upper left")
ax.set_title("Global CO₂ emissions by source")
save("06_fuel_mix")

# %%
mix = latest.nlargest(8, "co2").set_index("country")[["coal_share", "oil_share", "gas_share", "cement_share", "flaring_share"]]
mix.columns = [x.replace("_share", "").title() for x in mix.columns]
ax = mix.plot(kind="barh", stacked=True, figsize=(9, 4.8),
              color=["#444444", "#c9a227", "#4c78a8", "#9d9d9d", "#e45756"])
ax.set_xlabel("% of country's CO₂"); ax.set_ylabel(""); ax.set_title(f"Fuel mix of the 8 largest emitters, {latest_year}")
ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
save("07_fuel_mix_countries")

# %% [markdown]
# ### Q5. How do wealth and population relate to emissions?

# %%
g = c[c.year == latest_gdp_year].dropna(subset=["gdp_per_capita", "co2_per_capita", "population"])
fig, ax = plt.subplots(figsize=(9, 5.5))
sc = ax.scatter(g.gdp_per_capita, g.co2_per_capita, s=g.population / g.population.max() * 1800 + 8,
                alpha=.5, c="#4c78a8", edgecolor="white")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("GDP per capita (log scale)"); ax.set_ylabel("CO₂ per capita, tonnes (log scale)")
ax.set_title(f"Wealth vs emissions per person, {latest_gdp_year} (bubble size = population)")
for _, r in g.nlargest(5, "population").iterrows():
    ax.annotate(r.country, (r.gdp_per_capita, r.co2_per_capita), fontsize=8)
save("08_gdp_vs_co2")

# %%
corr_cols = ["co2", "co2_per_capita", "gdp", "population", "energy_per_capita", "coal_co2", "oil_co2", "gas_co2"]
corr = np.log1p(g[corr_cols].clip(lower=0)).corr()
plt.figure(figsize=(7.5, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True)
plt.title(f"Correlation of key variables (log scale), {latest_gdp_year}")
save("09_correlation")

# %% [markdown]
# ## Phase 4b — Modeling
# ### Model 1: K-Means clustering of countries by emission profile
# Features (log-transformed where skewed): CO₂ per capita, GDP per capita, coal share, oil share, gas share.

# %%
feat = ["co2_per_capita", "gdp_per_capita", "coal_share", "oil_share", "gas_share"]
cl = g.dropna(subset=feat).copy()
cl = cl[(cl.co2_per_capita > 0) & (cl.gdp_per_capita > 0)]
X = cl[feat].copy()
X["co2_per_capita"] = np.log(X["co2_per_capita"]); X["gdp_per_capita"] = np.log(X["gdp_per_capita"])
Xs = StandardScaler().fit_transform(X)

ks = range(2, 9)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
    inertia.append(km.inertia_); sil.append(silhouette_score(Xs, km.labels_))

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
axs[0].plot(list(ks), inertia, "o-"); axs[0].set_title("Elbow method"); axs[0].set_xlabel("k"); axs[0].set_ylabel("Inertia")
axs[1].plot(list(ks), sil, "o-", color="#e45756"); axs[1].set_title("Silhouette score"); axs[1].set_xlabel("k")
save("10_choose_k")
best_k = list(ks)[int(np.argmax(sil))]
print("Silhouette by k:", dict(zip(ks, np.round(sil, 3))), "-> best k =", best_k)

# %%
K = 4   # silhouette is highest at k=3 (0.39) but k=4 is close (0.35) and gives more interpretable groups
km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(Xs)
cl["cluster"] = km.labels_
print("Silhouette for K =", K, ":", round(silhouette_score(Xs, km.labels_), 3))

profile = cl.groupby("cluster").agg(countries=("country", "count"), co2_per_capita=("co2_per_capita", "median"),
                                    gdp_per_capita=("gdp_per_capita", "median"), coal_share=("coal_share", "median"),
                                    oil_share=("oil_share", "median"), gas_share=("gas_share", "median")).round(1)
print(profile)
# Data-driven cluster names (so labels stay correct even if cluster numbers change)
names, left = {}, set(profile.index)
k = profile.gdp_per_capita.idxmin();                names[k] = "Low-income, low-emission"; left.discard(k)
k = profile.loc[list(left)].coal_share.idxmax();    names[k] = "Coal-dependent";           left.discard(k)
k = profile.loc[list(left)].gas_share.idxmax();     names[k] = "Gas & oil-rich";           left.discard(k)
names[left.pop()] = "Oil-dependent"
cl["segment"] = cl.cluster.map(names)
profile.index = [f"{i}: {names[i]}" for i in profile.index]
print(profile.to_string())
for k in range(K):
    ex = cl[cl.cluster == k].nlargest(5, "co2").country.tolist()
    print(f"{names[k]}: {ex}")

fig, ax = plt.subplots(figsize=(9, 5.5))
sns.scatterplot(data=cl, x="gdp_per_capita", y="co2_per_capita", hue="segment", palette="Set2", s=70, ax=ax)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_title(f"K-Means clusters of countries ({latest_gdp_year})")
ax.set_xlabel("GDP per capita (log)"); ax.set_ylabel("CO₂ per capita (log)")
for _, r in cl.nlargest(6, "co2").iterrows():
    ax.annotate(r.country, (r.gdp_per_capita, r.co2_per_capita), fontsize=8)
save("11_clusters")

# %% [markdown]
# ### Model 2: Predicting a country's CO₂ emissions (regression)
# Predict `log(CO₂)` from `log(GDP)`, `log(population)` and `year`.
# **Time-based split:** train on years up to 2014, test on later years, so the model is tested on data it has not seen.

# %%
r = c.dropna(subset=["gdp", "population", "co2"])
r = r[(r.co2 > 0) & (r.gdp > 0)].copy()
r["log_gdp"] = np.log(r.gdp); r["log_pop"] = np.log(r.population); r["log_co2"] = np.log(r.co2)
F = ["log_gdp", "log_pop", "year"]
train, test = r[r.year <= 2014], r[r.year > 2014]
print("Train rows:", len(train), "| Test rows:", len(test))

models = {"Linear Regression": LinearRegression(),
          "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)}
rows, preds = [], {}
for name, m in models.items():
    m.fit(train[F], train.log_co2)
    p = m.predict(test[F]); preds[name] = p
    rows.append({"Model": name, "R²": r2_score(test.log_co2, p),
                 "RMSE (log)": np.sqrt(mean_squared_error(test.log_co2, p)),
                 "MAE (log)": mean_absolute_error(test.log_co2, p)})
results = pd.DataFrame(rows).round(3)
print(results.to_string(index=False))

# %%
best = results.sort_values("R²", ascending=False).iloc[0]["Model"]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
axs[0].scatter(np.exp(test.log_co2), np.exp(preds[best]), alpha=.35, s=14)
lim = [test.co2.min(), test.co2.max()]
axs[0].plot(lim, lim, "r--"); axs[0].set_xscale("log"); axs[0].set_yscale("log")
axs[0].set_xlabel("Actual CO₂ (Mt)"); axs[0].set_ylabel("Predicted CO₂ (Mt)"); axs[0].set_title(f"{best}: actual vs predicted")
imp = pd.Series(models["Random Forest"].feature_importances_, index=F).sort_values()
imp.plot(kind="barh", ax=axs[1], color="#54a24b"); axs[1].set_title("Random Forest feature importance")
save("12_regression")

# %% [markdown]
# ## Phase 5 — Evaluation
# The cell below prints the key findings so they always match the data. Use them in the report and video.

# %%
w_last = world.dropna(subset=["co2"]).iloc[-1]
w_1990 = world[world.year == 1990].co2.iloc[0]
w_2000 = world[world.year == 2000].co2.iloc[0]
top3 = latest.nlargest(3, "co2")
print(f"1. Global CO2 reached {w_last.co2/1000:.1f} Gt in {int(w_last.year)}, up {100*(w_last.co2/w_1990-1):.0f}% from 1990 ({w_1990/1000:.1f} Gt).")
print(f"2. The top 3 emitters in {latest_year} - {', '.join(top3.country)} - produce {top3.share_global_co2.sum():.1f}% of global CO2.")
print(f"3. Highest per-capita emitter (pop > 1M): {pc.iloc[0].country} at {pc.iloc[0].co2_per_capita:.1f} t per person; "
      f"the median country emits {latest.co2_per_capita.median():.1f} t.")
fm = world[world.year == int(world.dropna(subset=['coal_co2']).year.max())].iloc[0]
tot = fm[fuels].sum()
print(f"4. Global fuel split in {int(fm.year)}: " + ", ".join(f"{f.replace('_co2','')} {100*fm[f]/tot:.0f}%" for f in fuels))
print(f"5. Correlation (log) of GDP with CO2: {corr.loc['gdp','co2']:.2f}; population with CO2: {corr.loc['population','co2']:.2f}.")
print(f"6. Clustering: {K} groups, silhouette = {silhouette_score(Xs, km.labels_):.2f}.")
print(f"7. Regression: best model = {best}, R² = {results.set_index('Model').loc[best,'R²']:.3f} on unseen later years.")

# %% [markdown]
# **Evaluation against the objectives**
# - Objectives 1-4 are answered directly by the visualizations (Q1-Q5).
# - Objective 5: clustering separates countries by income level and fuel profile (low-income/low-emission, coal-dependent, oil-dependent, gas & oil-rich). The regression predicts a country's total emissions well from GDP, population and year, so economic size and population explain most of the variation in *total* emissions.
#
# **Limitations:** missing GDP data restricts modeling to recent years; emissions here are *territorial* (production-based) and exclude trade-adjusted consumption emissions; K-Means assumes roughly spherical clusters.
#
# ## Phase 6 — Deployment
# Deliverables: this notebook, `co2_cleaned.csv`, the `figures/` folder, the written report, and the demo video link (in a `.txt` file), all zipped and submitted.
