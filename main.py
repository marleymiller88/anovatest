import pandas as pd
import numpy as np
from scipy import stats

# 1) Load raw Qualtrics export (NOT dashboard export)
df = pd.read_csv("YOUR_RAW_QUALTRICS_EXPORT.csv")

# 2) Edit these to match your real column names
awareness_col = "Q1_familiarity"      # awareness of Montana Coffee Lab
recommend_col = "Q7_recommend"        # likelihood to recommend

# 3) Keep only the two variables we need and drop missing
d = df[[awareness_col, recommend_col]].dropna()

# 4) Recode awareness into three ordered groups if needed
# If your awareness is already text exactly like below, this will work.
awareness_map = {
    "I have never heard of MT Coffee Lab": "never",
    "I am somewhat familiar with MT Coffee Lab": "somewhat",
    "I am very familiar with MT Coffee Lab": "very"
}
d["awareness_group"] = d[awareness_col].map(awareness_map)

# If awareness is numeric already, comment out the map above and do:
# d["awareness_group"] = d[awareness_col].replace({1:"never",2:"somewhat",3:"very"})

# 5) Recode recommendation to numeric 1 to 5 if it is text
recommend_map = {
    "Extremely unlikely": 1,
    "Somewhat unlikely": 2,
    "Neither likely nor unlikely": 3,
    "Somewhat likely": 4,
    "Extremely likely": 5
}
if d[recommend_col].dtype == object:
    d["recommend_num"] = d[recommend_col].map(recommend_map)
else:
    d["recommend_num"] = d[recommend_col]

# 6) Split DV by awareness group
groups = []
group_names = ["never", "somewhat", "very"]
for g in group_names:
    groups.append(d.loc[d["awareness_group"] == g, "recommend_num"].dropna())

# 7) Descriptives per group
print("\nGroup descriptives:")
for name, vals in zip(group_names, groups):
    print(name, "n =", len(vals), "mean =", round(vals.mean(), 3), "sd =", round(vals.std(ddof=1), 3))

# 8) One way ANOVA
F, p = stats.f_oneway(*groups)
print("\nANOVA results:")
print("F =", F, "p =", p)

# 9) Effect size eta squared
overall_mean = d["recommend_num"].mean()
ss_between = sum(len(vals) * (vals.mean() - overall_mean)**2 for vals in groups)
ss_within = sum(((vals - vals.mean())**2).sum() for vals in groups)
eta2 = ss_between / (ss_between + ss_within)
print("eta squared =", eta2)

# 10) Optional Tukey post hoc (requires statsmodels)
try:
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
    tukey = pairwise_tukeyhsd(endog=d["recommend_num"], groups=d["awareness_group"], alpha=0.05)
    print("\nTukey post hoc:")
    print(tukey)
except Exception as e:
    print("\nTukey not run. If you want it, install statsmodels.")
