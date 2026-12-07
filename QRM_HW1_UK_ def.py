# ===============================================================
# QUANTITATIVE RISK MANAGEMENT - HOMEWORK 1 (A.Y. 2026/2027)
# Prof. M. Caporin - University of Padova
# Group 2 - UK market: BOLLA, ANTONIOLLI, BETTIN, SERGIACOMI
# ---------------------------------------------------------------

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
from scipy.special import xlogy
from arch import arch_model
from statsmodels.tsa.stattools import acf, adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

# Create output directory for all figures
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)


# ===============================================================
# QUESTION 1 - DATA LOADING AND SAMPLE SPLIT
# ===============================================================
# 1.1 Load daily close prices (worksheet Foglio2)
DATA_FILE = "UK_DATA.xlsx"   # LSEG prices, UK large caps (GBp)
SHEET = "Foglio2"            # cleaned sheet: Date + 15 price columns

raw = pd.read_excel(DATA_FILE, sheet_name=SHEET, header=0)

# First column = dates, remaining columns = prices
dates_P = pd.to_datetime(raw.iloc[:, 0]).to_numpy()
names = raw.columns[1:].astype(str).to_numpy()
P = raw.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

# 1.2 Log returns scaled by 100 and date alignment
# r_t = 100 * (log P_t - log P_{t-1})
R = 100.0 * np.diff(np.log(P), axis=0)

# Returns start at the second observation: drop the first date
dates_R = dates_P[1:]
dates = pd.DatetimeIndex(dates_R)   # DatetimeIndex alias for plotting
n_assets = R.shape[1]
T = len(dates_R)

# 1.3 In-sample / out-of-sample split (by date)
END_IN = np.datetime64("2025-09-30")     # last in-sample day
START_OUT = np.datetime64("2025-10-01")  # first out-of-sample day

is_in = dates_R <= END_IN
is_out = dates_R >= START_OUT
T_in = int(is_in.sum())
T_out = int(is_out.sum())

print(f"Assets: {n_assets} ({', '.join(names)})")
print(f"Prices:  {pd.Timestamp(dates_P[0]).date()} -> {pd.Timestamp(dates_P[-1]).date()} "
      f"({len(dates_P)} obs)")
print(f"Returns: {pd.Timestamp(dates_R[0]).date()} -> {pd.Timestamp(dates_R[-1]).date()} "
      f"({T} obs)")
print(f"In-sample:     {pd.Timestamp(dates_R[is_in][0]).date()} -> "
      f"{pd.Timestamp(dates_R[is_in][-1]).date()} (T_in = {T_in})")
print(f"Out-of-sample: {pd.Timestamp(dates_R[is_out][0]).date()} -> "
      f"{pd.Timestamp(dates_R[is_out][-1]).date()} (T_out = {T_out})")


# ===============================================================
# QUESTION 2 - DESCRIPTIVE ANALYSIS (FULL SAMPLE)
# ===============================================================
# 2.1 Descriptive statistics, normality, stationarity and dependence tests
N_LAGS = 20                     # lags for ACF and Ljung-Box summaries
rows = []
for j, n in enumerate(names):
    x = R[:, j]
    z = (x - x.mean()) / x.std(ddof=1)
    jb = stats.jarque_bera(x)
    lb = acorr_ljungbox(x, lags=[5, 10, N_LAGS])["lb_pvalue"].to_numpy()
    lb2 = acorr_ljungbox(x ** 2, lags=[5, 10, N_LAGS])["lb_pvalue"].to_numpy()
    lm_p = het_arch(x, nlags=10)[1]
    adf_p = adfuller(x)[1]

    rows.append({
        "Mean": x.mean(), "Std": x.std(ddof=1), "Ann. vol (%)": x.std(ddof=1) * np.sqrt(252),
        "Skew": stats.skew(x, bias=False), "Ex. kurt": stats.kurtosis(x, bias=False),
        "Min": x.min(), "Date min": dates[x.argmin()].date(),
        "Max": x.max(), "Date max": dates[x.argmax()].date(),
        "JB p": jb.pvalue,
        "ADF p": adf_p,
        "LB(5) p": lb[0], "LB(10) p": lb[1], f"LB({N_LAGS}) p": lb[2],
        "LB2(5) p": lb2[0], "LB2(10) p": lb2[1], f"LB2({N_LAGS}) p": lb2[2],
        "ARCH-LM(10) p": lm_p,
        "#|z|>3": int((np.abs(z) > 3).sum()), "#|z|>4": int((np.abs(z) > 4).sum()),
    })
desc = pd.DataFrame(rows, index=names)
print("\n>>> Table 2.1: Descriptive statistics (full sample)")
print(desc.round(4).to_string())
print(f"Expected #|z|>3 under Normality: {T * 2 * stats.norm.sf(3):.1f}; "
      f"expected #|z|>4: {T * 2 * stats.norm.sf(4):.2f}")

# 2.2 ACF summary and heatmaps
T_CRIT = 1.96                   # two-sided 5% critical value (ACF band)
band = T_CRIT / np.sqrt(T)
ACF_R = np.array([acf(R[:, j], nlags=N_LAGS, fft=True)[1:] for j in range(n_assets)])
ACF_R2 = np.array([acf(R[:, j] ** 2, nlags=N_LAGS, fft=True)[1:] for j in range(n_assets)])
lags = np.arange(1, N_LAGS + 1)

acf_tab = pd.DataFrame({
    "# sig. lags r": (np.abs(ACF_R) > band).sum(axis=1),
    "Sig. lags r": [", ".join(map(str, lags[np.abs(a) > band])) for a in ACF_R],
    "ACF(1) r": ACF_R[:, 0],
    "# sig. lags r^2": (np.abs(ACF_R2) > band).sum(axis=1),
    "ACF(1) r^2": ACF_R2[:, 0],
}, index=names)
print("\n>>> Table 2.2: Significant autocorrelations")
print(acf_tab.round(4).to_string())

# Figure 2.1 - ACF heatmaps
fig, axes = plt.subplots(1, 2, figsize=(16, 6), constrained_layout=True)
fig.suptitle(f"ACF of returns and squared returns (dot = outside +/-{band:.3f})")
for ax, (title, A, lim) in zip(axes, [("Returns", ACF_R, 0.15), ("Squared returns", ACF_R2, 0.4)]):
    im = ax.imshow(A, cmap="coolwarm", vmin=-lim, vmax=lim, aspect="auto")
    ii, kk = np.where(np.abs(A) > band)
    ax.scatter(kk, ii, s=8, color="black")
    ax.set_xticks(range(N_LAGS))
    ax.set_xticklabels(lags)
    ax.set_yticks(range(n_assets))
    ax.set_yticklabels(names)
    ax.set_xlabel("Lag")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Autocorrelation")
fig.savefig(f"{FIG_DIR}/fig2_1_acf_heatmaps.png", dpi=150)

# 2.3 Visual diagnostics: normalized prices, returns, histograms, QQ-plots
# Figure 2.2 - prices normalised to 100
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(dates_P, 100 * P / P[0], linewidth=0.8)
ax.set_yscale("log")
ax.set_title("Prices normalised to 100 on the first day (log scale)")
ax.legend(names, ncol=5, fontsize=8)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig2_2_prices.png", dpi=150)

# Figure 2.3 - daily log returns
fig, axes = plt.subplots(4, 4, figsize=(17, 12), sharex=True)
axes = axes.ravel()
axes[-1].set_visible(False)
fig.suptitle("Daily log returns (%)")
for j, n in enumerate(names):
    axes[j].plot(dates, R[:, j], linewidth=0.5)
    axes[j].set_title(n)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig2_3_returns.png", dpi=150)

# Figure 2.4 - histograms vs Normal density (log scale)
fig, axes = plt.subplots(4, 4, figsize=(17, 12))
axes = axes.ravel()
axes[-1].set_visible(False)
fig.suptitle("Histogram of returns vs Normal density (log scale on frequencies)")
for j, n in enumerate(names):
    x = R[:, j]
    axes[j].hist(x, bins=100, density=True, color="tab:blue", alpha=0.7)
    g = np.linspace(x.min(), x.max(), 400)
    axes[j].plot(g, stats.norm.pdf(g, x.mean(), x.std(ddof=1)), color="tab:red")
    axes[j].set_yscale("log")
    axes[j].set_title(n)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig2_4_histograms.png", dpi=150)

# Figure 2.5 - QQ plots against the Normal
fig, axes = plt.subplots(4, 4, figsize=(17, 12))
axes = axes.ravel()
axes[-1].set_visible(False)
fig.suptitle("QQ plots of standardized returns vs Normal")
for j, n in enumerate(names):
    z = np.sort((R[:, j] - R[:, j].mean()) / R[:, j].std(ddof=1))
    q = stats.norm.ppf((np.arange(1, T + 1) - 0.5) / T)
    axes[j].scatter(q, z, s=3)
    axes[j].plot(q, q, color="tab:red", linewidth=0.8)
    axes[j].set_title(n)
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig2_5_qqplots.png", dpi=150)

# 2.4 Correlation across asset returns (full sample)
C_full = np.corrcoef(R, rowvar=False)
iu = np.triu_indices(n_assets, k=1)
print("\n>>> Table 2.3: Correlation matrix (full sample)")
print(pd.DataFrame(C_full, index=names, columns=names).round(2).to_string())
print(f"Pairwise correlations: mean {C_full[iu].mean():.3f}, "
      f"min {C_full[iu].min():.3f}, max {C_full[iu].max():.3f}")

# Figure 2.6 - correlation heatmap and distribution
fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
fig.suptitle("Full-sample correlations across asset returns")
im = axes[0].imshow(C_full, cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
axes[0].set_xticks(range(n_assets))
axes[0].set_xticklabels(names, rotation=90)
axes[0].set_yticks(range(n_assets))
axes[0].set_yticklabels(names)
fig.colorbar(im, ax=axes[0], shrink=0.8, label="Correlation")
axes[1].hist(C_full[iu], bins=25, color="tab:blue", edgecolor="white")
axes[1].set_xlabel("Correlation")
axes[1].set_ylabel("Frequency")
axes[1].set_title("Pairwise correlations")
fig.savefig(f"{FIG_DIR}/fig2_6_correlation.png", dpi=150)

# 2.5 Rolling moments and yearly summary
ROLL_WIN = 250                  # rolling window (about one trading year)
Rdf = pd.DataFrame(R, index=dates, columns=names)
roll = {
    "Rolling mean (%)": Rdf.rolling(ROLL_WIN).mean(),
    "Rolling std (%)": Rdf.rolling(ROLL_WIN).std(),
    "Rolling skewness": Rdf.rolling(ROLL_WIN).skew(),
    "Rolling excess kurtosis": Rdf.rolling(ROLL_WIN).kurt(),
}

avg_corr = np.full(T, np.nan)
for t in range(ROLL_WIN - 1, T):
    avg_corr[t] = np.corrcoef(R[t - ROLL_WIN + 1:t + 1], rowvar=False)[iu].mean()

# Figure 2.7 - rolling moments
fig, axes = plt.subplots(3, 2, figsize=(16, 11))
axes = axes.ravel()
fig.suptitle(f"Rolling moments, window = {ROLL_WIN} days")
for ax, (title, df) in zip(axes[:4], roll.items()):
    ax.plot(df.index, df.to_numpy(), color="tab:blue", linewidth=0.5, alpha=0.6)
    ax.plot(df.index, df.median(axis=1), color="black", linewidth=1.5)
    ax.set_title(title)
    custom_lines = [Line2D([0], [0], color="tab:blue", linewidth=0.5, alpha=0.6),
                    Line2D([0], [0], color="black", linewidth=1.5)]
    ax.legend(custom_lines, ['Assets', 'Median'], loc='upper left', fontsize=8)

axes[4].plot(dates, avg_corr, color="tab:purple")
axes[4].set_title("Rolling average pairwise correlation")
pair_intra = ("SHEL.L", "BP.L")
pair_cross = ("HSBA.L", "AZN.L")
axes[5].plot(dates, Rdf[pair_intra[0]].rolling(ROLL_WIN).corr(Rdf[pair_intra[1]]),
             label=f"{pair_intra[0]}-{pair_intra[1]}")
axes[5].plot(dates, Rdf[pair_cross[0]].rolling(ROLL_WIN).corr(Rdf[pair_cross[1]]),
             label=f"{pair_cross[0]}-{pair_cross[1]}")
axes[5].legend()
axes[5].set_title("Rolling correlation of two pairs")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig2_7_rolling_moments.png", dpi=150)

# Table 2.4 - yearly moments
years = dates.year
ytab = []
for y in np.unique(years):
    Ry = R[years == y]
    ytab.append({
        "Days": len(Ry), "Mean": Ry.mean(), "Std": Ry.std(axis=0, ddof=1).mean(),
        "Skew": stats.skew(Ry, axis=0, bias=False).mean(),
        "Ex. kurt": stats.kurtosis(Ry, axis=0, bias=False).mean(),
        "Avg corr": np.corrcoef(Ry, rowvar=False)[iu].mean(),
    })
print("\n>>> Table 2.4: Yearly moments (average across assets)")
print(pd.DataFrame(ytab, index=np.unique(years)).round(4).to_string())
plt.show()


# ===============================================================
# QUESTION 3 - IN-SAMPLE GJR-GARCH(1,1) AND PORTFOLIO (PORT)
# ===============================================================
# 3.1 GJR-GARCH(1,1) and GARCH(1,1), constant mean, Normal density,
#     estimated in-sample on each asset
fit_n = []       # GJR-GARCH(1,1) results (model of choice), one per series
fit_garch = []   # GARCH(1,1) results (benchmark for 3.5c), one per series

for j in range(n_assets):
    res = arch_model(R[:, j], mean="Constant", vol="GARCH", p=1, o=1, q=1,
                     dist="normal").fit(last_obs=T_in, cov_type="robust", disp="off")
    assert res.nobs == T_in
    fit_n.append(res)

    res = arch_model(R[:, j], mean="Constant", vol="GARCH", p=1, o=0, q=1,
                     dist="normal").fit(last_obs=T_in, cov_type="robust", disp="off")
    assert res.nobs == T_in
    fit_garch.append(res)

# 3.2 Portfolio weights from a positive-support density
seed = 2   # group number: fixed seed
rng = np.random.default_rng(seed)
u_draw = rng.uniform(0.0, 1.0, size=n_assets)   # 15 draws from Uniform(0,1)
w = u_draw / u_draw.sum()                       # normalized to sum to 1

print("\n>>> Table 3.1: portfolio weights (seed = 2, Uniform(0,1) draws normalized)")
print(pd.DataFrame({"weight": w}, index=names).round(4).to_string())
print(f"Sum of weights: {w.sum():.4f}")

# 3.3 Portfolio returns PORT (full sample)
PORT = R @ w
RP = np.column_stack([R, PORT])
names_all = list(names) + ["PORT"]
n_series = RP.shape[1]

# 3.4 GJR-GARCH(1,1) and GARCH(1,1) on PORT, GJR estimates table
res = arch_model(PORT, mean="Constant", vol="GARCH", p=1, o=1, q=1,
                 dist="normal").fit(last_obs=T_in, cov_type="robust", disp="off")
assert res.nobs == T_in
fit_n.append(res)

res = arch_model(PORT, mean="Constant", vol="GARCH", p=1, o=0, q=1,
                 dist="normal").fit(last_obs=T_in, cov_type="robust", disp="off")
assert res.nobs == T_in
fit_garch.append(res)

par_names = ["mu", "omega", "alpha[1]", "gamma[1]", "beta[1]"]
persistence = np.zeros(n_series)
half_life = np.zeros(n_series)
lr_vol = np.zeros(n_series)
tab = pd.DataFrame(index=names_all)

for j in range(n_series):
    prm, pv = fit_n[j].params, fit_n[j].pvalues
    persistence[j] = prm["alpha[1]"] + prm["gamma[1]"] / 2 + prm["beta[1]"]
    half_life[j] = np.log(0.5) / np.log(persistence[j])
    lr_vol[j] = np.sqrt(prm["omega"] / (1 - persistence[j]))

    for k in par_names:
        tab.loc[names_all[j], k] = prm[k]
        tab.loc[names_all[j], "p_" + k] = pv[k]
    tab.loc[names_all[j], "persist"] = persistence[j]
    tab.loc[names_all[j], "half_life"] = half_life[j]
    tab.loc[names_all[j], "lr_vol"] = lr_vol[j]
    tab.loc[names_all[j], "conv"] = fit_n[j].convergence_flag
    tab.loc[names_all[j], "not_sig_5%"] = ", ".join([k for k in par_names if pv[k] > 0.05])

print("\n>>> Table 3.2: GJR-GARCH(1,1) estimates, in-sample "
      f"(covariance type: {fit_n[0].cov_type})")
print(tab.round(4).to_string())

for j in range(n_series):
    if fit_n[j].convergence_flag != 0:
        print(f"WARNING: GJR on {names_all[j]} did not converge "
              f"(flag {fit_n[j].convergence_flag})")
    if persistence[j] >= 0.99:
        print(f"WARNING: GJR on {names_all[j]} has persistence {persistence[j]:.4f} >= 0.99")

# 3.5 In-sample conditional variances and standardized residuals
h_in = np.zeros((T_in, n_series))
Z_in = np.zeros((T_in, n_series))

for j in range(n_series):
    h_in[:, j] = fit_n[j].conditional_volatility[:T_in] ** 2
    Z_in[:, j] = fit_n[j].std_resid[:T_in]

# 3.5b Ljung-Box tests on Z_in and Z_in**2 (lag 10)
LB_LAG = 10
tab_lb = pd.DataFrame(index=names_all)
for j in range(n_series):
    tab_lb.loc[names_all[j], "p_LB(10) Z"] = acorr_ljungbox(
        Z_in[:, j], lags=[LB_LAG])["lb_pvalue"].iloc[0]
    tab_lb.loc[names_all[j], "p_LB(10) Z^2"] = acorr_ljungbox(
        Z_in[:, j] ** 2, lags=[LB_LAG])["lb_pvalue"].iloc[0]

print("\n>>> Table 3.3: Ljung-Box p-values (lag 10) on GJR standardized residuals, in-sample")
print(tab_lb.round(4).to_string())

# 3.5c Model choice: GARCH(1,1) vs GJR-GARCH(1,1)
tab_mc = pd.DataFrame(index=names_all)
for j in range(n_series):
    g, n = fit_garch[j], fit_n[j]
    LR = 2 * (n.loglikelihood - g.loglikelihood)
    tab_mc.loc[names_all[j], "LL_GARCH"] = g.loglikelihood
    tab_mc.loc[names_all[j], "LL_GJR"] = n.loglikelihood
    tab_mc.loc[names_all[j], "AIC_GARCH"] = g.aic
    tab_mc.loc[names_all[j], "AIC_GJR"] = n.aic
    tab_mc.loc[names_all[j], "BIC_GARCH"] = g.bic
    tab_mc.loc[names_all[j], "BIC_GJR"] = n.bic
    tab_mc.loc[names_all[j], "dBIC"] = n.bic - g.bic
    tab_mc.loc[names_all[j], "LR"] = LR
    tab_mc.loc[names_all[j], "p_LR"] = stats.chi2.sf(LR, df=1)
    tab_mc.loc[names_all[j], "p_gamma"] = n.pvalues["gamma[1]"]
    tab_mc.loc[names_all[j], "conv_GARCH"] = g.convergence_flag
    tab_mc.loc[names_all[j], "BIC_pref"] = "GJR" if n.bic < g.bic else "GARCH"

print("\n>>> Table 3.4: GARCH(1,1) vs GJR-GARCH(1,1), in-sample")
print(tab_mc.round(4).to_string())
print(f"GJR preferred by BIC on {(tab_mc['BIC_pref'] == 'GJR').sum()} of {n_series} series")

for j in range(n_series):
    if fit_garch[j].convergence_flag != 0:
        print(f"WARNING: GARCH on {names_all[j]} did not converge "
              f"(flag {fit_garch[j].convergence_flag})")

# 3.6 Conditional variance of the representative asset and of PORT
J_REP = int(np.argmin(np.abs(persistence[:n_assets] - np.median(persistence[:n_assets]))))
print(f"\nRepresentative asset: {names_all[J_REP]} (persistence {persistence[J_REP]:.4f}, "
      f"median of the 15 assets {np.median(persistence[:n_assets]):.4f})")

for j in [J_REP, n_series - 1]:
    k = np.argmax(h_in[:, j])
    print(f"Largest conditional variance of {names_all[j]}: {h_in[k, j]:.4f} "
          f"on {pd.Timestamp(dates_R[is_in][k]).date()}")

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
fig.suptitle("GJR-GARCH(1,1) in-sample conditional variance")
for ax, j in zip(axes, [J_REP, n_series - 1]):
    ax.plot(dates_R[is_in], h_in[:, j], linewidth=0.8)
    ax.set_title(names_all[j])
    ax.set_ylabel("Conditional variance (%$^2$)")
axes[1].set_xlabel("Date")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/Fig_3_1_cond_variance.png", dpi=150)
plt.show()


# ===============================================================
# QUESTION 4 - ONE-STEP-AHEAD FORECASTS, VaR CASE 1 & CASE 2
# ===============================================================
alpha = 0.01   # VaR level: 1% left tail of returns

# 4.1 One-step-ahead static variance forecasts, GJR-GARCH Normal
sig_out = np.zeros((T_out, n_series))
mu_hat = np.zeros(n_series)

for j in range(n_series):
    fc = fit_n[j].forecast(horizon=1, start=T_in - 1, reindex=False)
    var_f = fc.variance.iloc[:-1]
    assert len(var_f) == T_out
    assert dates_R[var_f.index[0] + 1] == dates_R[is_out][0]
    sig_out[:, j] = np.sqrt(var_f.to_numpy()[:, 0])
    mu_hat[j] = fit_n[j].params["mu"]

print(f"\nGJR-Normal forecasts: {sig_out.shape[0]} per series, first for "
      f"{pd.Timestamp(dates_R[is_out][0]).date()}, last for {pd.Timestamp(dates_R[is_out][-1]).date()}")

# 4.2 VaR Case 1: conditional Normal
z_alpha = stats.norm.ppf(alpha)
VaR1 = mu_hat + sig_out * z_alpha

# 4.3 Normality of the in-sample standardized residuals Z_in
tab_norm = pd.DataFrame(index=names_all)
for j in range(n_series):
    tab_norm.loc[names_all[j], "skewness"] = stats.skew(Z_in[:, j])
    tab_norm.loc[names_all[j], "exc_kurt"] = stats.kurtosis(Z_in[:, j])
    tab_norm.loc[names_all[j], "JB"] = stats.jarque_bera(Z_in[:, j]).statistic
    tab_norm.loc[names_all[j], "p_JB"] = stats.jarque_bera(Z_in[:, j]).pvalue

print("\n>>> Table 4.1: normality of the GJR-Normal standardized residuals Z_in, in-sample")
print(tab_norm.round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
fig.suptitle("QQ-plot of in-sample standardized residuals vs standard Normal")
for ax, j in zip(axes, [J_REP, n_series - 1]):
    q_emp = np.sort(Z_in[:, j])
    q_th = stats.norm.ppf((np.arange(1, T_in + 1) - 0.5) / T_in)
    ax.scatter(q_th, q_emp, s=6)
    ax.plot(q_th, q_th, color="tab:red", linewidth=0.8)
    ax.set_title(names_all[j])
    ax.set_xlabel("Standard Normal quantiles")
    ax.set_ylabel("Empirical quantiles of Z")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/Fig_4_1_QQ_normal.png", dpi=150)

# 4.4 Alternative density: Student-t (standardized, unit variance)
fit_t = []
for j in range(n_series):
    res = arch_model(RP[:, j], mean="Constant", vol="GARCH", p=1, o=1, q=1,
                     dist="t").fit(last_obs=T_in, cov_type="robust", disp="off")
    assert res.nobs == T_in
    fit_t.append(res)

tab_nt = pd.DataFrame(index=names_all)
for j in range(n_series):
    n, t = fit_n[j], fit_t[j]
    tab_nt.loc[names_all[j], "exc_kurt_Z"] = tab_norm.loc[names_all[j], "exc_kurt"]
    tab_nt.loc[names_all[j], "LL_N"] = n.loglikelihood
    tab_nt.loc[names_all[j], "LL_t"] = t.loglikelihood
    tab_nt.loc[names_all[j], "AIC_N"] = n.aic
    tab_nt.loc[names_all[j], "AIC_t"] = t.aic
    tab_nt.loc[names_all[j], "dAIC"] = t.aic - n.aic
    tab_nt.loc[names_all[j], "nu"] = t.params["nu"]
    tab_nt.loc[names_all[j], "conv_t"] = t.convergence_flag
    tab_nt.loc[names_all[j], "AIC_pref"] = "t" if t.aic < n.aic else "Normal"

print("\n>>> Table 4.2: GJR-GARCH(1,1) Normal vs Student-t, in-sample")
print(tab_nt.round(4).to_string())
print(f"Student-t preferred by AIC on {(tab_nt['AIC_pref'] == 't').sum()} of {n_series} series")

for j in range(n_series):
    if fit_t[j].convergence_flag != 0:
        print(f"WARNING: GJR-t on {names_all[j]} did not converge "
              f"(flag {fit_t[j].convergence_flag})")

# 4.5 Out-of-sample forecasts from the Student-t GJR-GARCH
sig_out_t = np.zeros((T_out, n_series))
mu_hat_t = np.zeros(n_series)
nu_hat = np.zeros(n_series)

for j in range(n_series):
    fc = fit_t[j].forecast(horizon=1, start=T_in - 1, reindex=False)
    var_f = fc.variance.iloc[:-1]
    assert len(var_f) == T_out
    assert dates_R[var_f.index[0] + 1] == dates_R[is_out][0]
    sig_out_t[:, j] = np.sqrt(var_f.to_numpy()[:, 0])
    mu_hat_t[j] = fit_t[j].params["mu"]
    nu_hat[j] = fit_t[j].params["nu"]

# 4.6 VaR Case 2: conditional standardized Student-t
q_t = stats.t.ppf(alpha, nu_hat) * np.sqrt((nu_hat - 2) / nu_hat)
VaR2 = mu_hat_t + sig_out_t * q_t

tab_var = pd.DataFrame(index=names_all)
tab_var["z_Normal"] = z_alpha
tab_var["q_t"] = q_t
tab_var["mean_sig_N"] = sig_out.mean(axis=0)
tab_var["mean_sig_t"] = sig_out_t.mean(axis=0)
tab_var["mean_VaR1"] = VaR1.mean(axis=0)
tab_var["mean_VaR2"] = VaR2.mean(axis=0)
tab_var["mean_VaR2-VaR1"] = (VaR2 - VaR1).mean(axis=0)
print(f"\n>>> Table 4.3: VaR Case 1 (Normal) vs VaR Case 2 (Student-t), alpha = {alpha}, "
      "out-of-sample averages")
print(tab_var.round(4).to_string())
plt.show()


# ===============================================================
# QUESTION 5 - GEV ON BLOCK MAXIMA OF STANDARDIZED LOSSES
# ===============================================================
# 5.1 Losses of the standardized residuals
L = -Z_in   # T_in x 16

# 5.2 Block maxima of the losses
n_block = 21                    # block size: 21 trading days, about one month
m_block = T_in // n_block       # number of complete blocks

M = L[:m_block * n_block, :].reshape(m_block, n_block, n_series).max(axis=1)
print(f"\nBlock maxima: {m_block} blocks of {n_block} days, "
      f"{T_in - m_block * n_block} last in-sample days discarded")

# 5.3 GEV fit to the block maxima (independence)
c_gev = np.zeros(n_series)
xi_gev = np.zeros(n_series)
loc_gev = np.zeros(n_series)
scale_gev = np.zeros(n_series)

for j in range(n_series):
    c_gev[j], loc_gev[j], scale_gev[j] = stats.genextreme.fit(M[:, j])
    xi_gev[j] = -c_gev[j]

# 5.4 Quality of the GEV fit
tab_gev = pd.DataFrame(index=names_all)
tab_gev["xi"] = xi_gev
tab_gev["loc"] = loc_gev
tab_gev["scale"] = scale_gev
for j in range(n_series):
    ks = stats.kstest(M[:, j], "genextreme", args=(c_gev[j], loc_gev[j], scale_gev[j]))
    tab_gev.loc[names_all[j], "KS"] = ks.statistic
    tab_gev.loc[names_all[j], "p_KS"] = ks.pvalue

print(f"\n>>> Table 5.1: GEV fit to block maxima of L = -Z_in (n = {n_block}, m = {m_block}), "
      "xi in MFE convention, KS test")
print(tab_gev.round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
fig.suptitle(f"QQ-plot of block maxima of losses (n = {n_block}) vs fitted GEV")
for ax, j in zip(axes, [J_REP, n_series - 1]):
    q_emp = np.sort(M[:, j])
    q_th = stats.genextreme.ppf((np.arange(1, m_block + 1) - 0.5) / m_block,
                                c_gev[j], loc_gev[j], scale_gev[j])
    ax.scatter(q_th, q_emp, s=10)
    ax.plot(q_th, q_th, color="tab:red", linewidth=0.8)
    ax.set_title(f"{names_all[j]} (xi = {xi_gev[j]:.3f})")
    ax.set_xlabel("Fitted GEV quantiles")
    ax.set_ylabel("Empirical block maxima")
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/Fig_5_1_QQ_GEV.png", dpi=150)

# 5.5 VaR of Z from the GEV, independence
qZ_gev_ind = stats.genextreme.ppf((1 - alpha) ** n_block, c_gev, loc_gev, scale_gev)

# 5.6 Extremal index: blocks estimator
u_ei = 0.95   # threshold = 95% empirical quantile of L

theta_raw = np.zeros(n_series)
theta = np.zeros(n_series)
N_u_ei = np.zeros(n_series, dtype=int)
K_u_ei = np.zeros(n_series, dtype=int)

for j in range(n_series):
    Lb = L[:m_block * n_block, j]
    u = np.quantile(Lb, u_ei)
    N_u_ei[j] = (Lb > u).sum()
    K_u_ei[j] = (M[:, j] > u).sum()
    theta_raw[j] = (np.log(1 - K_u_ei[j] / m_block)
                    / (n_block * np.log(1 - N_u_ei[j] / (m_block * n_block))))
    theta[j] = min(theta_raw[j], 1.0)
    if theta_raw[j] > 1:
        print(f"NOTE: extremal index of {names_all[j]} = {theta_raw[j]:.4f} > 1, capped at 1")

# 5.7 VaR of Z from the GEV, with extremal index
qZ_gev_ei = stats.genextreme.ppf((1 - alpha) ** (n_block * theta), c_gev, loc_gev, scale_gev)

# 5.8 Summary of the GEV-based VaR of Z
tab_q = pd.DataFrame(index=names_all)
tab_q["xi"] = xi_gev
tab_q["N_u"] = N_u_ei
tab_q["K_u"] = K_u_ei
tab_q["theta_raw"] = theta_raw
tab_q["theta"] = theta
tab_q["qZ_gev_ind"] = qZ_gev_ind
tab_q["qZ_gev_ei"] = qZ_gev_ei

print(f"\n>>> Table 5.2: VaR of Z from the GEV (loss quantiles at 1 - alpha = {1 - alpha}), "
      f"extremal index with u = {u_ei:.0%} quantile of L")
print(tab_q.round(4).to_string())
plt.show()


# ===============================================================
# QUESTION 6 - GPD ON PEAKS OVER THRESHOLD OF STANDARDIZED LOSSES
# ===============================================================
# 6.1 Threshold and mean-excess function
u_pot = 0.90   # threshold = 90% empirical quantile of L
u_gpd = np.quantile(L, u_pot, axis=0)

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
fig.suptitle("Mean-excess function of losses L = -Z (in-sample)")
for ax, j in zip(axes, [J_REP, n_series - 1]):
    v_grid = np.sort(L[:, j])
    v_grid = v_grid[(v_grid >= 0)][:-5]
    e_v = np.array([np.mean(L[L[:, j] > v, j] - v) for v in v_grid])
    ax.scatter(v_grid, e_v, s=4)
    ax.axvline(u_gpd[j], color="tab:red", linestyle="--", linewidth=0.8,
               label=f"u = {u_pot:.0%} quantile = {u_gpd[j]:.3f}")
    ax.set_title(names_all[j])
    ax.set_xlabel("Threshold v")
    ax.set_ylabel("Mean excess e(v)")
    ax.legend()
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/Fig_6_1_mean_excess.png", dpi=150)

# 6.2 GPD fit to the excesses over u (POT)
xi_gpd = np.zeros(n_series)
beta_gpd = np.zeros(n_series)
N_u = np.zeros(n_series, dtype=int)

for j in range(n_series):
    exc = L[L[:, j] > u_gpd[j], j] - u_gpd[j]
    N_u[j] = len(exc)
    xi_gpd[j], _, beta_gpd[j] = stats.genpareto.fit(exc, floc=0)

# 6.3 VaR of Z from the GPD (POT quantile)
qZ_gpd = u_gpd + (beta_gpd / xi_gpd) * (((T_in / N_u) * alpha) ** (-xi_gpd) - 1)

# 6.4 Summary of the GPD-based VaR of Z, next to the GEV ones
tab_gpd = pd.DataFrame(index=names_all)
tab_gpd["u"] = u_gpd
tab_gpd["N_u"] = N_u
tab_gpd["xi"] = xi_gpd
tab_gpd["beta"] = beta_gpd
tab_gpd["qZ_gpd"] = qZ_gpd
tab_gpd["qZ_gev_ind"] = qZ_gev_ind
tab_gpd["qZ_gev_ei"] = qZ_gev_ei

print(f"\n>>> Table 6.1: GPD fit to excesses of L = -Z_in over u = {u_pot:.0%} quantile "
      f"(N = {T_in}), VaR of Z at 1 - alpha = {1 - alpha}")
print(tab_gpd.round(4).to_string())
plt.show()


# ===============================================================
# QUESTION 7 - EVT-GARCH VaR FOR THE RETURNS (CASES 3, 4, 5)
# ===============================================================
from scipy.special import xlogy

# 7.1 VaR of the returns with EVT quantiles (estimated once, in-sample) and
#     the Normal GJR-GARCH forecasts. qZ_ are quantiles of the
#     LOSSES -Z, so on the return scale: VaR_t = mu + sigma_t * (-qZ)
VaR3 = mu_hat + sig_out * (-qZ_gev_ind)   # Case 3: GEV, independence
VaR4 = mu_hat + sig_out * (-qZ_gev_ei)    # Case 4: GEV, extremal index
VaR5 = mu_hat + sig_out * (-qZ_gpd)       # Case 5: GPD

# Out-of-sample returns (T_out x 16) and the five VaR sequences (same shape)
R_out = RP[is_out, :]
dates_out = dates_R[is_out]
VaR_cases = {"Case 1 Normal": VaR1, "Case 2 Student-t": VaR2, "Case 3 GEV indep.": VaR3,
             "Case 4 GEV ext. index": VaR4, "Case 5 GPD": VaR5}


# ===============================================================
# QUESTION 8 - BACKTESTING AND COMPARISON OF VaR SEQUENCES
# ===============================================================
# Violation: r_t < VaR_t

tab_viol = pd.DataFrame(index=names_all)

for case, V in VaR_cases.items():
    for j in range(n_series):
        hits = R_out[:, j] < V[:, j]
        tab_viol.loc[names_all[j], case] = hits.sum()

print(f"\n>>> Table 8.1: Number of VaR violations (alpha = {alpha}, "
      f"expected {alpha * T_out:.2f} in {T_out} days)")
print(tab_viol.astype(int).to_string())



rows = {}

for j in [J_REP, n_series - 1]:
    for case, V in VaR_cases.items():
        rows[(names_all[j], case)] = {
            "Mean": V[:, j].mean(),
            "Std.": V[:, j].std(ddof=1),
            "Min": V[:, j].min(),
            "Max": V[:, j].max(),
            "Corr. with Case 1": np.corrcoef(
                V[:, j], VaR1[:, j]
            )[0, 1]
        }

tab_descriptive = pd.DataFrame(rows).T

print("\n>>> Table 8.2: Descriptive statistics of VaR sequences")
print(tab_descriptive.round(4).to_string())


# VIOLATION DATES: Comparison of EVT models across all series
# ---------------------------------------------------------------

evt_cases = [
    case for case in VaR_cases
    if case.startswith(("Case 3", "Case 4", "Case 5"))
]

dates_array = pd.to_datetime(np.array(dates_out))

rows = {}

for j, series in enumerate(names_all):

    violation_dates = {}

    for case in evt_cases:
        V = VaR_cases[case]
        hits = R_out[:, j] < V[:, j]

        violation_dates[case] = set(dates_array[hits])

    # Number of violations for each model
    counts = {
        case: len(violation_dates[case])
        for case in evt_cases
    }

    # Dates common to all three EVT models
    common_dates = set.intersection(
        *[violation_dates[case] for case in evt_cases]
    )

    # Check whether all three models identify exactly
    # the same violation dates
    identical = all(
        violation_dates[case] == violation_dates[evt_cases[0]]
        for case in evt_cases[1:]
    )

    rows[series] = {
        **counts,
        "Common dates (all 3)": len(common_dates),
        "Same violation dates": identical
    }

    # Print dates only when the models disagree
    if not identical:
        print(f"\n>>> Different violation dates: {series}")

        for case in evt_cases:
            print(f"\n{case}:")
            for date in sorted(violation_dates[case]):
                print(date.strftime("%Y-%m-%d"))

# Summary table
tab_evt_dates = pd.DataFrame(rows).T

print("\n>>> Comparison of EVT violation dates across all series")
print(tab_evt_dates.to_string())

print("\n>>> Overall results")

n_identical = tab_evt_dates["Same violation dates"].eq(True).sum()
n_different = len(tab_evt_dates) - n_identical

print(
    "Series with identical violation dates:",
    n_identical, "out of", len(names_all)
)

print(
    "Series with different violation dates:",
    n_different, "out of", len(names_all)
)

#VaR sequences

col = ["tab:blue", "tab:orange", "tab:green",
       "tab:purple", "tab:red"]

fig, axes = plt.subplots(
    2, 2,
    figsize=(16, 9),
    gridspec_kw={"height_ratios": [3, 1.3]}
)

fig.suptitle(f"Out-of-sample returns and VaR at {alpha:.0%}")

for k, j in enumerate([J_REP, n_series - 1]):

    ax = axes[0, k]

    ax.bar(
        dates_out, R_out[:, j],
        color="gray", width=1.0, label="Return"
    )

    for (case, V), c in zip(VaR_cases.items(), col):
        ax.plot(
            dates_out, V[:, j],
            color=c, linewidth=1.0, label=case
        )

    ax.set_title(names_all[j])
    ax.set_ylabel("%")
    ax.legend(ncol=3, fontsize=7)

    ax = axes[1, k]

    ax.bar(
        list(VaR_cases),
        tab_viol.loc[names_all[j]].to_numpy(dtype=float),
        color=col
    )

    ax.axhline(
        alpha * T_out,
        color="black",
        linestyle="--",
        label="Expected"
    )

    ax.set_ylabel("Violations")
    ax.tick_params(axis="x", labelsize=7)
    ax.legend()

fig.tight_layout()
fig.savefig("Fig_8_1_VaR_comparison.png", dpi=150)


#Violation rates across all series

fig, ax = plt.subplots(figsize=(14, 5))

xs = np.arange(n_series)

for i, (case, c) in enumerate(zip(VaR_cases, col)):

    ax.bar(
        xs + (i - 2) * 0.16,
        100 * tab_viol[case].to_numpy(dtype=float) / T_out,
        width=0.16,
        color=c,
        label=case
    )

ax.axhline(
    100 * alpha,
    color="black",
    linestyle="--"
)

ax.set_xticks(xs)
ax.set_xticklabels(names_all, rotation=90)
ax.set_ylabel("Violation rate (%)")
ax.set_title(
    f"Violation rate by series and case "
    f"(dashed = nominal {alpha:.0%})"
)
ax.legend(fontsize=8)

fig.tight_layout()
fig.savefig("Fig_8_2_violation_rates.png", dpi=150)

plt.show()

# ===============================================================
# QUESTION 9 (BONUS) - EXPECTED SHORTFALL
# ===============================================================
# Case 1 (Normal):  ES_t = mu - sigma_t * phi(z_alpha) / alpha
# Case 5 (GPD):     ES_t = mu - sigma_t * ES_Z, with the GPD tail estimator
#                   ES_Z = qZ/(1 - xi) + (beta - xi * u)/(1 - xi)   (xi < 1)
esZ_gpd = np.where(xi_gpd < 1,
                   qZ_gpd / (1 - xi_gpd) + (beta_gpd - xi_gpd * u_gpd) / (1 - xi_gpd), np.nan)
ES1 = mu_hat - sig_out * stats.norm.pdf(z_alpha) / alpha
ES5 = mu_hat - sig_out * esZ_gpd

# Check: on violation days the average realised return should be close to the
# average ES forecast (ratio close to 1)
rows = []
for case, V, ES in [("Case 1 Normal", VaR1, ES1), ("Case 5 GPD", VaR5, ES5)]:
    for j in range(n_series):
        hit = R_out[:, j] < V[:, j]
        rows.append({"Case": case, "Series": names_all[j],
                     "Mean VaR": V[:, j].mean(), "Mean ES": ES[:, j].mean(),
                     "Violations": hit.sum(),
                     "Mean ret. on viol.": R_out[hit, j].mean() if hit.any() else np.nan,
                     "Mean ES on viol.": ES[hit, j].mean() if hit.any() else np.nan,
                     "Ratio": R_out[hit, j].mean() / ES[hit, j].mean() if hit.any() else np.nan})
tab_es = pd.DataFrame(rows).set_index(["Case", "Series"])

# >>> Table 9.1: Expected Shortfall, Case 1 and Case 5
print(f"\n>>> Table 9.1: Expected Shortfall, alpha = {alpha}")
print(tab_es.round(4).to_string())

# >>> Figure 9.1: returns, VaR and ES (representative asset and PORT; Case 1 and Case 5)
fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=True)
fig.suptitle(f"Out-of-sample returns, VaR and Expected Shortfall at {alpha:.0%}")
for i, j in enumerate([J_REP, n_series - 1]):
    for k, (case, V, ES) in enumerate([("Case 1 Normal", VaR1, ES1), ("Case 5 GPD", VaR5, ES5)]):
        ax = axes[i, k]
        ax.bar(dates_out, R_out[:, j], color="gray", width=1.0, label="Return")
        ax.plot(dates_out, V[:, j], color="tab:blue", label="VaR")
        ax.plot(dates_out, ES[:, j], color="tab:red", label="ES")
        hit = R_out[:, j] < V[:, j]
        ax.scatter(dates_out[hit], R_out[hit, j], color="black", marker="x", zorder=3, label="Violation")
        ax.set_title(f"{names_all[j]} - {case}")
        ax.set_ylabel("%")
        ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("Fig_9_1_expected_shortfall.png", dpi=150)

plt.show()

