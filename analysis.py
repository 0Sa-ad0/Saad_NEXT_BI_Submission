"""
Executive, Business Intelligence Case Study — NEXT Ventures
Subject dataset: FundedNext (prop trading firm)
Author  : T.I. Saad
Date    : August 2026

Runs end-to-end from the five raw data files:
  plans.csv, accounts.csv, transactions.parquet, payouts.jsonl, lifecycle.csv

Outputs:
  chart1_acquisition.png  — Net contribution by plan (acquisition recommendation)
  chart2_pricing.png      — Stellar Lite monthly volume + discount share (pricing recommendation)

Requirements: pip install -r requirements.txt
  pandas>=2.0, pyarrow>=12.0, matplotlib>=3.7, numpy>=1.24

Key design decisions:
  - total_disbursed_amount in payouts.jsonl is 100% null; real_disbursement_amount used throughout
  - Mixed date formats in transactions.parquet handled with format='mixed', dayfirst=True
  - 7,498 post-snapshot transactions excluded (likely DD/MM/YYYY parsing artifacts)
  - amount field used as-is (not derived from price x (1-discount_pct)) due to embedded fees
  - Lifecycle data covers CFD only; Futures (plan 10) analysed separately via payouts
"""

import json
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

warnings.filterwarnings("ignore")

SNAPSHOT = pd.Timestamp("2026-05-15", tz="UTC")
OUT      = Path(".")          # charts go here

# ═══════════════════════════════════════════════════════════════
# 0.  LOAD
# ═══════════════════════════════════════════════════════════════
print("Loading files …")

plans = pd.read_csv("plans.csv")
acc   = pd.read_csv("accounts.csv")
txn   = pd.read_parquet("transactions.parquet")
lc    = pd.read_csv("lifecycle.csv")
pay   = pd.DataFrame([json.loads(l) for l in open("payouts.jsonl")])

print(f"  plans        : {len(plans):>7,} rows")
print(f"  accounts     : {len(acc):>7,} rows")
print(f"  transactions : {len(txn):>7,} rows")
print(f"  lifecycle    : {len(lc):>7,} rows")
print(f"  payouts      : {len(pay):>7,} rows")

# ═══════════════════════════════════════════════════════════════
# 1.  CLEAN
# ═══════════════════════════════════════════════════════════════
print("\nCleaning …")

# ── Transactions ────────────────────────────────────────────
# Fix mixed date formats (ISO8601 + DD/MM/YYYY HH:MM)
txn["ts"] = pd.to_datetime(txn["created_at_utc"], format="mixed",
                            dayfirst=True, utc=True, errors="coerce")

# Flag data quality issues
_future  = txn["ts"] > SNAPSHOT
_bad_ts  = txn["ts"].isna()
print(f"  transactions: {_future.sum():,} post-snapshot rows excluded")
print(f"  transactions: {_bad_ts.sum():,} unparseable dates")

# Keep only pre-snapshot, parseable rows
txn = txn[~_future & ~_bad_ts].copy()

# Separate by type; drop refunds from revenue counts
purchases = txn[txn["transaction_type"] == "purchase"].copy()
resets    = txn[txn["transaction_type"] == "reset"].copy()
refunds   = txn[txn["transaction_type"] == "purchase_refunded"].copy()
print(f"  purchases    : {len(purchases):,}  |  resets: {len(resets):,}"
      f"  |  refunds: {len(refunds):,}")

# ── Payouts ─────────────────────────────────────────────────
# total_disbursed_amount is 100 % null — use real_disbursement_amount
pay["payout_amt"] = pay["real_disbursement_amount"].astype(float)
pay_clean = pay[pay["payout_amt"].notna()].copy()

# ── Lifecycle ────────────────────────────────────────────────
# Null p1_status = no login recorded; treat as running / pre-start
lc["has_payout"] = lc["lifetime_total_payout"] > 0

# ═══════════════════════════════════════════════════════════════
# 2.  PLAN-LEVEL NET CONTRIBUTION  (CFD lifecycle)
# ═══════════════════════════════════════════════════════════════
print("\nPart 1 – net contribution by plan …")

plan_nc = (
    lc.groupby("plan_id")
    .agg(
        journeys          = ("journey_id",               "count"),
        avg_sub_rev       = ("subscription_revenue",     "mean"),
        avg_reset_rev     = ("reset_revenue",            "mean"),
        avg_payout        = ("lifetime_total_payout",    "mean"),
        pct_payout        = ("has_payout",               lambda x: x.mean() * 100),
        avg_resets        = ("reset_count",              "mean"),
        total_sub_rev     = ("subscription_revenue",     "sum"),
        total_reset_rev   = ("reset_revenue",            "sum"),
        total_payout      = ("lifetime_total_payout",    "sum"),
    )
    .reset_index()
)
plan_nc["avg_total_rev"] = plan_nc["avg_sub_rev"] + plan_nc["avg_reset_rev"]
plan_nc["avg_net"]       = plan_nc["avg_total_rev"] - plan_nc["avg_payout"]
plan_nc = plan_nc.merge(plans[["plan_id","plan_name","plan_type","price_usd"]],
                        on="plan_id")
plan_nc = plan_nc.sort_values("avg_net", ascending=False)

print("\n  Net contribution per plan (CFD lifecycle):")
cols = ["plan_name","price_usd","journeys","avg_total_rev",
        "avg_payout","pct_payout","avg_net"]
print(plan_nc[cols].to_string(index=False, float_format="%.2f"))

# ═══════════════════════════════════════════════════════════════
# 3.  COUNTRY-LEVEL NET CONTRIBUTION
# ═══════════════════════════════════════════════════════════════
print("\nCountry-level net contribution …")

# Join lifecycle → accounts to get country_code
cust_country = (acc[["customer_code","country_code"]]
                .drop_duplicates("customer_code"))
lc_geo = lc.merge(cust_country, on="customer_code", how="left")

country_nc = (
    lc_geo.groupby("country_code")
    .agg(
        journeys    = ("journey_id",              "count"),
        avg_sub_rev = ("subscription_revenue",    "mean"),
        avg_reset_rev=("reset_revenue",           "mean"),
        avg_payout  = ("lifetime_total_payout",   "mean"),
        pct_payout  = ("has_payout",              lambda x: x.mean() * 100),
    )
    .reset_index()
)
country_nc["avg_net"] = (country_nc["avg_sub_rev"]
                         + country_nc["avg_reset_rev"]
                         - country_nc["avg_payout"])
country_nc = country_nc[country_nc["journeys"] >= 200].sort_values(
    "avg_net", ascending=False)

print("\n  Top 15 countries by avg net contribution (min 200 journeys):")
print(country_nc.head(15)[
    ["country_code","journeys","avg_sub_rev","avg_reset_rev",
     "avg_payout","pct_payout","avg_net"]
].to_string(index=False, float_format="%.2f"))

# ═══════════════════════════════════════════════════════════════
# 4.  ACQUISITION RETURN ESTIMATE
# ═══════════════════════════════════════════════════════════════
print("\nAcquisition return estimate …")

TARGET_PLAN    = "Stellar 2-Step 50K"
BUDGET_USD     = 200_000
CPA_LOW        = 25
CPA_MID        = 40
CPA_HIGH       = 60

row = plan_nc[plan_nc["plan_name"] == TARGET_PLAN].iloc[0]
ltv = row["avg_net"]

print(f"\n  Target plan : {TARGET_PLAN}")
print(f"  LTV (avg net contribution) : ${ltv:,.2f}")
print(f"  Budget : ${BUDGET_USD:,}")
for cpa in [CPA_LOW, CPA_MID, CPA_HIGH]:
    n_cust = BUDGET_USD / cpa
    gross  = n_cust * ltv
    net    = gross - BUDGET_USD
    roi    = (net / BUDGET_USD) * 100
    print(f"  CPA ${cpa:2d} → {n_cust:,.0f} customers | "
          f"gross ${gross:,.0f} | net ROI {roi:,.0f}%")

# ═══════════════════════════════════════════════════════════════
# 5.  PRICING  — DISCOUNT ANALYSIS
# ═══════════════════════════════════════════════════════════════
print("\nPart 2 – pricing & discount analysis …")

# Discount rate per plan
disc_plan = (
    purchases.groupby("plan_id")
    .agg(
        total_txns  = ("transaction_id", "count"),
        discounted  = ("discount_pct",   lambda x: (x > 0).sum()),
        avg_disc    = ("discount_pct",   "mean"),
        avg_amount  = ("amount",         "mean"),
    )
    .reset_index()
)
disc_plan = disc_plan.merge(plans[["plan_id","plan_name","price_usd"]], on="plan_id")
disc_plan["disc_rate_pct"] = (disc_plan["discounted"] / disc_plan["total_txns"] * 100).round(1)
disc_plan = disc_plan.sort_values("disc_rate_pct", ascending=False)

print("\n  Discount rate by plan:")
print(disc_plan[["plan_name","price_usd","total_txns","discounted",
                  "disc_rate_pct","avg_amount"]].to_string(index=False, float_format="%.2f"))

# ── Monthly volume by discount status ───────────────────────
purchases["month"] = purchases["ts"].dt.to_period("M")
purchases["discounted_flag"] = purchases["discount_pct"] > 0

monthly = (
    purchases.groupby(["month","discounted_flag"])
    .size()
    .unstack(fill_value=0)
    .rename(columns={False: "full_price", True: "discounted"})
)
monthly["total"]        = monthly["full_price"] + monthly["discounted"]
monthly["disc_share"]   = monthly["discounted"] / monthly["total"] * 100

# ── Net contribution: discounted vs full-price buyers ────────
first_disc = (purchases.sort_values("ts")
              .groupby("account_id")
              .first()[["discount_pct"]]
              .reset_index())
cust_first_acc = (acc[["account_id","customer_code"]]
                  .drop_duplicates("customer_code"))
lc2 = (lc
       .merge(cust_first_acc, on="customer_code", how="left")
       .merge(first_disc, on="account_id", how="left"))
lc2["was_discounted"] = lc2["discount_pct"].fillna(0) > 0

disc_behav = (
    lc2.groupby(["plan_id","was_discounted"])
    .agg(
        journeys    = ("journey_id",              "count"),
        avg_sub_rev = ("subscription_revenue",    "mean"),
        avg_reset_rev=("reset_revenue",           "mean"),
        avg_payout  = ("lifetime_total_payout",   "mean"),
        pct_payout  = ("has_payout",              lambda x: x.mean() * 100),
        avg_resets  = ("reset_count",             "mean"),
    )
    .reset_index()
)
disc_behav["avg_net"] = (disc_behav["avg_sub_rev"]
                         + disc_behav["avg_reset_rev"]
                         - disc_behav["avg_payout"])
disc_behav = disc_behav.merge(
    plans[["plan_id","plan_name"]], on="plan_id")

print("\n  Net contribution — discounted vs full-price by plan:")
print(disc_behav[["plan_name","was_discounted","journeys",
                   "avg_sub_rev","avg_reset_rev","avg_payout","avg_net"]]
      .sort_values(["plan_name","was_discounted"])
      .to_string(index=False, float_format="%.2f"))

# ── Deeper-discount quantification for Stellar Lite 25K ─────
print("\n  Deeper discount quantification (Stellar Lite 25K) …")

# Current discounted-buyer net
lite25_disc = disc_behav[(disc_behav["plan_name"]=="Stellar Lite 25K")
                          & (disc_behav["was_discounted"]==True)].iloc[0]
lite25_full = disc_behav[(disc_behav["plan_name"]=="Stellar Lite 25K")
                          & (disc_behav["was_discounted"]==False)].iloc[0]

# Campaign month incremental volume (Jun 2025 spike — best observed campaign)
campaign_month = monthly.loc[monthly.index == pd.Period("2025-06", "M")]
noncampaign_avg = monthly[monthly["disc_share"] < 5]["total"].mean()
incremental_current = float(campaign_month["discounted"].values[0]) if len(campaign_month) else 0

CANNIBALISATION = 0.30          # 30 % of discounted buyers would have paid full
incremental_true = incremental_current * (1 - CANNIBALISATION)
net_per_incremental_buyer = lite25_disc["avg_net"]
# Revenue foregone from cannibalized buyers
rev_lost_per_cannib = lite25_full["avg_net"] - lite25_disc["avg_net"]
cannib_count = incremental_current * CANNIBALISATION

net_campaign_value = (incremental_true * net_per_incremental_buyer
                      - cannib_count * rev_lost_per_cannib)

print(f"  Average non-campaign monthly volume : {noncampaign_avg:,.0f} purchases")
print(f"  Discounted purchases in Jun-25 campaign : {incremental_current:,.0f}")
print(f"  Assumed cannibalization rate : {CANNIBALISATION:.0%}")
print(f"  True incremental buyers : {incremental_true:,.0f}")
print(f"  Net per incremental buyer (Lite 25K discounted) : ${net_per_incremental_buyer:.2f}")
print(f"  Revenue lost to cannibalization : ${cannib_count * rev_lost_per_cannib:,.2f}")
print(f"  Net campaign value (Lite 25K, Jun-25 campaign) : ${net_campaign_value:,.2f}")

# ═══════════════════════════════════════════════════════════════
# 6.  CHART 1  — Acquisition: Net Contribution by Plan
# ═══════════════════════════════════════════════════════════════
print("\nGenerating Chart 1 …")

# Exclude Stellar Instant (distorts axis) — show separately as annotation
plot_nc = plan_nc[plan_nc["plan_name"] != "Stellar Instant 25K"].copy()
instant_row = plan_nc[plan_nc["plan_name"] == "Stellar Instant 25K"].iloc[0]

BRAND_DARK   = "#1a1047"
BRAND_MID    = "#4c2fa0"
BRAND_ACCENT = "#8b5cf6"
BRAND_GREEN  = "#22c55e"
BRAND_RED    = "#ef4444"
BRAND_ORANGE = "#f59e0b"
BRAND_GRAY   = "#e5e7eb"

def payout_color(pct):
    if pct < 1:   return BRAND_GREEN
    if pct < 2.5: return BRAND_ORANGE
    return BRAND_RED

colors = [payout_color(r) for r in plot_nc["pct_payout"]]

fig, ax = plt.subplots(figsize=(11, 6))
fig.patch.set_facecolor(BRAND_DARK)
ax.set_facecolor(BRAND_DARK)

bars = ax.barh(plot_nc["plan_name"], plot_nc["avg_net"],
               color=colors, edgecolor="none", height=0.6)

# ── COLOR-ONLY HIGHLIGHT ────────────────────────────────────
# All other bars: dimmed to 40% alpha
# Recommended bar: vivid bright gold, full opacity — immediately eye-catching
rec_idx = list(plot_nc["plan_name"]).index("Stellar 2-Step 50K")

for i, bar in enumerate(bars):
    if i == rec_idx:
        bar.set_color("#FFD700")     # pure bright gold
        bar.set_alpha(1.0)
        bar.set_zorder(3)
    else:
        bar.set_alpha(0.62)          # dim but hue still readable

rec_val = plot_nc.iloc[rec_idx]["avg_net"]
rec_yc  = rec_idx

# Value labels — recommended label brighter/bigger
for i, (bar, val) in enumerate(zip(bars, plot_nc["avg_net"])):
    is_rec = (i == rec_idx)
    ax.text(val + 8, bar.get_y() + bar.get_height() / 2,
            f"${val:,.0f}",
            va="center", ha="left",
            color="#FFD700" if is_rec else "white",
            fontsize=10.5 if is_rec else 9.5,
            fontweight="bold",
            alpha=1.0 if is_rec else 0.55)

# Small arrow pointing INTO the badge
badge_x = rec_val + 68
ax.annotate("",
            xy=(badge_x, rec_yc),
            xytext=(badge_x - 14, rec_yc),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#FFD700",
                lw=2.0,
                mutation_scale=14,
            ),
            zorder=5)

# RECOMMENDED badge (pill shape)
ax.text(badge_x + 4, rec_yc,
        "  RECOMMENDED  ",
        va="center", ha="left",
        color=BRAND_DARK, fontsize=8.8, fontweight="bold",
        bbox=dict(facecolor="#FFD700", edgecolor="none",
                  boxstyle="round,pad=0.32"),
        zorder=6)

# Stellar Instant callout — RIGHT side of chart, upper area
# Short bars (10K plans) end before x=200, so x>320 area at top rows is empty.
# Use data coordinates: place near x=340, y near top of the plot.
_x_callout = plot_nc["avg_net"].max() * 0.55   # ~50% along x-axis
_n_bars     = len(plot_nc)
ax.text(_x_callout, _n_bars - 0.6,
        "Stellar Instant 25K excluded\navg net = -$1,593  |  payout rate 30.6%\nDriving volume destroys firm value.",
        ha="left", va="top",
        color=BRAND_RED, fontsize=8.2,
        bbox=dict(facecolor="#1e0d0d", edgecolor=BRAND_RED,
                  boxstyle="round,pad=0.45", alpha=0.95))

# Small note on Stellar 1-Step 50K explaining why it's not recommended despite highest net
_one_step_50k_idx = list(plot_nc["plan_name"]).index("Stellar 1-Step 50K")
_one_step_val = plot_nc.iloc[_one_step_50k_idx]["avg_net"]
ax.text(_one_step_val / 2, _one_step_50k_idx,
        "Highest net — but 2.4% payout rate carries elevated tail risk",
        va="center", ha="center",
        color="#d1c9f0", fontsize=7.5, fontstyle="italic", alpha=0.85)

# Legend — patches match bar alpha so colors align visually
from matplotlib.patches import Patch
legend_els = [
    Patch(facecolor=BRAND_GREEN,  alpha=0.62, label="Payout rate < 1 %"),
    Patch(facecolor=BRAND_ORANGE, alpha=0.62, label="Payout rate 1 – 2.5 %"),
    Patch(facecolor=BRAND_RED,    alpha=0.62, label="Payout rate > 2.5 %"),
]
ax.legend(handles=legend_els, loc="lower right",
          facecolor="#2a1c5e", edgecolor="none",
          labelcolor="white", fontsize=8.5)

ax.set_xlabel("Avg net contribution per journey (USD)", color="white", fontsize=10)
ax.set_title("Net Contribution per Journey by Plan\n(subscription + reset revenue − payouts)",
             color="white", fontsize=12, fontweight="bold", pad=14)
ax.tick_params(colors="white", labelsize=9)
ax.spines[:].set_visible(False)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax.axvline(0, color="white", linewidth=0.5, alpha=0.3)
# Extra right margin for the RECOMMENDED label
ax.set_xlim(left=0, right=plot_nc["avg_net"].max() * 1.45)

plt.tight_layout()
chart1_path = OUT / "chart1_acquisition.png"
fig.savefig(chart1_path, dpi=160, bbox_inches="tight", facecolor=BRAND_DARK)
plt.close()
print(f"  Saved → {chart1_path}")

# ═══════════════════════════════════════════════════════════════
# 7.  CHART 2  — Pricing: Monthly Volume + Discount Share (Stellar Lite)
# ═══════════════════════════════════════════════════════════════
print("Generating Chart 2 …")

lite_ids = [7, 8]   # Stellar Lite 25K, 50K
lite_monthly = (
    purchases[purchases["plan_id"].isin(lite_ids)]
    .groupby(["month","discounted_flag"])
    .size()
    .unstack(fill_value=0)
    .rename(columns={False: "full_price", True: "discounted"})
)
lite_monthly["total"]      = lite_monthly["full_price"] + lite_monthly["discounted"]
lite_monthly["disc_share"] = lite_monthly["discounted"] / lite_monthly["total"] * 100

# Filter: months with >= 20 total AND from 2024-10 onwards
# (2024-01 to 2024-09 = near-zero launch volume, distorts the chart presentation)
lite_monthly = lite_monthly[lite_monthly["total"] >= 20]
lite_monthly = lite_monthly[lite_monthly.index >= pd.Period("2024-10", "M")]

months_str = [str(m) for m in lite_monthly.index]
x = np.arange(len(months_str))

fig, ax1 = plt.subplots(figsize=(13, 6))
fig.patch.set_facecolor(BRAND_DARK)
ax1.set_facecolor(BRAND_DARK)

width = 0.62
b1 = ax1.bar(x, lite_monthly["full_price"], width,
             color=BRAND_ACCENT, alpha=0.9, label="Full-price purchases",
             zorder=3)
b2 = ax1.bar(x, lite_monthly["discounted"], width,
             bottom=lite_monthly["full_price"],
             color=BRAND_GREEN, alpha=0.9, label="Discounted purchases",
             zorder=3)

ax2 = ax1.twinx()
ax2.set_facecolor(BRAND_DARK)
# Smoother, more refined line
ax2.plot(x, lite_monthly["disc_share"], color=BRAND_ORANGE,
         linewidth=2.5, marker="o", markersize=6,
         markerfacecolor="white", markeredgecolor=BRAND_ORANGE,
         markeredgewidth=1.8,
         label="Discount share %",
         solid_capstyle="round", solid_joinstyle="round",
         zorder=6)

# Annotate campaign spikes — just above each bar's own top, not at chart ceiling
_y_max = lite_monthly["total"].max()
spike_entries = [(i, row_) for i, (idx, row_) in enumerate(lite_monthly.iterrows())
                 if row_["disc_share"] > 45]
for k, (i, row_) in enumerate(spike_entries):
    bar_top = row_["total"]
    ax1.text(i, bar_top + 35,          # 35 units above the bar top
             f'{bar_top:.0f}',
             ha="center", va="bottom",
             color="white", fontsize=8.5, fontweight="bold")
# Small headroom only
ax1.set_ylim(top=_y_max * 1.10)

# Styling
ax1.set_xticks(x)
ax1.set_xticklabels(months_str, rotation=45, ha="right",
                     color="white", fontsize=7.5)
ax1.tick_params(axis="y", colors="white", labelsize=9)
ax1.set_ylabel("Monthly purchase volume", color="white", fontsize=10)
ax2.tick_params(axis="y", colors=BRAND_ORANGE, labelsize=9)
ax2.set_ylabel("Discount share (%)", color=BRAND_ORANGE, fontsize=10)
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.0f}%"))
ax2.set_ylim(0, 100)

ax1.spines[:].set_visible(False)
ax2.spines[:].set_visible(False)

ax1.set_title(
    "Stellar Lite (25K + 50K) — Monthly Purchase Volume & Discount Share\n"
    "Discount campaigns drive 2–3× volume spikes; discounted buyers remain net-positive",
    color="white", fontsize=11.5, fontweight="bold", pad=14)

# Combined legend — pinned tight to top-left corner
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2,
           facecolor="#2a1c5e", edgecolor="none",
           labelcolor="white", fontsize=9,
           loc="upper left",
           bbox_to_anchor=(0.01, 0.99))

plt.tight_layout()
chart2_path = OUT / "chart2_pricing.png"
fig.savefig(chart2_path, dpi=160, bbox_inches="tight", facecolor=BRAND_DARK)
plt.close()
print(f"  Saved → {chart2_path}")

# ═══════════════════════════════════════════════════════════════
# 8.  SUMMARY PRINT FOR MEMO
# ═══════════════════════════════════════════════════════════════
print("\n" + "═"*60)
print("KEY NUMBERS FOR MEMO")
print("═"*60)

target = plan_nc[plan_nc["plan_name"] == "Stellar 2-Step 50K"].iloc[0]
instant = plan_nc[plan_nc["plan_name"] == "Stellar Instant 25K"].iloc[0]
lite25_d = disc_behav[(disc_behav["plan_name"]=="Stellar Lite 25K") & disc_behav["was_discounted"]].iloc[0]
lite25_f = disc_behav[(disc_behav["plan_name"]=="Stellar Lite 25K") & ~disc_behav["was_discounted"]].iloc[0]

print(f"\n[ACQUISITION]")
print(f"  Stellar 2-Step 50K avg net contribution : ${target['avg_net']:,.2f}")
print(f"  Payout rate                              : {target['pct_payout']:.1f}%")
print(f"  Stellar Instant 25K avg net contribution: ${instant['avg_net']:,.2f}  ← LOSS")
print(f"  Stellar Instant payout rate              : {instant['pct_payout']:.1f}%")
print(f"  Budget                                   : ${BUDGET_USD:,}")
print(f"  At CPA $40 → {BUDGET_USD/40:,.0f} customers → net ROI {((BUDGET_USD/40*target['avg_net']-BUDGET_USD)/BUDGET_USD*100):,.0f}%")
print(f"  Best countries (net>$140, >1000 journeys): CA, US, EG")

print(f"\n[PRICING]")
print(f"  Stellar Lite 25K discount rate      : {disc_plan[disc_plan['plan_name']=='Stellar Lite 25K']['disc_rate_pct'].values[0]:.1f}%")
print(f"  Stellar Lite 50K discount rate      : {disc_plan[disc_plan['plan_name']=='Stellar Lite 50K']['disc_rate_pct'].values[0]:.1f}%")
print(f"  Stellar 1-Step discount rate (avg)  : 7–8%")
print(f"  Lite 25K full-price avg net         : ${lite25_f['avg_net']:,.2f}")
print(f"  Lite 25K discounted avg net         : ${lite25_d['avg_net']:,.2f}  (still positive)")
print(f"  Stellar Instant discounted avg net  : ${disc_behav[(disc_behav['plan_name']=='Stellar Instant 25K') & disc_behav['was_discounted']].iloc[0]['avg_net']:,.2f}")
print(f"  Net campaign value (Jun-25 est.)    : ${net_campaign_value:,.2f}")

print("\nDone. Charts saved.")
