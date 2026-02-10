"""
QSkill Internship - Task 1 (Slab 1)
Data Analysis using Pandas and Matplotlib
- Load CSV, perform analysis (averages, stats)
- Bar chart, scatter plot, and heatmap visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os

# ─────────────────────────────────────────────
# 1. Generate Sample Dataset (Superstore Sales)
# ─────────────────────────────────────────────
np.random.seed(42)
n = 200

categories    = ["Electronics", "Clothing", "Furniture", "Books", "Sports"]
regions       = ["North", "South", "East", "West"]
months        = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                 "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

data = {
    "Order_ID"   : [f"ORD-{1000+i}" for i in range(n)],
    "Category"   : np.random.choice(categories, n),
    "Region"     : np.random.choice(regions, n),
    "Month"      : np.random.choice(months, n),
    "Sales"      : np.round(np.random.uniform(50, 5000, n), 2),
    "Quantity"   : np.random.randint(1, 20, n),
    "Discount"   : np.round(np.random.uniform(0, 0.5, n), 2),
    "Profit"     : np.round(np.random.uniform(-200, 1000, n), 2),
    "Rating"     : np.round(np.random.uniform(1, 5, n), 1),
}

df = pd.DataFrame(data)

# Save to CSV
csv_path = "sales_data.csv"
df.to_csv(csv_path, index=False)
print(f"[✔] Dataset saved to '{csv_path}'")

# ─────────────────────────────────────────────
# 2. Load CSV & Basic Analysis
# ─────────────────────────────────────────────
df = pd.read_csv(csv_path)

print("\n" + "="*55)
print("         BASIC DATA ANALYSIS REPORT")
print("="*55)

print(f"\n📊 Dataset Shape   : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"📋 Columns         : {list(df.columns)}")

print("\n─── Data Types & Non-Null Counts ───")
print(df.dtypes.to_string())

print("\n─── Summary Statistics ───")
print(df[["Sales", "Quantity", "Discount", "Profit", "Rating"]].describe().round(2).to_string())

print("\n─── Average Sales by Category ───")
avg_sales_cat = df.groupby("Category")["Sales"].mean().round(2).sort_values(ascending=False)
for cat, val in avg_sales_cat.items():
    print(f"  {cat:<15}: ₹{val:>8,.2f}")

print("\n─── Total Profit by Region ───")
profit_region = df.groupby("Region")["Profit"].sum().round(2).sort_values(ascending=False)
for reg, val in profit_region.items():
    sign = "+" if val >= 0 else ""
    print(f"  {reg:<10}: {sign}₹{val:>8,.2f}")

print("\n─── Average Rating per Category ───")
avg_rating = df.groupby("Category")["Rating"].mean().round(2)
for cat, val in avg_rating.items():
    stars = "★" * int(round(val))
    print(f"  {cat:<15}: {val}  {stars}")

print("\n─── Overall Averages ───")
print(f"  Avg Sales    : ₹{df['Sales'].mean():>8,.2f}")
print(f"  Avg Profit   : ₹{df['Profit'].mean():>8,.2f}")
print(f"  Avg Discount : {df['Discount'].mean()*100:.1f}%")
print(f"  Avg Quantity : {df['Quantity'].mean():.1f} units")

# ─────────────────────────────────────────────
# 3. Visualizations
# ─────────────────────────────────────────────
plt.style.use("seaborn-v0_8-whitegrid")
fig = plt.figure(figsize=(18, 14))
fig.suptitle("QSkill Internship – Sales Data Analysis Dashboard",
             fontsize=18, fontweight="bold", y=0.98)

colors_cat = ["#4C72B0","#DD8452","#55A868","#C44E52","#8172B2"]

# ── Plot 1: Bar Chart – Avg Sales by Category ──
ax1 = fig.add_subplot(2, 3, 1)
avg_sales_cat.plot(kind="bar", ax=ax1, color=colors_cat, edgecolor="black", linewidth=0.5)
ax1.set_title("Avg Sales by Category", fontsize=13, fontweight="bold")
ax1.set_xlabel("Category", fontsize=10)
ax1.set_ylabel("Average Sales (₹)", fontsize=10)
ax1.tick_params(axis="x", rotation=30)
for p in ax1.patches:
    ax1.annotate(f"₹{p.get_height():,.0f}",
                 (p.get_x() + p.get_width()/2, p.get_height()),
                 ha="center", va="bottom", fontsize=8, fontweight="bold")

# ── Plot 2: Bar Chart – Total Profit by Region ──
ax2 = fig.add_subplot(2, 3, 2)
colors_r = ["#2ecc71" if v >= 0 else "#e74c3c" for v in profit_region.values]
profit_region.plot(kind="bar", ax=ax2, color=colors_r, edgecolor="black", linewidth=0.5)
ax2.set_title("Total Profit by Region", fontsize=13, fontweight="bold")
ax2.set_xlabel("Region", fontsize=10)
ax2.set_ylabel("Total Profit (₹)", fontsize=10)
ax2.tick_params(axis="x", rotation=0)
ax2.axhline(0, color="black", linewidth=0.8, linestyle="--")
for p in ax2.patches:
    h = p.get_height()
    sign = "+" if h >= 0 else ""
    ax2.annotate(f"{sign}₹{h:,.0f}",
                 (p.get_x() + p.get_width()/2, h),
                 ha="center", va="bottom" if h >= 0 else "top",
                 fontsize=8, fontweight="bold")

# ── Plot 3: Scatter Plot – Sales vs Profit ──
ax3 = fig.add_subplot(2, 3, 3)
cat_colors = {c: colors_cat[i] for i, c in enumerate(categories)}
for cat in categories:
    subset = df[df["Category"] == cat]
    ax3.scatter(subset["Sales"], subset["Profit"],
                label=cat, alpha=0.65, s=50,
                color=cat_colors[cat], edgecolors="none")
# Trend line
z = np.polyfit(df["Sales"], df["Profit"], 1)
p_line = np.poly1d(z)
x_line = np.linspace(df["Sales"].min(), df["Sales"].max(), 100)
ax3.plot(x_line, p_line(x_line), "k--", linewidth=1.5, label="Trend", alpha=0.7)
ax3.set_title("Sales vs Profit (Scatter)", fontsize=13, fontweight="bold")
ax3.set_xlabel("Sales (₹)", fontsize=10)
ax3.set_ylabel("Profit (₹)", fontsize=10)
ax3.legend(fontsize=7, loc="upper left")

# ── Plot 4: Scatter – Discount vs Profit ──
ax4 = fig.add_subplot(2, 3, 4)
sc = ax4.scatter(df["Discount"]*100, df["Profit"],
                 c=df["Sales"], cmap="viridis", alpha=0.6, s=50, edgecolors="none")
cbar = fig.colorbar(sc, ax=ax4, pad=0.02)
cbar.set_label("Sales (₹)", fontsize=9)
ax4.set_title("Discount vs Profit (Color=Sales)", fontsize=13, fontweight="bold")
ax4.set_xlabel("Discount (%)", fontsize=10)
ax4.set_ylabel("Profit (₹)", fontsize=10)

# ── Plot 5: Heatmap – Category × Region Avg Sales ──
ax5 = fig.add_subplot(2, 3, 5)
pivot_sales = df.pivot_table(values="Sales", index="Category",
                             columns="Region", aggfunc="mean").round(0)
sns.heatmap(pivot_sales, ax=ax5, annot=True, fmt=".0f",
            cmap="YlOrRd", linewidths=0.5, linecolor="white",
            cbar_kws={"label": "Avg Sales (₹)"})
ax5.set_title("Heatmap: Avg Sales\n(Category × Region)", fontsize=13, fontweight="bold")
ax5.set_xlabel("Region", fontsize=10)
ax5.set_ylabel("Category", fontsize=10)
ax5.tick_params(axis="x", rotation=0)
ax5.tick_params(axis="y", rotation=0)

# ── Plot 6: Heatmap – Category × Region Avg Profit ──
ax6 = fig.add_subplot(2, 3, 6)
pivot_profit = df.pivot_table(values="Profit", index="Category",
                              columns="Region", aggfunc="mean").round(0)
sns.heatmap(pivot_profit, ax=ax6, annot=True, fmt=".0f",
            cmap="RdYlGn", linewidths=0.5, linecolor="white",
            center=0, cbar_kws={"label": "Avg Profit (₹)"})
ax6.set_title("Heatmap: Avg Profit\n(Category × Region)", fontsize=13, fontweight="bold")
ax6.set_xlabel("Region", fontsize=10)
ax6.set_ylabel("Category", fontsize=10)
ax6.tick_params(axis="x", rotation=0)
ax6.tick_params(axis="y", rotation=0)

plt.tight_layout(rect=[0, 0, 1, 0.96])
out_img = "data_analysis_dashboard.png"
plt.savefig(out_img, dpi=150, bbox_inches="tight")
plt.close()
print(f"\n[✔] Dashboard saved as '{out_img}'")

# ─────────────────────────────────────────────
# 4. Insights Summary
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("            KEY INSIGHTS")
print("="*55)
best_cat     = avg_sales_cat.idxmax()
best_region  = profit_region.idxmax()
worst_region = profit_region.idxmin()
high_disc    = df[df["Discount"] > 0.3]["Profit"].mean()
low_disc     = df[df["Discount"] <= 0.3]["Profit"].mean()

print(f"  ✅ '{best_cat}' has the highest average sales.")
print(f"  ✅ '{best_region}' region generates the most profit.")
print(f"  ⚠️  '{worst_region}' region has the lowest profit.")
print(f"  📉  High discount (>30%) avg profit  : ₹{high_disc:,.2f}")
print(f"  📈  Low discount  (≤30%) avg profit  : ₹{low_disc:,.2f}")
print(f"  💡  Reducing discounts can significantly improve profits.")
print("="*55)
print("\n[✔] Task 1 Complete!")
