import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv("task1.csv")


print("First five records:")
print(df.head())


print("Last five records:")
print(df.tail())


print("Dataset shape:", df.shape)


print(df.info())


print("Missing values:")
print(df.isnull().sum())


print("Duplicate rows:", df.duplicated().sum())
print("Duplicate order IDs:")
print(df[df.duplicated("order_id", keep=False)])


print("Courier names:")
print(df["courier"].unique())


print("Order statuses:")
print(df["order_status"].unique())


print("Payment statuses:")
print(df["payment_status"].unique())


df_clean = df.copy()
df_clean.columns = df_clean.columns.str.strip()

date_columns = [
    "order_date",
    "shipped_at",
    "delivered_at",
    "updated_at"
]

for col in date_columns:
    df_clean[col] = pd.to_datetime(
        df_clean[col],
        format="mixed",
        dayfirst=True,
        errors="coerce"
    )

df_clean["promised_days"] = pd.to_numeric(
    df_clean["promised_days"],
    errors="coerce"
)

df_clean["courier"] = (
    df_clean["courier"]
    .str.strip()
    .str.replace(r"\s+", "", regex=True)
    .str.lower()
)

courier_mapping = {
    "shipquick": "ShipQuick",
    "fastbee": "FastBee",
    "bluedart": "Blue Dart"
}

df_clean["courier"] = df_clean["courier"].map(courier_mapping)


df_clean["order_status"] = (
    df_clean["order_status"].str.strip().str.lower()
)

df_clean["is_test_order"] = (
    df_clean["is_test_order"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"yes": True, "no": False})
)


print(df_clean.head(10))
df_clean = df_clean.sort_values("updated_at")

df_clean = df_clean.drop_duplicates(
    subset="order_id",
    keep="last"
)


print("Remaining duplicate orders:")
print(df_clean["order_id"].duplicated().sum())
print(df_clean)

#Calculate actual transit days
df_clean["actual_transit_days"] = (
    df_clean["delivered_at"] -
    df_clean["shipped_at"]
).dt.days

# Filter eligible orders
may_orders = df_clean[
    (df_clean["delivered_at"] >= "2026-05-01") &
    (df_clean["delivered_at"] < "2026-06-01") &
    (df_clean["is_test_order"] == False) &
    (df_clean["order_status"] == "delivered") &
    (df_clean["shipped_at"].notna()) &
    (df_clean["delivered_at"].notna()) &
    (df_clean["courier"].notna()) &
    (df_clean["promised_days"].notna()) &
    (df_clean["promised_days"] >= 0) &
    (df_clean["actual_transit_days"] >= 0)
].copy()
print(may_orders)
print("Eligible orders:", len(may_orders))


may_orders["delivery_status"] = np.where(
    may_orders["actual_transit_days"] <=
    may_orders["promised_days"],
    "On Time",
    "Late"
)

# Display delivery details
print(
    may_orders[
        [
            "order_id",
            "courier",
            "actual_transit_days",
            "promised_days",
            "delivery_status"
        ]
    ]
)

summary = may_orders.groupby("courier").agg(
    eligible_orders=("order_id", "count"),

    on_time_orders=("delivery_status",
                    lambda x: (x == "On Time").sum())
).reset_index()

summary["on_time_rate"] = (
    summary["on_time_orders"] /
    summary["eligible_orders"]
)

summary = summary.sort_values(
    "on_time_rate",
    ascending=False
)
print(summary)

#On-time delivery rate by courier
plt.figure(figsize=(9, 5))

sns.barplot(
    data=summary,
    x="courier",
    y="on_time_rate"
)

plt.title("On-Time Delivery Rate by Courier")
plt.xlabel("Courier")
plt.ylabel("On-Time Delivery Rate")

plt.ylim(0, 1.5)


for i, value in enumerate(summary["on_time_rate"]):
    plt.text(
        i,
        value + 0.02,
        f"{value:.1%}",
        ha="center"
    )

plt.tight_layout()
plt.savefig("chart1_on_time_rate.png", dpi=300)
plt.show()


#On-time vs Late deliveries

delivery_counts = pd.crosstab(
    may_orders["courier"],
    may_orders["delivery_status"]
)

# Create stacked bar chart
delivery_counts.plot(
    kind="bar",
    stacked=True,
    figsize=(9, 5)
)

plt.title("On-Time vs Late Orders by Courier")
plt.xlabel("Courier")
plt.ylabel("Number of Orders")

plt.legend(title="Delivery Status")
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig("chart2_delivery_comparison.png", dpi=300)
plt.show()



# Save courier summary
summary.to_csv(
    "courier_delivery_summary.csv",
    index=False
)

# Save cleaned eligible dataset
may_orders.to_csv(
    "cleaned_may_delivery_orders.csv",
    index=False
)

print("Analysis completed successfully!")