"""
Generates sample_sales.csv for Talking Rabbitt.

The data is deliberately shaped so the demo has a story:
  - The EAST region collapses in Q3 (Jul-Sep) — great for "why did sales drop?"
  - The WEST region grows steadily — great for "which region is best?"
  - Electronics is the top category; Furniture is the laggard.

Run once:  python generate_data.py
"""
import csv
import random
from datetime import date, timedelta

random.seed(42)  # reproducible: same CSV every run

REGIONS = ["North", "South", "East", "West"]
CATEGORIES = ["Electronics", "Apparel", "Furniture", "Groceries"]
PRODUCTS = {
    "Electronics": ["Laptop", "Phone", "Headphones"],
    "Apparel": ["Jacket", "Shoes", "T-Shirt"],
    "Furniture": ["Desk", "Chair", "Sofa"],
    "Groceries": ["Coffee", "Snacks", "Beverages"],
}

# Base monthly demand per region (units-ish scale)
REGION_BASE = {"North": 1.0, "South": 0.85, "East": 1.1, "West": 0.9}
CATEGORY_BASE = {"Electronics": 1.4, "Apparel": 1.0, "Furniture": 0.7, "Groceries": 1.1}
UNIT_PRICE = {"Electronics": 620, "Apparel": 85, "Furniture": 240, "Groceries": 28}


def region_month_multiplier(region: str, month: int) -> float:
    """Shape the yearly story per region."""
    # East collapses in Q3 (supply issue narrative)
    if region == "East" and month in (7, 8, 9):
        return 0.45
    # West grows through the year
    if region == "West":
        return 0.8 + month * 0.03
    # Everyone gets a Q4 holiday bump
    if month in (11, 12):
        return 1.25
    return 1.0


rows = []
start = date(2025, 1, 1)
for month in range(1, 13):
    for region in REGIONS:
        for category in CATEGORIES:
            product = random.choice(PRODUCTS[category])
            base = (
                40
                * REGION_BASE[region]
                * CATEGORY_BASE[category]
                * region_month_multiplier(region, month)
            )
            units = max(1, int(base * random.uniform(0.85, 1.15)))
            price = UNIT_PRICE[category] * random.uniform(0.95, 1.05)
            sales = round(units * price, 2)
            cost = round(sales * random.uniform(0.55, 0.72), 2)
            profit = round(sales - cost, 2)
            d = date(2025, month, min(28, random.randint(1, 28)))
            rows.append(
                {
                    "date": d.isoformat(),
                    "month": d.strftime("%b"),
                    "region": region,
                    "category": category,
                    "product": product,
                    "units": units,
                    "sales": sales,
                    "cost": cost,
                    "profit": profit,
                }
            )

rows.sort(key=lambda r: r["date"])

with open("sample_sales.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote sample_sales.csv with {len(rows)} rows")
