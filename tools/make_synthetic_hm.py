"""Generate a small synthetic dataset with the exact H&M Kaggle schema.

Used only to test the notebooks end to end. The numbers it produces mean nothing about real H&M performance.
"""
import sys, os, hashlib
import numpy as np
import pandas as pd

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(7)

N_CUST, N_ART, N_CLUSTER = 20_000, 3_000, 15
start, end = pd.Timestamp("2018-09-20"), pd.Timestamp("2020-09-22")
days = pd.date_range(start, end, freq="D")

cid = [hashlib.sha256(f"c{i}".encode()).hexdigest() for i in range(N_CUST)]
age = rng.integers(16, 80, N_CUST).astype(float)
age[rng.random(N_CUST) < 0.012] = np.nan
fn = np.where(rng.random(N_CUST) < 0.35, 1.0, np.nan)
active = np.where(rng.random(N_CUST) < 0.34, 1.0, np.nan)
club = rng.choice(["ACTIVE", "PRE-CREATE", "LEFT CLUB", None], N_CUST, p=[0.92, 0.07, 0.006, 0.004])
news = rng.choice(["NONE", "Regularly", "Monthly", "None", None], N_CUST, p=[0.63, 0.35, 0.007, 0.002, 0.011])
postal = [hashlib.sha256(f"p{i % 5000}".encode()).hexdigest() for i in range(N_CUST)]
pd.DataFrame({"customer_id": cid, "FN": fn, "Active": active, "club_member_status": club,
              "fashion_news_frequency": news, "age": age, "postal_code": postal}).to_csv(f"{out}/customers.csv", index=False)

art_id = (np.arange(N_ART) * 37 + 108_775_015).astype(np.int64)
cluster = rng.integers(0, N_CLUSTER, N_ART)
launch = rng.integers(-60, len(days) - 3, N_ART)
life = rng.integers(40, 220, N_ART)
appeal = rng.lognormal(0, 1.0, N_ART)
ptypes = np.array(["Trousers", "Dress", "Sweater", "T-shirt", "Jacket", "Skirt", "Shorts", "Blouse", "Socks", "Bra"])
ptype = ptypes[cluster % len(ptypes)]
base_price = rng.uniform(0.005, 0.08, N_ART)
desc = np.array([f"{p.lower()} in soft fabric with a relaxed fit" for p in ptype], dtype=object)
desc[rng.random(N_ART) < 0.004] = None
pd.DataFrame({
    "article_id": art_id, "product_code": art_id // 1000, "prod_name": [f"Item {i}" for i in range(N_ART)],
    "product_type_no": cluster % len(ptypes), "product_type_name": ptype,
    "product_group_name": "Garment Upper body", "colour_group_name": rng.choice(["Black", "White", "Blue", "Red"], N_ART),
    "department_name": rng.choice(["Ladieswear", "Menswear", "Divided", "Sport"], N_ART),
    "index_group_name": "Ladieswear", "section_name": "Womens Everyday Collection", "garment_group_name": "Jersey Basic",
    "detail_desc": desc,
}).to_csv(f"{out}/articles.csv", index=False)

pref = rng.dirichlet(np.ones(N_CLUSTER) * 0.3, N_CUST)
rate = rng.lognormal(-4.2, 1.0, N_CUST).clip(0, 0.2)
online = rng.random(N_CUST) < 0.7
history = [[] for _ in range(N_CUST)]
rows = []
for d, day in enumerate(days):
    season = 1 + 0.4 * np.sin(2 * np.pi * d / 365)
    alive = (launch <= d) & (d < launch + life)
    w = appeal * alive * np.exp(-np.clip(d - launch, 0, None) / 60.0)
    shoppers = np.flatnonzero(rng.random(N_CUST) < rate * season)
    if w.sum() == 0 or len(shoppers) == 0:
        continue
    for c in shoppers:
        bought = []
        for _ in range(1 + rng.poisson(1.5)):
            if history[c] and rng.random() < 0.12:
                a = history[c][rng.integers(len(history[c]))]
                if not alive[a]:
                    continue
            else:
                k = rng.choice(N_CLUSTER, p=pref[c])
                wc = w * (cluster == k)
                if wc.sum() == 0:
                    continue
                a = rng.choice(N_ART, p=wc / wc.sum())
            bought.append(a)
        for a in bought:
            for _ in range(2 if rng.random() < 0.05 else 1):
                rows.append((day.strftime("%Y-%m-%d"), c, art_id[a], round(base_price[a] * rng.uniform(0.6, 1.0), 6),
                             2 if online[c] else 1))
            history[c].append(a)
tx = pd.DataFrame(rows, columns=["t_dat", "cidx", "article_id", "price", "sales_channel_id"])
tx["customer_id"] = np.array(cid)[tx.pop("cidx").to_numpy()]
tx[["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]].to_csv(f"{out}/transactions_train.csv", index=False)
print(f"transactions: {len(tx):,}  customers: {N_CUST:,}  articles: {N_ART:,}")
