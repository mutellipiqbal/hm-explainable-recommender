# %% [markdown]
# # Week 3: Baseline Recommenders for E-Commerce (H&M)
#
# **Yikebali Mutalipu** · MSAI-699-B01 Capstone · University of the Cumberlands
#
# This notebook builds and scores the baseline layer of an explainable two-stage hybrid
# recommender. Every later model (Week 4 ranker, two-tower retriever) must beat these numbers.
#
# **Task.** For each customer, recommend 12 products they are likely to buy in the next 7 days.
#
# **Baselines (six), each fitted on two training windows (all history vs. the last 12 weeks):**
#
# | # | Baseline | Idea |
# |---|---|---|
# | 1 | Popularity | Most-bought items in the window |
# | 2 | Decayed popularity | Recent purchases count more (7-day half-life) |
# | 3 | Buy again | The customer's own past items, most recent first |
# | 4 | Bought together | Items co-purchased in the same basket as the customer's recent items |
# | 5 | ALS matrix factorization | Implicit-feedback collaborative filtering (Hu et al., 2008) |
# | 6 | Rules blend | Buy again, then bought together, then decayed popularity |
#
# **Evaluation.** Four rolling validation weeks (Aug 19 to Sep 15, 2020), each predicted from data
# strictly before it. The final week (Sep 16 to 22) is held out and not used here.
# Metrics: MAP@12 (the competition metric), Precision@12, Recall@12, NDCG@12, a spend-weighted hit
# rate, catalog coverage, the repeat-versus-new split of hits, and MAP@12 by customer-history segment.
#
# **How to run on Kaggle.** Open a new notebook from the
# [competition page](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations),
# upload this file (File → Import Notebook), and make sure the competition data is attached
# (right panel → Input → + Add Input → Competitions → H&M). Turn **Internet on** (Settings) so
# `implicit` can install, and choose **Run All**. The notebook finds the data wherever Kaggle mounts it. Outputs land in `/kaggle/working/results_week3/`. Expected run time is roughly
# 20–40 minutes on the free CPU tier.

# %%
# --- Setup -----------------------------------------------------------------------------------
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # implicit's ALS is slow with threaded BLAS
os.environ.setdefault("MKL_NUM_THREADS", "1")

import importlib.util, subprocess, sys
for pkg in ("polars", "implicit"):
    if importlib.util.find_spec(pkg) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)

import json, math, platform, time
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import implicit
    from implicit.als import AlternatingLeastSquares
    HAS_IMPLICIT = True
except ImportError:                                   # ALS is skipped, everything else still runs
    HAS_IMPLICIT = False

print("polars", pl.__version__, "| implicit", implicit.__version__ if HAS_IMPLICIT else "missing",
      "| python", platform.python_version())

# %%
# --- Configuration ---------------------------------------------------------------------------
def find_data_dir() -> Path:
    """Locate the folder holding the three H&M CSVs, wherever Kaggle mounted it."""
    if os.environ.get("HM_DATA_DIR"):
        return Path(os.environ["HM_DATA_DIR"])
    for root in (Path("/kaggle/input"), Path("data"), Path(".")):
        if root.exists():
            hits = sorted(root.rglob("transactions_train.csv"))
            if hits:
                return hits[0].parent
    mounted = [str(p) for p in Path("/kaggle/input").glob("*/*")] if Path("/kaggle/input").exists() else []
    raise FileNotFoundError(
        "H&M data not found. In Kaggle: right panel -> Input -> + Add Input -> Competitions -> "
        "'H&M Personalized Fashion Recommendations' -> Add (accept the competition rules first if asked), "
        "then rerun. Currently mounted under /kaggle/input: " + (", ".join(mounted) or "nothing"))


DATA_DIR = find_data_dir()
ON_KAGGLE = str(DATA_DIR).startswith("/kaggle/")
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
OUT_DIR = Path(os.environ.get("HM_OUT_DIR", WORK_DIR / "results_week3"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

K = 12                                   # list length scored by MAP@12
TEST_WEEK_START = date(2020, 9, 16)      # week 0 = Sep 16-22, 2020 (held out, never scored here)
VAL_WEEKS = [-4, -3, -2, -1]             # Aug 19-25, Aug 26-Sep 1, Sep 2-8, Sep 9-15
WINDOWS = {"all history": None, "12 weeks": 12}   # training windows compared for every baseline
ACTIVE_WEEKS = 4                         # recommend only items sold in the 4 weeks before the cutoff
FILL_WEEKS = 4                           # window for the decayed-popularity fill list
HALF_LIFE_DAYS = 7                       # decay for "decayed popularity"
MAX_BASKET = 30                          # ignore baskets bigger than this when counting co-purchases
SEED_ITEMS = 10                          # most recent distinct items used as co-purchase seeds
ALS_PARAMS = dict(factors=64, regularization=0.01, iterations=15, random_state=42)
ALS_ALPHA = 40.0                         # confidence = alpha * log(1 + purchase count)
HISTORY_BUCKETS = [(0, 0, "0"), (1, 2, "1-2"), (3, 9, "3-9"), (10, 10**9, "10+")]
SEGMENT_ORDER = [lbl for *_, lbl in HISTORY_BUCKETS]

print("data:", DATA_DIR.resolve(), "| results:", OUT_DIR.resolve())

# %% [markdown]
# ## 1. Load and preprocess
#
# Customer IDs are 64-character hashes, so both IDs are mapped to dense 32-bit integers. Dates
# become a day index and a week index anchored so that week 0 is the held-out test week and
# every week ends on a Tuesday, matching the competition.

# %%
t0 = time.time()
customers = pl.read_csv(DATA_DIR / "customers.csv", infer_schema_length=10_000)
articles = pl.read_csv(DATA_DIR / "articles.csv", schema_overrides={"article_id": pl.Int64},
                       infer_schema_length=10_000)
tx_raw = pl.read_csv(
    DATA_DIR / "transactions_train.csv",
    schema_overrides={"t_dat": pl.Utf8, "customer_id": pl.Utf8, "article_id": pl.Int64,
                      "price": pl.Float32, "sales_channel_id": pl.Int8},
)

cust_map = customers.select("customer_id").unique(maintain_order=True).with_row_index("cidx")
art_map = articles.select("article_id").unique(maintain_order=True).with_row_index("aidx")
cust_map = cust_map.with_columns(pl.col("cidx").cast(pl.Int32))
art_map = art_map.with_columns(pl.col("aidx").cast(pl.Int32))
N_CUST, N_ART = cust_map.height, art_map.height

anchor = pl.lit(TEST_WEEK_START)
tx = (
    tx_raw.join(cust_map, on="customer_id", how="inner")
    .join(art_map, on="article_id", how="inner")
    .with_columns(pl.col("t_dat").str.to_date("%Y-%m-%d").alias("date"))
    .with_columns((pl.col("date") - anchor).dt.total_days().cast(pl.Int32).alias("day"))
    .with_columns((pl.col("day") // 7).cast(pl.Int16).alias("week"))
    .select("cidx", "aidx", "day", "week", "price", "sales_channel_id")
)
assert tx.height == tx_raw.height, "every transaction should map to a known customer and article"
(WORK_DIR / "cache").mkdir(exist_ok=True)
tx.write_parquet(WORK_DIR / "cache" / "transactions.parquet")
print(f"{tx.height:,} transactions | {N_CUST:,} customers | {N_ART:,} articles | "
      f"weeks {tx['week'].min()} to {tx['week'].max()} | {time.time() - t0:.0f}s")

# %% [markdown]
# ## 2. Data quality summary
#
# These counts complete the Week 2 data report (exact missing values, duplicates, price scale,
# channel mix) and are saved with the results.

# %%
def null_counts(df: pl.DataFrame) -> dict:
    return {c: int(v) for c, v in zip(df.columns, df.null_count().row(0)) if v > 0}

dup_rows = int(tx.select(pl.struct(pl.all()).is_duplicated().sum()).item())
channel_share = (tx.group_by("sales_channel_id").len()
                 .with_columns((pl.col("len") / tx.height).round(4).alias("share")).sort("sales_channel_id"))
price_q = tx.select([pl.col("price").quantile(q).alias(f"p{int(q * 100)}") for q in (0.0, 0.5, 0.99, 1.0)]).row(0, named=True)
buyers = tx.select(pl.col("cidx").n_unique()).item()
data_summary = {
    "transactions": tx.height, "customers": N_CUST, "articles": N_ART,
    "first_date": str(tx_raw["t_dat"].min()), "last_date": str(tx_raw["t_dat"].max()),
    "customer_nulls": null_counts(customers),
    "article_nulls": null_counts(articles),
    "fashion_news_frequency_values": dict(customers["fashion_news_frequency"].value_counts().rows()),
    "duplicate_transaction_rows": dup_rows,
    "customers_without_purchases": N_CUST - buyers,
    "sales_channel_share": dict(zip(channel_share["sales_channel_id"].to_list(), channel_share["share"].to_list())),
    "price_quantiles": {k: float(v) for k, v in price_q.items()},
}
print(json.dumps(data_summary, indent=2, default=str))
del tx_raw                                   # free the string-keyed copy (several GB on the real data)

# %% [markdown]
# ## 3. Evaluation
#
# MAP@12 follows the competition definition: for each customer who bought at least one item in
# the target week, AP@12 = (1 / min(#bought, 12)) × Σ precision@k at each hit, then averaged over
# those customers. The other metrics answer the business questions from Week 2:
#
# * **Spend-weighted hit rate:** share of all target-week spending that landed on recommended items.
# * **Catalog coverage:** distinct items recommended ÷ items sold in the 4 weeks before the cutoff.
# * **Repeat share of hits / new-item recall:** how much accuracy comes from rebuys versus discovery.

# %%
def apk(actual: set, predicted: list, k: int = K) -> float:
    """Average precision at k, competition definition."""
    if not actual:
        return 0.0
    score, hits, seen = 0.0, 0, set()
    for i, p in enumerate(predicted[:k]):
        if p in actual and p not in seen:
            hits += 1
            score += hits / (i + 1)
        seen.add(p)
    return score / min(len(actual), k)


def ndcgk(actual: set, predicted: list, k: int = K) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, p in enumerate(predicted[:k]) if p in actual)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(actual), k)))
    return dcg / idcg if idcg else 0.0


# Unit checks on hand-worked examples
assert apk({1, 2}, [1, 2]) == 1.0
assert apk({1, 2}, [3, 1]) == 0.25            # one hit at rank 2 -> (1/2) / 2
assert abs(apk({1}, [9, 9, 1]) - 1 / 3) < 1e-12
assert apk(set(), [1]) == 0.0
assert ndcgk({1}, [1]) == 1.0


def keep(df: pl.DataFrame, col: str, values) -> pl.DataFrame:
    """Rows of df whose `col` is in `values` (a semi-join; works the same on every Polars version)."""
    vals = pl.DataFrame({col: pl.Series(values).cast(df.schema[col])}).unique()
    return df.join(vals, on=col, how="semi")


def fold_context(week: int) -> dict:
    """Everything the evaluation needs for one target week, built only from data before it."""
    hist = tx.filter(pl.col("week") < week)
    target = tx.filter(pl.col("week") == week)
    assert hist["week"].max() < week                       # leakage guard
    gt_df = target.group_by("cidx").agg(pl.col("aidx").unique().alias("items"))
    eval_ids = gt_df["cidx"].to_list()
    actual = {c: set(items) for c, items in zip(eval_ids, gt_df["items"].to_list())}
    spend = {}
    for c, a, s in target.group_by(["cidx", "aidx"]).agg(pl.col("price").sum()).iter_rows():
        spend.setdefault(c, {})[a] = float(s)
    eval_set = pl.Series("cidx", eval_ids, dtype=pl.Int32)
    prior = keep(hist, "cidx", eval_set).group_by("cidx").agg(
        pl.col("aidx").unique().alias("items"), pl.len().alias("n"))
    prior_items = {c: set(i) for c, i in zip(prior["cidx"].to_list(), prior["items"].to_list())}
    n_prior = dict(zip(prior["cidx"].to_list(), prior["n"].to_list()))
    bucket = {}
    for c in eval_ids:
        n = n_prior.get(c, 0)
        bucket[c] = next(lbl for lo, hi, lbl in HISTORY_BUCKETS if lo <= n <= hi)
    cutoff_day = week * 7
    active = hist.filter(pl.col("week") >= week - ACTIVE_WEEKS)["aidx"].unique()
    return dict(week=week, hist=hist, eval_ids=eval_ids, eval_set=eval_set, actual=actual, spend=spend,
                prior_items=prior_items, bucket=bucket, cutoff_day=cutoff_day, active=active)


def evaluate(preds: dict, ctx: dict) -> tuple[dict, dict]:
    aps, precs, recs, ndcgs = [], [], [], []
    hit_spend = total_spend = 0.0
    rep_hits = new_hits = new_bought = 0
    recommended = set()
    seg = {}
    for c in ctx["eval_ids"]:
        p = preds.get(c, [])[:K]
        a = ctx["actual"][c]
        prior = ctx["prior_items"].get(c, set())
        hits = a.intersection(p)
        ap = apk(a, p)
        aps.append(ap); ndcgs.append(ndcgk(a, p))
        precs.append(len(hits) / K); recs.append(len(hits) / len(a))
        sp_c = ctx["spend"][c]
        total_spend += sum(sp_c.values()); hit_spend += sum(sp_c[i] for i in hits)
        rep_hits += len(hits & prior); new_hits += len(hits - prior); new_bought += len(a - prior)
        recommended.update(p)
        seg.setdefault(ctx["bucket"][c], []).append(ap)
    n_hits = rep_hits + new_hits
    metrics = {
        "map12": float(np.mean(aps)), "precision12": float(np.mean(precs)), "recall12": float(np.mean(recs)),
        "ndcg12": float(np.mean(ndcgs)), "spend_hit_rate": hit_spend / total_spend if total_spend else 0.0,
        "coverage": len(recommended) / max(len(ctx["active"]), 1),
        "repeat_share_of_hits": rep_hits / n_hits if n_hits else 0.0,
        "new_item_recall": new_hits / new_bought if new_bought else 0.0,
        "customers": len(ctx["eval_ids"]),
    }
    segments = {b: {"map12": float(np.mean(v)), "customers": len(v)} for b, v in seg.items()}
    return metrics, segments

# %% [markdown]
# ## 4. Baselines
#
# All baselines share two production rules so the comparison is fair: they only recommend items
# sold in the 4 weeks before the cutoff (discontinued items cannot be bought), and any list shorter
# than 12 is filled from the same decayed-popularity list.

# %%
def window(hist: pl.DataFrame, week: int, weeks: int | None) -> pl.DataFrame:
    return hist if weeks is None else hist.filter(pl.col("week") >= week - weeks)


def decayed_counts(df: pl.DataFrame, cutoff_day: int) -> pl.DataFrame:
    age = (cutoff_day - pl.col("day") - 1).cast(pl.Float64)
    return (df.with_columns((0.5 ** (age / HALF_LIFE_DAYS)).alias("w"))
            .group_by("aidx").agg(pl.col("w").sum().alias("score")).sort(["score", "aidx"], descending=[True, False]))


def fill_list(ctx: dict) -> list:
    recent = ctx["hist"].filter(pl.col("week") >= ctx["week"] - FILL_WEEKS)
    return decayed_counts(recent, ctx["cutoff_day"])["aidx"].head(200).to_list()


def complete(items: list, fill: list, k: int = K) -> list:
    out, seen = [], set()
    for i in list(items) + fill:
        if i not in seen:
            out.append(i); seen.add(i)
        if len(out) == k:
            break
    return out


def same_for_all(top: list, ctx: dict) -> dict:
    top = complete(top, ctx["fill"])
    return {c: top for c in ctx["eval_ids"]}


def m_popularity(ctx, win):
    top = (keep(win, "aidx", ctx["active"]).group_by("aidx").len()
           .sort(["len", "aidx"], descending=[True, False])["aidx"].head(K).to_list())
    return same_for_all(top, ctx)


def m_decayed_popularity(ctx, win):
    top = decayed_counts(keep(win, "aidx", ctx["active"]), ctx["cutoff_day"])["aidx"].head(K).to_list()
    return same_for_all(top, ctx)


def buy_again_lists(ctx, win, limit=K) -> dict:
    df = (keep(keep(win, "cidx", ctx["eval_set"]), "aidx", ctx["active"])
          .group_by(["cidx", "aidx"]).agg(pl.col("day").max().alias("last"), pl.len().alias("n"))
          .sort(["cidx", "last", "n", "aidx"], descending=[False, True, True, False])
          .group_by("cidx", maintain_order=True).agg(pl.col("aidx").head(limit)))
    return dict(zip(df["cidx"].to_list(), df["aidx"].to_list()))


def m_buy_again(ctx, win):
    own = buy_again_lists(ctx, win)
    return {c: complete(own.get(c, []), ctx["fill"]) for c in ctx["eval_ids"]}


def bought_together_lists(ctx, win) -> dict:
    seeds = (keep(win, "cidx", ctx["eval_set"])
             .group_by(["cidx", "aidx"]).agg(pl.col("day").max().alias("last"))
             .sort(["cidx", "last", "aidx"], descending=[False, True, False])
             .group_by("cidx", maintain_order=True).agg(pl.col("aidx").head(SEED_ITEMS))
             .explode("aidx").with_columns(pl.int_range(pl.len()).over("cidx").alias("rank")))
    baskets = win.select("cidx", "day", "aidx").unique()
    sizes = baskets.group_by(["cidx", "day"]).len().filter(pl.col("len") <= MAX_BASKET).drop("len")
    baskets = baskets.join(sizes, on=["cidx", "day"], how="semi")
    left = keep(baskets, "aidx", seeds["aidx"].unique())
    right = keep(baskets, "aidx", ctx["active"]).rename({"aidx": "cand"})
    pairs = (left.join(right, on=["cidx", "day"]).filter(pl.col("aidx") != pl.col("cand"))
             .group_by(["aidx", "cand"]).len()
             .sort(["aidx", "len", "cand"], descending=[False, True, False])
             .group_by("aidx", maintain_order=True).head(20))
    scored = (seeds.join(pairs, on="aidx")
              .with_columns((pl.col("len") / (pl.col("rank") + 1)).alias("s"))
              .join(seeds.select("cidx", pl.col("aidx").alias("cand")), on=["cidx", "cand"], how="anti")
              .group_by(["cidx", "cand"]).agg(pl.col("s").sum())
              .sort(["cidx", "s", "cand"], descending=[False, True, False])
              .group_by("cidx", maintain_order=True).agg(pl.col("cand").head(K)))
    return dict(zip(scored["cidx"].to_list(), scored["cand"].to_list()))


def m_bought_together(ctx, win):
    co = bought_together_lists(ctx, win)
    return {c: complete(co.get(c, []), ctx["fill"]) for c in ctx["eval_ids"]}


def m_als(ctx, win):
    counts = win.group_by(["cidx", "aidx"]).len()
    conf = (ALS_ALPHA * np.log1p(counts["len"].to_numpy())).astype(np.float32)
    user_items = sp.csr_matrix((conf, (counts["cidx"].to_numpy(), counts["aidx"].to_numpy())),
                               shape=(N_CUST, N_ART))
    model = AlternatingLeastSquares(**ALS_PARAMS, use_gpu=False)
    model.fit(user_items, show_progress=False)
    known = np.array(sorted(set(ctx["eval_ids"]) & set(counts["cidx"].unique().to_list())), dtype=np.int32)
    active = np.sort(ctx["active"].to_numpy()).astype(np.int32)
    recs = {}
    for start in range(0, len(known), 20_000):
        batch = known[start:start + 20_000]
        ids, _ = model.recommend(batch, user_items[batch], N=K, items=active, filter_already_liked_items=False)
        recs.update({int(c): row.tolist() for c, row in zip(batch, ids)})
    return {c: complete(recs.get(c, []), ctx["fill"]) for c in ctx["eval_ids"]}


def m_rules_blend(ctx, win):
    own, co = buy_again_lists(ctx, win), bought_together_lists(ctx, win)
    return {c: complete(own.get(c, []) + co.get(c, []), ctx["fill"]) for c in ctx["eval_ids"]}


MODELS = {
    "Popularity": m_popularity,
    "Decayed popularity": m_decayed_popularity,
    "Buy again": m_buy_again,
    "Bought together": m_bought_together,
    "ALS (implicit MF)": m_als,
    "Rules blend": m_rules_blend,
}
if not HAS_IMPLICIT:
    MODELS.pop("ALS (implicit MF)")
    print("implicit is not installed: ALS skipped (turn Internet on in Kaggle settings)")

# %% [markdown]
# ## 5. Run: 6 baselines × 2 windows × 4 validation weeks

# %%
RUN_START = time.time()
runs, segment_rows = [], []
for week in VAL_WEEKS:
    t_fold = time.time()
    ctx = fold_context(week)
    ctx["fill"] = fill_list(ctx)
    print(f"\nweek {week}: {len(ctx['eval_ids']):,} customers to score | "
          f"{len(ctx['active']):,} active items | setup {time.time() - t_fold:.0f}s")
    for win_name, weeks in WINDOWS.items():
        win = window(ctx["hist"], week, weeks)
        for name, fn in MODELS.items():
            t = time.time()
            preds = fn(ctx, win)
            metrics, segs = evaluate(preds, ctx)
            secs = time.time() - t
            runs.append({"week": week, "model": name, "window": win_name, **metrics, "seconds": round(secs, 1)})
            segment_rows += [{"week": week, "model": name, "window": win_name, "segment": b,
                              "segment_order": SEGMENT_ORDER.index(b), **v} for b, v in segs.items()]
            print(f"  {win_name:>11} | {name:<20} MAP@12 {metrics['map12']:.5f} | "
                  f"recall {metrics['recall12']:.4f} | {secs:5.1f}s")
    del ctx

# %% [markdown]
# ## 6. Results

# %%
runs_df = pl.DataFrame(runs)
metric_cols = ["map12", "precision12", "recall12", "ndcg12", "spend_hit_rate", "coverage",
               "repeat_share_of_hits", "new_item_recall", "seconds"]
summary = (runs_df.group_by(["model", "window"])
           .agg([pl.col(m).mean().alias(m) for m in metric_cols] + [pl.col("map12").std().alias("map12_std")])
           .sort("map12", descending=True))
best = summary.row(0, named=True)
with pl.Config(tbl_rows=20, tbl_cols=12, float_precision=4, tbl_width_chars=200):
    print(summary)

seg_df = pl.DataFrame(segment_rows)
seg_summary = (seg_df.group_by(["model", "window", "segment", "segment_order"])
               .agg(pl.col("map12").mean(), pl.col("customers").mean().round(0))
               .sort(["model", "window", "segment_order"]).drop("segment_order"))
with pl.Config(tbl_rows=60, float_precision=4):
    print(seg_summary.filter((pl.col("model") == best["model"]) & (pl.col("window") == best["window"])))

# %%
# Chart: MAP@12 by baseline and training window (mean of 4 weeks, bar = 1 std)
order = (summary.group_by("model").agg(pl.col("map12").max()).sort("map12")["model"].to_list())
colors = {"12 weeks": "#2a78d6", "all history": "#eb6834"}   # validated categorical slots 1 and 2
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
h = 0.34
for j, win_name in enumerate(["all history", "12 weeks"]):
    sub = {r["model"]: r for r in summary.filter(pl.col("window") == win_name).iter_rows(named=True)}
    ys = [i + (j - 0.5) * (h + 0.04) for i in range(len(order))]
    vals = [sub[m]["map12"] for m in order]
    errs = [sub[m]["map12_std"] or 0 for m in order]
    ax.barh(ys, vals, height=h, color=colors[win_name], label=win_name, xerr=errs,
            error_kw=dict(ecolor="#6b6a64", lw=1, capsize=0))
    for y, v, e in zip(ys, vals, errs):
        ax.text(v + e + max(vals) * 0.01, y, f"{v:.4f}", va="center", fontsize=8, color="#3d3c38")
ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=9, color="#1f1e1c")
ax.set_xlabel("MAP@12 (mean of 4 validation weeks; line = 1 std)", fontsize=9, color="#3d3c38")
ax.set_title("Baseline MAP@12 by training window", loc="left", fontsize=11, color="#1f1e1c", fontweight="bold")
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#c9c8c2"); ax.tick_params(axis="x", colors="#6b6a64", labelsize=8)
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True)
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[::-1], labels[::-1], frameon=False, fontsize=8, loc="lower right")   # same order as the bars
fig.tight_layout()
fig.savefig(OUT_DIR / "baseline_map12.png", facecolor=fig.get_facecolor())
plt.show()

# %% [markdown]
# ## 7. Save results
#
# `baseline_results.json` holds everything the report needs: configuration, data-quality counts,
# per-week metrics, the summary, and segment results.

# %%
results = {
    "config": {"K": K, "val_weeks": VAL_WEEKS, "windows": {k: v for k, v in WINDOWS.items()},
               "active_weeks": ACTIVE_WEEKS, "fill_weeks": FILL_WEEKS, "half_life_days": HALF_LIFE_DAYS,
               "max_basket": MAX_BASKET, "seed_items": SEED_ITEMS, "als": {**ALS_PARAMS, "alpha": ALS_ALPHA}},
    "environment": {"python": platform.python_version(), "polars": pl.__version__,
                    "implicit": implicit.__version__ if HAS_IMPLICIT else None,
                    "data_dir": str(DATA_DIR), "on_kaggle": ON_KAGGLE},
    "data_summary": data_summary,
    "runs": runs,
    "summary": summary.to_dicts(),
    "segments": seg_summary.to_dicts(),
    "best": best,
    "runtime_minutes": round((time.time() - RUN_START) / 60, 1),
}
(OUT_DIR / "baseline_results.json").write_text(json.dumps(results, indent=2, default=str))
runs_df.write_csv(OUT_DIR / "baseline_runs.csv")
summary.write_csv(OUT_DIR / "baseline_summary.csv")
seg_summary.write_csv(OUT_DIR / "baseline_segments.csv")
print("saved:", sorted(p.name for p in OUT_DIR.iterdir()))
print(f"best baseline: {best['model']} ({best['window']}) MAP@12 = {best['map12']:.5f}")
