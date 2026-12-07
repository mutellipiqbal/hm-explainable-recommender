# %% [markdown]
# # Week 6: Model Testing, Error Analysis & Reliability (H&M Recommender)
#
# **Yikebali Mutalipu** · MSAI-699-B01 Capstone · University of the Cumberlands
#
# This notebook tests the Week 4 production model (LightGBM LambdaRank **without age**, as decided in Weeks 4–5)
# and one improvement suggested by Week 4: **wider candidates** (longer lists plus new-arrival and text-similarity
# sources), because the old candidates contained only 6.7% of next-week purchases.
#
# | Part | What it does |
# |---|---|
# | 1. Data validation | Automated checks on the raw files before anything is trained |
# | 2. Time-series cross-validation | 4 rolling folds (Aug 19 – Sep 15, 2020), each trained on the 3 weeks before it |
# | 3. Statistical testing | Paired bootstrap confidence intervals and a simulated 50/50 A/B test with a power analysis |
# | 4. Held-out test week | Sep 16–22 scored **once**, with a model chosen by a rule fixed in advance |
# | 5. Error analysis | Where each missed purchase was lost (not retrieved vs. ranked too low), by item, customer and department |
# | 6. Reliability | Reproducibility (rebuild and retrain checks), seed stability, explanation fix, discovery slots |
#
# Hyperparameters are **fixed** from Week 4 (no re-tuning), so nothing here is tuned on the test week.
#
# **How to run on Kaggle:** open a notebook from the competition page with the data attached, turn Internet on,
# import this file, then **Save Version → Save & Run All (Commit)**. Results are saved to
# `/kaggle/working/results_week6/` after each part, so a late failure never loses earlier results.

# %%
# --- Setup -----------------------------------------------------------------------------------
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import importlib.util, subprocess, sys
for pkg in ("polars", "lightgbm", "implicit"):
    if importlib.util.find_spec(pkg) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--retries", "0", "--timeout", "10", pkg],
                       check=False)

import gc, hashlib, json, math, platform, time, warnings
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy import stats
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from implicit.als import AlternatingLeastSquares
    import implicit
    HAS_IMPLICIT = True
except ImportError:
    HAS_IMPLICIT = False
warnings.filterwarnings("ignore", category=UserWarning)
print("polars", pl.__version__, "| lightgbm", lgb.__version__,
      "| implicit", implicit.__version__ if HAS_IMPLICIT else "missing (PureSVD used)", "| python", platform.python_version())

# %%
# --- Configuration (every setting that affects results lives here) -------------------------------
def find_data_dir() -> Path:
    if os.environ.get("HM_DATA_DIR"):
        return Path(os.environ["HM_DATA_DIR"])
    for root in (Path("/kaggle/input"), Path("data"), Path(".")):
        if root.exists():
            hits = sorted(root.rglob("transactions_train.csv"))
            if hits:
                return hits[0].parent
    raise FileNotFoundError("H&M data not found. In Kaggle: Input -> + Add Input -> Competitions -> H&M -> Add.")


DATA_DIR = find_data_dir()
ON_KAGGLE = str(DATA_DIR).startswith("/kaggle/")
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
OUT_DIR = Path(os.environ.get("HM_OUT_DIR", WORK_DIR / "results_week6"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

K = 12
TEST_WEEK_START = date(2020, 9, 16)       # week 0 = Sep 16-22, 2020: the held-out test week
CV_WEEKS = [-4, -3, -2, -1]               # same four validation weeks as Weeks 3-4
TEST_WEEK = 0
TRAIN_WEEKS = 3
WINDOW_WEEKS, ACTIVE_WEEKS, FILL_WEEKS, HALF_LIFE_DAYS = 12, 4, 4, 7
N_V1 = dict(buy=20, bt=20, mf=20, pop=12)            # Week 4 candidate sizes (v1)
N_V2 = dict(buy=20, bt=30, mf=30, pop=12, new=12, txt=12)   # widened candidates (v2)
NEW_DAYS = 14                              # "new arrival" = first sold within 14 days before the cutoff
MAX_BASKET, SEED_ITEMS = 30, 10
MF_FACTORS, MF_ITERS, MF_ALPHA = 64, 15, 40.0
TEXT_DIMS, NEG_FRAC = 64, 0.15
SEED, SEEDS = 42, [42, 7, 2026]
# fixed from the Week 4 Optuna run (tuned on week -5 only)
TUNED_PARAMS = dict(learning_rate=0.060460325273011775, num_leaves=27, min_data_in_leaf=409,
                    feature_fraction=0.794274118089102, bagging_fraction=0.970783385793859, bagging_freq=1,
                    lambda_l2=2.444211859282637)
TUNED_ROUNDS = 219
WEEK4_NO_AGE_MAP = 0.027340439636383315    # Week 4 results this notebook must reproduce (real data only)
WEEK4_BLEND_MAP = 0.022920836857338627
N_BOOT = 1000
DISCOVERY_SLOTS = 2
AGE_GROUPS = [(0, 24, "16-24"), (25, 34, "25-34"), (35, 49, "35-49"), (50, 200, "50+")]
HISTORY_BUCKETS = [(0, 0, "0"), (1, 2, "1-2"), (3, 9, "3-9"), (10, 10**9, "10+")]
RESULTS = {"config": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, list, dict))
                      and k not in ("RESULTS",)}}
RESULTS["config"]["DATA_DIR"] = str(DATA_DIR)
RESULTS["environment"] = {"python": platform.python_version(), "polars": pl.__version__, "lightgbm": lgb.__version__,
                          "implicit": implicit.__version__ if HAS_IMPLICIT else None, "numpy": np.__version__,
                          "mf_method": "ALS (implicit)" if HAS_IMPLICIT else "PureSVD", "on_kaggle": ON_KAGGLE,
                          "cpu_count": os.cpu_count()}


def clean(o):
    """Make results strict JSON: NaN/inf -> None, numpy scalars -> Python."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def save(stage: str):
    RESULTS["last_stage"] = stage
    RESULTS["runtime_minutes"] = round((time.time() - RUN_START) / 60, 1)
    (OUT_DIR / "week6_results.json").write_text(json.dumps(clean(RESULTS), indent=2, default=str))
    print(f"[saved after {stage}] {OUT_DIR / 'week6_results.json'}")


RUN_START = time.time()
print("data:", DATA_DIR.resolve(), "| results:", OUT_DIR.resolve())

# %% [markdown]
# ## 1. Load data and run validation checks
#
# Each check returns PASS, WARN, or FAIL. A FAIL stops the notebook, so a corrupted or changed file can never
# silently produce results.

# %%
t0 = time.time()
customers = pl.read_csv(DATA_DIR / "customers.csv", infer_schema_length=10_000)
articles = pl.read_csv(DATA_DIR / "articles.csv", schema_overrides={"article_id": pl.Int64}, infer_schema_length=10_000)
tx_raw = pl.read_csv(DATA_DIR / "transactions_train.csv",
                     schema_overrides={"t_dat": pl.Utf8, "customer_id": pl.Utf8, "article_id": pl.Int64,
                                       "price": pl.Float32, "sales_channel_id": pl.Int8})
checks = []


def check(name, ok, detail, warn_only=False):
    status = "PASS" if ok else ("WARN" if warn_only else "FAIL")
    checks.append({"check": name, "status": status, "detail": str(detail)})


key_nulls = tx_raw.select(["t_dat", "customer_id", "article_id", "price"]).null_count().row(0)
check("No missing values in transaction keys", sum(key_nulls) == 0, f"nulls={sum(key_nulls)}")
check("Customer IDs unique", customers["customer_id"].n_unique() == customers.height, customers.height)
check("Article IDs unique", articles["article_id"].n_unique() == articles.height, articles.height)
unknown_c = tx_raw.join(customers.select("customer_id"), on="customer_id", how="anti").height
unknown_a = tx_raw.join(articles.select("article_id"), on="article_id", how="anti").height
check("Every transaction maps to a known customer and article", unknown_c + unknown_a == 0,
      f"unknown customers={unknown_c}, articles={unknown_a}")
check("All prices positive", int((tx_raw["price"] <= 0).sum()) == 0, f"min={tx_raw['price'].min()}")
dates = tx_raw.select(pl.col("t_dat").str.to_date("%Y-%m-%d").alias("d"))["d"]
n_days = (dates.max() - dates.min()).days + 1
check("Date range ends on the test week's last day", str(dates.max()) == "2020-09-22", f"{dates.min()} to {dates.max()}")
check("No missing calendar days", dates.n_unique() == n_days, f"{dates.n_unique()} of {n_days} days present",
      warn_only=True)
if ON_KAGGLE:
    check("Row counts match the published dataset",
          (tx_raw.height, customers.height, articles.height) == (31_788_324, 1_371_980, 105_542),
          f"{tx_raw.height:,} / {customers.height:,} / {articles.height:,}")
for c in checks:
    print(f"{c['status']:<5} {c['check']} ({c['detail']})")
assert not any(c["status"] == "FAIL" for c in checks), "Data validation failed - see the checks above"
RESULTS["data_checks"] = checks

cust_map = customers.select("customer_id").unique(maintain_order=True).with_row_index("cidx") \
    .with_columns(pl.col("cidx").cast(pl.Int32))
art_map = articles.select("article_id").unique(maintain_order=True).with_row_index("aidx") \
    .with_columns(pl.col("aidx").cast(pl.Int32))
N_CUST, N_ART = cust_map.height, art_map.height
tx = (tx_raw.join(cust_map, on="customer_id").join(art_map, on="article_id")
      .with_columns(pl.col("t_dat").str.to_date("%Y-%m-%d").alias("date"))
      .with_columns((pl.col("date") - pl.lit(TEST_WEEK_START)).dt.total_days().cast(pl.Int32).alias("day"))
      .with_columns((pl.col("day") // 7).cast(pl.Int16).alias("week"))
      .select("cidx", "aidx", "day", "week", "price", "sales_channel_id"))
assert tx.height == tx_raw.height
del tx_raw, dates; gc.collect()


def code(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.Utf8).fill_null("~missing").rank("dense").cast(pl.Int32).alias(col + "_code")


cust_static = (customers.join(cust_map, on="customer_id")
               .with_columns(pl.col("fashion_news_frequency").cast(pl.Utf8).str.to_lowercase())
               .select("cidx", pl.col("age").cast(pl.Float32), pl.col("FN").fill_null(0).cast(pl.Float32),
                       pl.col("Active").fill_null(0).cast(pl.Float32),
                       code("club_member_status"), code("fashion_news_frequency")))
cat_cols = [c for c in ("product_type_name", "product_group_name", "colour_group_name", "department_name",
                        "index_group_name", "garment_group_name") if c in articles.columns]
art_static = articles.join(art_map, on="article_id").select("aidx", *[code(c) for c in cat_cols])
art_names = articles.join(art_map, on="article_id").select(
    "aidx", *[c for c in ("prod_name", "product_type_name", "department_name") if c in articles.columns])
first_day = tx.group_by("aidx").agg(pl.col("day").min().alias("first_day"))

text_cols = [c for c in ("prod_name", "product_type_name", "colour_group_name", "department_name", "detail_desc")
             if c in articles.columns]
art_text = (articles.join(art_map, on="article_id").sort("aidx")
            .select(pl.concat_str([pl.col(c).cast(pl.Utf8).fill_null("") for c in text_cols], separator=" ")
                    .alias("text"))["text"].to_list())
X_text = TfidfVectorizer(min_df=2, max_features=50_000, ngram_range=(1, 2), sublinear_tf=True).fit_transform(art_text)
item_emb = TruncatedSVD(n_components=min(TEXT_DIMS, X_text.shape[1] - 1), random_state=SEED) \
    .fit_transform(X_text).astype(np.float32)
item_emb /= np.linalg.norm(item_emb, axis=1, keepdims=True) + 1e-9
print(f"{tx.height:,} transactions | {N_CUST:,} customers | {N_ART:,} articles | {time.time() - t0:.0f}s")
save("data validation")

# %% [markdown]
# ## 2. Metrics (unit-tested)
#
# Same definitions as Weeks 3–4. `evaluate` now also returns each customer's AP@12 and hit flag, which the
# bootstrap and the A/B simulation need.

# %%
def apk(actual: set, predicted: list, k: int = K) -> float:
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


# unit tests: hand-worked cases, including duplicates and fewer than 12 relevant items
assert apk({1, 2}, [1, 2]) == 1.0
assert apk({1, 2}, [3, 1]) == 0.25
assert abs(apk({1}, [9, 9, 1]) - 1 / 3) < 1e-12
assert apk({1, 2}, [1, 1, 2]) == (1 + 2 / 3) / 2          # a repeated item cannot score twice
assert apk(set(), [1]) == 0.0 and ndcgk({1}, [1]) == 1.0
print("metric unit tests passed")


def keep(df: pl.DataFrame, col: str, values) -> pl.DataFrame:
    vals = pl.DataFrame({col: pl.Series(values).cast(df.schema[col])}).unique()
    return df.join(vals, on=col, how="semi")


def group_of(value, table):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "unknown"
    return next((lbl for lo, hi, lbl in table if lo <= value <= hi), "unknown")


def evaluate(preds: dict, ctx: dict):
    ids = ctx["eval_ids"]
    ap = np.empty(len(ids)); hit = np.empty(len(ids)); pr = np.empty(len(ids)); rc = np.empty(len(ids))
    nd = np.empty(len(ids))
    hit_spend = total_spend = 0.0
    rep_hits = new_hits = new_bought = slots = tail_slots = 0
    recommended = set()
    for j, c in enumerate(ids):
        p = preds.get(c, [])[:K]
        a = ctx["actual"][c]
        prior = ctx["prior_items"].get(c, set())
        hits = a.intersection(p)
        ap[j] = apk(a, p); nd[j] = ndcgk(a, p); hit[j] = 1.0 if hits else 0.0
        pr[j], rc[j] = len(hits) / K, len(hits) / len(a)
        sp_c = ctx["spend"][c]
        total_spend += sum(sp_c.values()); hit_spend += sum(sp_c[i] for i in hits)
        rep_hits += len(hits & prior); new_hits += len(hits - prior); new_bought += len(a - prior)
        recommended.update(p); slots += len(p); tail_slots += sum(1 for i in p if i not in ctx["top1000"])
    f1 = np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-12), 0.0)
    n_hits = rep_hits + new_hits
    m = {"map12": float(ap.mean()), "hit_rate12": float(hit.mean()), "precision12": float(pr.mean()),
         "recall12": float(rc.mean()), "f1_12": float(f1.mean()), "ndcg12": float(nd.mean()),
         "spend_hit_rate": hit_spend / total_spend if total_spend else 0.0,
         "coverage": len(recommended) / max(ctx["n_active"], 1), "long_tail_share": tail_slots / max(slots, 1),
         "repeat_share_of_hits": rep_hits / n_hits if n_hits else 0.0,
         "new_item_recall": new_hits / new_bought if new_bought else 0.0, "customers": len(ids)}
    return m, {"ap": ap, "hit": hit}

# %% [markdown]
# ## 3. Candidates and features for one week (v1 = Week 4, v2 = widened)
#
# v2 adds two sources and longer lists: **new arrivals** (items first sold in the 14 days before the cutoff,
# ranked by decayed sales) and **text similarity** (the 12 active items closest to the customer's TF-IDF/SVD
# profile). Bought-together and matrix-factorization lists grow from 20 to 30 (`bt2_*`, `mf2_*` columns).
# The Week 4 columns (`bt_*`, `mf_rank`) are still computed exactly as in Week 4, and every row keeps an `in_v1`
# flag, so the Week 4 model is retrained and evaluated on byte-for-byte the same inputs.

# %%
def decayed_counts(df: pl.DataFrame, cutoff_day: int) -> pl.DataFrame:
    age = (cutoff_day - pl.col("day") - 1).cast(pl.Float64)
    return (df.with_columns((0.5 ** (age / HALF_LIFE_DAYS)).alias("w")).group_by("aidx")
            .agg(pl.col("w").sum().alias("score")).sort(["score", "aidx"], descending=[True, False]))


def fit_mf(win: pl.DataFrame):
    counts = win.group_by(["cidx", "aidx"]).len()
    conf = (MF_ALPHA * np.log1p(counts["len"].to_numpy())).astype(np.float32)
    R = sp.csr_matrix((conf, (counts["cidx"].to_numpy(), counts["aidx"].to_numpy())), shape=(N_CUST, N_ART))
    if HAS_IMPLICIT:
        model = AlternatingLeastSquares(factors=MF_FACTORS, regularization=0.01, iterations=MF_ITERS,
                                        random_state=SEED, use_gpu=False)
        model.fit(R, show_progress=False)
        uf, itf = np.asarray(model.user_factors), np.asarray(model.item_factors)
    else:
        from sklearn.utils.extmath import randomized_svd
        U, S, VT = randomized_svd(R, n_components=MF_FACTORS, n_iter=5, random_state=SEED)
        uf, itf = (U * S), VT.T
    return uf.astype(np.float32), itf.astype(np.float32), set(counts["cidx"].unique().to_list())


def rowwise_dot(A, B, rows_a, rows_b, chunk=1_000_000):
    out = np.empty(len(rows_a), dtype=np.float32)
    for s in range(0, len(rows_a), chunk):
        out[s:s + chunk] = np.einsum("ij,ij->i", A[rows_a[s:s + chunk]], B[rows_b[s:s + chunk]])
    return out


def top_n_by_score(users: np.ndarray, U: np.ndarray, items: np.ndarray, V: np.ndarray, n: int, col: str):
    """Top-n items per user by dot product U[u]·V[i] over the given item set."""
    rows = []
    for s in range(0, len(users), 5_000):
        b = users[s:s + 5_000]
        scores = U[s:s + 5_000] @ V.T
        m = min(n, scores.shape[1])
        top = np.argpartition(-scores, m - 1, axis=1)[:, :m]
        order = np.take_along_axis(scores, top, axis=1).argsort(axis=1)[:, ::-1]
        ranked = items[np.take_along_axis(top, order, axis=1)]
        rows.append(pl.DataFrame({"cidx": np.repeat(b, m).astype(np.int32), "aidx": ranked.ravel().astype(np.int32),
                                  col: np.tile(np.arange(m), len(b)).astype(np.int32)}))
    return pl.concat(rows) if rows else pl.DataFrame(schema={"cidx": pl.Int32, "aidx": pl.Int32, col: pl.Int32})


def build_week(w: int) -> dict:
    """Candidates (v2 superset with in_v1 flag), features and labels for week w, from data before w only."""
    t = time.time()
    hist = tx.filter(pl.col("week") < w)
    assert hist["week"].max() < w, "leakage guard"
    win = hist.filter(pl.col("week") >= w - WINDOW_WEEKS)
    target = tx.filter(pl.col("week") == w)
    cust = target.select("cidx").unique().sort("cidx")
    cust_ids = cust["cidx"]; cust_arr = cust_ids.to_numpy()
    cutoff_day = w * 7
    recent4 = hist.filter(pl.col("week") >= w - ACTIVE_WEEKS)
    active = recent4["aidx"].unique()
    fill = decayed_counts(hist.filter(pl.col("week") >= w - FILL_WEEKS), cutoff_day)["aidx"].head(200).to_list()
    winc = keep(win, "cidx", cust_ids)
    act = np.sort(active.to_numpy()).astype(np.int32)

    ba = (keep(winc, "aidx", active).group_by(["cidx", "aidx"])
          .agg(pl.col("day").max().alias("last"), pl.len().alias("ba_count"))
          .sort(["cidx", "last", "ba_count", "aidx"], descending=[False, True, True, False])
          .with_columns(pl.int_range(pl.len()).over("cidx").alias("ba_rank"))
          .filter(pl.col("ba_rank") < N_V2["buy"])
          .with_columns((cutoff_day - pl.col("last")).alias("ba_days_since")).drop("last"))
    seeds = (winc.group_by(["cidx", "aidx"]).agg(pl.col("day").max().alias("last"))
             .sort(["cidx", "last", "aidx"], descending=[False, True, False])
             .group_by("cidx", maintain_order=True).agg(pl.col("aidx").head(SEED_ITEMS))
             .explode("aidx").with_columns(pl.int_range(pl.len()).over("cidx").alias("srank")))
    baskets = win.select("cidx", "day", "aidx").unique()
    sizes = baskets.group_by(["cidx", "day"]).len().filter(pl.col("len") <= MAX_BASKET).drop("len")
    baskets = baskets.join(sizes, on=["cidx", "day"], how="semi")
    left = keep(baskets, "aidx", seeds["aidx"].unique())
    right = keep(baskets, "aidx", active).rename({"aidx": "cand"})
    pair_counts = (left.join(right, on=["cidx", "day"]).filter(pl.col("aidx") != pl.col("cand"))
                   .group_by(["aidx", "cand"]).len().sort(["aidx", "len", "cand"], descending=[False, True, False]))

    def bought_together(n: int, prefix: str) -> pl.DataFrame:
        """Week 4 rule with n pairs per seed item and n candidates per customer."""
        pairs = pair_counts.group_by("aidx", maintain_order=True).head(n)
        return (seeds.join(pairs, on="aidx").with_columns((pl.col("len") / (pl.col("srank") + 1)).alias("s"))
                .join(seeds.select("cidx", pl.col("aidx").alias("cand")), on=["cidx", "cand"], how="anti")
                .group_by(["cidx", "cand"]).agg(pl.col("s").sum().alias(f"{prefix}_score"))
                .sort(["cidx", f"{prefix}_score", "cand"], descending=[False, True, False])
                .with_columns(pl.int_range(pl.len()).over("cidx").alias(f"{prefix}_rank"))
                .filter(pl.col(f"{prefix}_rank") < n).rename({"cand": "aidx"}))

    bt = bought_together(N_V1["bt"], "bt")       # exactly Week 4 (v1)
    bt2 = bought_together(N_V2["bt"], "bt2")     # widened (v2)
    uf, itf, mf_users = fit_mf(win)
    known = np.array(sorted(set(cust_ids.to_list()) & mf_users), dtype=np.int32)
    mf2 = top_n_by_score(known, uf[known], act, itf[act], N_V2["mf"], "mf2_rank")
    mf = mf2.filter(pl.col("mf2_rank") < N_V1["mf"]).rename({"mf2_rank": "mf_rank"})   # top 20 = Week 4
    pop_items = fill[:N_V2["pop"]]
    pop = cust.join(pl.DataFrame({"aidx": pl.Series(pop_items, dtype=pl.Int32),
                                  "pop_rank": list(range(len(pop_items)))}), how="cross")
    # v2 source: new arrivals
    fresh = keep(first_day.filter(pl.col("first_day") >= cutoff_day - NEW_DAYS).filter(pl.col("first_day") < cutoff_day),
                 "aidx", active)
    new_items = decayed_counts(keep(recent4, "aidx", fresh["aidx"]), cutoff_day)["aidx"].head(N_V2["new"]).to_list()
    new = cust.join(pl.DataFrame({"aidx": pl.Series(new_items, dtype=pl.Int32),
                                  "new_rank": list(range(len(new_items)))}), how="cross")
    # text profile (mean embedding of the customer's 10 most recent distinct items) -> v2 source + feature
    n_rows = len(cust_arr)
    if seeds.height:
        r = np.searchsorted(cust_arr, seeds["cidx"].to_numpy())
        P = sp.csr_matrix((np.ones(len(r), np.float32), (r, seeds["aidx"].to_numpy())), shape=(n_rows, N_ART))
        P = sp.diags(1.0 / np.maximum(np.asarray(P.sum(axis=1)).ravel(), 1)) @ P
        profile = np.asarray(P @ item_emb, dtype=np.float32)
        profile /= np.linalg.norm(profile, axis=1, keepdims=True) + 1e-9
    else:
        profile = np.zeros((n_rows, item_emb.shape[1]), np.float32)
    has_profile = np.abs(profile).sum(axis=1) > 0
    prof_users = cust_arr[has_profile]
    txt = top_n_by_score(prof_users, profile[has_profile], act, item_emb[act], N_V2["txt"], "txt_rank")

    cast = lambda df: df.with_columns(pl.col("cidx").cast(pl.Int32), pl.col("aidx").cast(pl.Int32))
    sources = [cast(d) for d in (ba, bt, bt2, mf, mf2, pop, new, txt)]
    cand = pl.concat([d.select("cidx", "aidx") for d in sources]).unique()
    for d in sources:
        cand = cand.join(d, on=["cidx", "aidx"], how="left")
    cand = cand.with_columns((pl.col("ba_rank").is_not_null() | pl.col("bt_rank").is_not_null() |
                              pl.col("mf_rank").is_not_null() | pl.col("pop_rank").is_not_null()).alias("in_v1"))
    # features: identical to Week 4
    cfeat = (hist.join(cust, on="cidx", how="semi").group_by("cidx")
             .agg(pl.len().alias("c_n_all"), (cutoff_day - pl.col("day").max()).alias("c_days_since_last"))
             .join(winc.group_by("cidx").agg(pl.len().alias("c_n_12w"), pl.col("price").mean().alias("c_mean_price"),
                                             (pl.col("sales_channel_id") == 2).mean().alias("c_channel2_share"),
                                             pl.col("aidx").n_unique().alias("c_n_items_12w")), on="cidx", how="left"))
    i_sales = (recent4.group_by("aidx").agg(pl.len().alias("i_sales_4w"), pl.col("price").mean().alias("i_price_4w"),
                                            pl.col("cidx").n_unique().alias("i_buyers_4w"),
                                            (pl.col("week") == w - 1).sum().alias("i_sales_1w"))
               .join(win.group_by("aidx").agg(pl.len().alias("i_sales_12w")), on="aidx", how="left")
               .join(hist.group_by("aidx").agg((cutoff_day - pl.col("day").min()).alias("i_age_days")), on="aidx", how="left")
               .join(win.group_by(["cidx", "aidx"]).len().group_by("aidx")
                     .agg((pl.col("len") > 1).mean().alias("i_rebuy_rate")), on="aidx", how="left")
               .join(recent4.select("cidx", "aidx").unique().join(cust_static.select("cidx", "age"), on="cidx")
                     .group_by("aidx").agg(pl.col("age").mean().alias("i_buyer_age")), on="aidx", how="left")
               .join(art_static, on="aidx", how="left")
               .with_columns((pl.col("i_sales_1w") / (pl.col("i_sales_4w") / 4 + 1)).alias("i_trend")))
    if "product_type_name_code" in i_sales.columns:
        i_sales = i_sales.with_columns(
            (pl.col("i_price_4w") / pl.col("i_price_4w").median().over("product_type_name_code")).alias("i_rel_price"))
    top1000 = set(recent4.group_by("aidx").len().sort(["len", "aidx"], descending=[True, False])["aidx"].head(1000).to_list())
    cand = (cand.join(cust_static, on="cidx", how="left").join(cfeat, on="cidx", how="left")
            .join(i_sales, on="aidx", how="left")
            .with_columns((pl.col("i_price_4w") / pl.col("c_mean_price")).alias("x_price_ratio"),
                          (pl.col("age") - pl.col("i_buyer_age")).alias("x_age_gap")))
    if "product_type_name_code" in art_static.columns:
        ctype = (winc.join(art_static.select("aidx", "product_type_name_code"), on="aidx")
                 .group_by(["cidx", "product_type_name_code"]).len()
                 .with_columns((pl.col("len") / pl.col("len").sum().over("cidx")).alias("x_type_share")).drop("len"))
        cand = cand.join(ctype, on=["cidx", "product_type_name_code"], how="left") \
            .with_columns(pl.col("x_type_share").fill_null(0.0))
    crow = np.searchsorted(cust_arr, cand["cidx"].to_numpy())
    text_sim = rowwise_dot(profile, item_emb, crow, cand["aidx"].to_numpy())
    mf_score = rowwise_dot(uf, itf, cand["cidx"].to_numpy(), cand["aidx"].to_numpy())
    cand = cand.with_columns(
        pl.Series("x_text_sim", np.where(has_profile[crow], text_sim, np.nan).astype(np.float32)),
        pl.Series("x_mf_score", np.where(np.isin(cand["cidx"].to_numpy(), known), mf_score, np.nan).astype(np.float32)))
    bought = target.select("cidx", "aidx").unique().with_columns(pl.lit(1, pl.Int8).alias("label"))
    cand = cand.join(bought, on=["cidx", "aidx"], how="left").with_columns(pl.col("label").fill_null(0)).sort(["cidx", "aidx"])
    float_cols = [c for c, dt in cand.schema.items() if c not in ("cidx", "aidx", "label", "in_v1") and dt != pl.Float32]
    cand = cand.with_columns([pl.col(c).cast(pl.Float32) for c in float_cols])

    gt = target.group_by("cidx").agg(pl.col("aidx").unique().alias("items"))
    actual = {c: set(i) for c, i in zip(gt["cidx"].to_list(), gt["items"].to_list())}
    spend = {}
    for c, a, s in target.group_by(["cidx", "aidx"]).agg(pl.col("price").sum()).iter_rows():
        spend.setdefault(c, {})[a] = float(s)
    prior = keep(hist, "cidx", cust_ids).group_by("cidx").agg(pl.col("aidx").unique().alias("items"), pl.len().alias("n"))
    prior_items = {c: set(i) for c, i in zip(prior["cidx"].to_list(), prior["items"].to_list())}
    n_prior = dict(zip(prior["cidx"].to_list(), prior["n"].to_list()))
    ages = dict(cust_static.join(cust, on="cidx", how="semi").select("cidx", "age").iter_rows())
    eval_ids = cust_ids.to_list()
    n_pos = bought.height
    ctx = dict(week=w, eval_ids=eval_ids, actual=actual, spend=spend, prior_items=prior_items, fill=fill,
               top1000=top1000, n_active=len(active), active=set(act.tolist()), cutoff_day=cutoff_day,
               win_customers=set(winc["cidx"].unique().to_list()),
               history={c: group_of(n_prior.get(c, 0), HISTORY_BUCKETS) for c in eval_ids},
               age={c: group_of(ages.get(c), AGE_GROUPS) for c in eval_ids})
    recall = {"v1": float(cand.filter(pl.col("in_v1"))["label"].sum() / n_pos),
              "v2": float(cand["label"].sum() / n_pos)}
    for src, col in (("buy_again", "ba_rank"), ("bought_together", "bt_rank"), ("bought_together_30", "bt2_rank"),
                     ("matrix_factorization", "mf_rank"), ("matrix_factorization_30", "mf2_rank"),
                     ("popularity", "pop_rank"), ("new_arrivals", "new_rank"), ("text_similarity", "txt_rank")):
        recall[src] = float(cand.filter(pl.col(col).is_not_null())["label"].sum() / n_pos)
    n_v1 = int(cand["in_v1"].sum())
    print(f"week {w}: {len(eval_ids):,} customers | candidates v1 {n_v1 / len(eval_ids):.0f} -> v2 "
          f"{cand.height / len(eval_ids):.0f} per customer | recall v1 {recall['v1']:.4f} -> v2 {recall['v2']:.4f} | "
          f"{time.time() - t:.0f}s")
    return dict(cand=cand, ctx=ctx, recall=recall, per_customer={"v1": n_v1 / len(eval_ids), "v2": cand.height / len(eval_ids)})

# %% [markdown]
# ## 4. Build weeks −7 … 0
#
# Training samples keep every positive plus 15% of negatives (same hash rule as Week 4). The v1 sample is drawn
# from v1 candidates only, exactly as in Week 4, so the Week 4 result can be reproduced.

# %%
ALL_WEEKS = list(range(min(CV_WEEKS) - TRAIN_WEEKS, TEST_WEEK + 1))
WEEKS, SAMPLED = {}, {"v1": {}, "v2": {}}


def sample(c: pl.DataFrame, w: int) -> pl.DataFrame:
    pos_groups = c.filter(pl.col("label") == 1).select("cidx").unique()
    h = ((pl.col("cidx").cast(pl.Int64) * 1_000_003 + pl.col("aidx").cast(pl.Int64) * 97 + (w + 100)) % 1000)
    return (c.join(pos_groups, on="cidx", how="semi").filter((pl.col("label") == 1) | (h < int(NEG_FRAC * 1000)))
            .with_columns(pl.lit(w, pl.Int16).alias("week")))


for w in ALL_WEEKS:
    data = build_week(w)
    SAMPLED["v2"][w] = sample(data["cand"], w)
    SAMPLED["v1"][w] = sample(data["cand"].filter(pl.col("in_v1")), w)
    if w in CV_WEEKS or w == TEST_WEEK:
        WEEKS[w] = data
    del data; gc.collect()

W4_ORDER = ["ba_count", "ba_rank", "ba_days_since", "bt_score", "bt_rank", "mf_rank", "pop_rank", "age", "FN", "Active",
            "club_member_status_code", "fashion_news_frequency_code", "c_n_all", "c_days_since_last", "c_n_12w",
            "c_mean_price", "c_channel2_share", "c_n_items_12w", "i_sales_4w", "i_price_4w", "i_buyers_4w", "i_sales_1w",
            "i_sales_12w", "i_age_days", "i_rebuy_rate", "i_buyer_age", "product_type_name_code",
            "product_group_name_code", "colour_group_name_code", "department_name_code", "index_group_name_code",
            "garment_group_name_code", "i_trend", "i_rel_price", "x_price_ratio", "x_age_gap", "x_type_share",
            "x_text_sim", "x_mf_score"]
cols = WEEKS[CV_WEEKS[0]]["cand"].columns
F_V1 = [f for f in W4_ORDER if f in cols and f not in ("age", "x_age_gap", "i_buyer_age")]   # Week 4 production model
V2_SWAP = {"bt_score": "bt2_score", "bt_rank": "bt2_rank", "mf_rank": "mf2_rank"}
F_V2 = [V2_SWAP.get(f, f) for f in F_V1] + ["new_rank", "txt_rank"]
CUST_ONLY = [f for f in F_V1 if f.startswith("c_") or f in ("FN", "Active", "club_member_status_code",
                                                            "fashion_news_frequency_code")]
RESULTS["candidate_recall"] = {str(w): WEEKS[w]["recall"] for w in WEEKS}
RESULTS["candidates_per_customer"] = {str(w): WEEKS[w]["per_customer"] for w in WEEKS}
print(len(F_V1), "v1 features;", len(F_V2), "v2 features")
print("mean candidate recall, CV weeks:",
      {k: round(float(np.mean([WEEKS[w]["recall"][k] for w in CV_WEEKS])), 4) for k in WEEKS[CV_WEEKS[0]]["recall"]})
save("candidate build")

# %% [markdown]
# ## 5. Training and ranking helpers

# %%
def matrix(df: pl.DataFrame, feats: list) -> np.ndarray:
    return df.select(feats).to_numpy().astype(np.float32)


def train_model(version: str, train_weeks: list, feats: list, seed: int = SEED):
    tr = pl.concat([SAMPLED[version][w] for w in train_weeks]).sort(["week", "cidx", "aidx"])
    params = dict(objective="lambdarank", metric="map", eval_at=[K], verbosity=-1, seed=seed, deterministic=True,
                  num_threads=os.cpu_count() or 4, lambdarank_truncation_level=20, **TUNED_PARAMS)
    groups = tr.group_by(["week", "cidx"], maintain_order=True).len()["len"].to_numpy()
    dtrain = lgb.Dataset(matrix(tr, feats), tr["label"].to_numpy(), group=groups, feature_name=feats, free_raw_data=True)
    return lgb.train(params, dtrain, num_boost_round=TUNED_ROUNDS)


def complete(items: list, fill: list) -> list:
    seen, out = set(), []
    for i in list(items) + fill:
        if i not in seen:
            out.append(i); seen.add(i)
        if len(out) == K:
            break
    return out


def rank_lists(cand: pl.DataFrame, scores: np.ndarray, ctx: dict, discovery: int = 0) -> dict:
    df = cand.select("cidx", "aidx").with_columns(pl.Series("score", scores)) \
        .sort(["cidx", "score", "aidx"], descending=[False, True, False])
    lists = df.group_by("cidx", maintain_order=True).agg(pl.col("aidx").head(K + 40))
    out = {}
    for c, items in zip(lists["cidx"].to_list(), lists["aidx"].to_list()):
        if discovery:
            head = items[:K - discovery]
            tail = [i for i in items[K - discovery:] if i not in ctx["top1000"]][:discovery]
            items = head + tail + items[K - discovery:]
        out[c] = complete(items, ctx["fill"])
    return out


def rules_blend_scores(cand: pl.DataFrame) -> np.ndarray:
    return cand.select(pl.when(pl.col("ba_rank") < K).then(3000 - pl.col("ba_rank"))
                       .when(pl.col("bt_rank") < K).then(2000 - pl.col("bt_rank"))
                       .when(pl.col("pop_rank").is_not_null()).then(1000 - pl.col("pop_rank"))
                       .otherwise(0.0).alias("s"))["s"].to_numpy().astype(np.float32)


def score_fold(w: int, version: str, feats: list, seed: int = SEED):
    """Train on the 3 weeks before w, score week w. Returns (booster, candidate frame, scores)."""
    booster = train_model(version, [w - i for i in range(TRAIN_WEEKS, 0, -1)], feats, seed)
    cand = WEEKS[w]["cand"] if version == "v2" else WEEKS[w]["cand"].filter(pl.col("in_v1"))
    return booster, cand, booster.predict(matrix(cand, feats))

# %% [markdown]
# ## 6. Time-series cross-validation (4 folds)
#
# Models compared on identical customers and weeks:
# * **Rules blend** — Week 3 baseline.
# * **Ranker v1** — Week 4 production model (no age), on Week 4 candidates. Must reproduce Week 4's 0.02734.
# * **Ranker v2** — same model and settings, widened candidates. Trained with three seeds to measure stability.
# * **Ranker v2 + 2 discovery slots** — the last two positions go to the best-scoring long-tail candidates.

# %%
runs, per_cust, PREDS, MODELS = [], {}, {}, {}
for w in CV_WEEKS:
    t = time.time(); ctx = WEEKS[w]["ctx"]; cand_all = WEEKS[w]["cand"]
    cand_v1 = cand_all.filter(pl.col("in_v1"))
    variants = {"Rules blend (Week 3)": rank_lists(cand_v1, rules_blend_scores(cand_v1), ctx)}
    _, c1, s1 = score_fold(w, "v1", F_V1)
    variants["Ranker v1 (Week 4 production)"] = rank_lists(c1, s1, ctx)
    for seed in SEEDS:
        booster, c2, s2 = score_fold(w, "v2", F_V2, seed)
        variants[f"Ranker v2, seed {seed}"] = rank_lists(c2, s2, ctx)
        if seed == SEED:
            MODELS[w] = booster
            variants["Ranker v2 + discovery slots"] = rank_lists(c2, s2, ctx, discovery=DISCOVERY_SLOTS)
    for name, preds in variants.items():
        m, pc = evaluate(preds, ctx)
        runs.append({"week": w, "model": name, **m})
        per_cust[(w, name)] = pc
    PREDS[w] = {k: variants[k] for k in ("Rules blend (Week 3)", "Ranker v1 (Week 4 production)", f"Ranker v2, seed {SEED}")}
    print(f"week {w}: " + " | ".join(f"{k.split(' (')[0].replace('Ranker ', '')}: {r['map12']:.5f}"
                                      for k, r in zip(variants, runs[-len(variants):])) + f" | {time.time() - t:.0f}s")

runs_df = pl.DataFrame(runs)
metric_cols = ["map12", "hit_rate12", "precision12", "recall12", "f1_12", "ndcg12", "spend_hit_rate", "coverage",
               "long_tail_share", "repeat_share_of_hits", "new_item_recall"]
cv_summary = (runs_df.group_by("model", maintain_order=True)
              .agg([pl.col(m).mean() for m in metric_cols] + [pl.col("map12").std().alias("map12_std"),
                                                             pl.col("map12").min().alias("map12_min"),
                                                             pl.col("map12").max().alias("map12_max")]))
v1_map = cv_summary.filter(pl.col("model") == "Ranker v1 (Week 4 production)")["map12"].item()
blend_map = cv_summary.filter(pl.col("model") == "Rules blend (Week 3)")["map12"].item()
seed_maps = cv_summary.filter(pl.col("model").str.starts_with("Ranker v2, seed"))["map12"].to_list()
RESULTS["reproducibility"] = {"week4_no_age_map12": WEEK4_NO_AGE_MAP, "rerun_map12": v1_map,
                              "abs_difference": abs(v1_map - WEEK4_NO_AGE_MAP),
                              "week4_blend_map12": WEEK4_BLEND_MAP, "rerun_blend_map12": blend_map,
                              "blend_abs_difference": abs(blend_map - WEEK4_BLEND_MAP),
                              "seed_map12": dict(zip([str(s) for s in SEEDS], seed_maps)),
                              "seed_std": float(np.std(seed_maps, ddof=1)),
                              "seed_range": float(max(seed_maps) - min(seed_maps))}
with pl.Config(tbl_rows=20, tbl_cols=16, float_precision=4, tbl_width_chars=250):
    print(cv_summary)
print("reproducibility:", RESULTS["reproducibility"])
RESULTS["cv_runs"] = runs; RESULTS["cv_summary"] = cv_summary.to_dicts()
save("cross-validation")

# %% [markdown]
# ## 7. Statistical testing
#
# **Paired bootstrap (offline).** Every customer-week is scored by all models, so differences are paired.
# 1,000 resamples of customer-weeks give 95% confidence intervals for the MAP@12 lift.
#
# **Simulated A/B test.** Customers are split 50/50 by a hash of their ID (as a live test would): arm A sees
# the rules blend, arm B sees ranker v2. Welch's t-test compares AP@12, a two-proportion z-test compares hit rate,
# and a power analysis gives the customers per arm needed to detect a 5% relative lift with 80% power.
#
# **Selection rule, fixed before the test week is scored:** ship v2 only if the 95% CI of (v2 − v1) is above zero;
# otherwise ship v1.

# %%
rng = np.random.default_rng(SEED)


def pooled(name):
    return np.concatenate([per_cust[(w, name)]["ap"] for w in CV_WEEKS]), \
        np.concatenate([per_cust[(w, name)]["hit"] for w in CV_WEEKS])


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot=N_BOOT, chunk=50):
    n = len(a); diffs, lifts = [], []
    for s in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_boot - s), n), dtype=np.int32)
        ma, mb = a[idx].mean(axis=1), b[idx].mean(axis=1)
        diffs.append(mb - ma); lifts.append(mb / ma - 1)
    diffs, lifts = np.concatenate(diffs), np.concatenate(lifts)
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()), "diff": float(b.mean() - a.mean()),
            "diff_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "lift_pct": float((b.mean() / a.mean() - 1) * 100),
            "lift_ci95_pct": [float(np.percentile(lifts, 2.5) * 100), float(np.percentile(lifts, 97.5) * 100)],
            "p_value_paired_t": float(stats.ttest_rel(b, a).pvalue), "n_customer_weeks": int(n)}


blend_ap, blend_hit = pooled("Rules blend (Week 3)")
v1_ap, v1_hit = pooled("Ranker v1 (Week 4 production)")
v2_ap, v2_hit = pooled(f"Ranker v2, seed {SEED}")
disc_ap, _ = pooled("Ranker v2 + discovery slots")
tests = {"v2_vs_blend": paired_bootstrap(blend_ap, v2_ap), "v1_vs_blend": paired_bootstrap(blend_ap, v1_ap),
         "v2_vs_v1": paired_bootstrap(v1_ap, v2_ap), "discovery_vs_v2": paired_bootstrap(v2_ap, disc_ap)}

# simulated A/B: arm by hash of customer id (stable across weeks)
ids = np.concatenate([np.array(WEEKS[w]["ctx"]["eval_ids"]) for w in CV_WEEKS])
arm_b = ((ids.astype(np.int64) * 2_654_435_761) % 2**32) % 2 == 1
a_ap, b_ap, a_hit, b_hit = blend_ap[~arm_b], v2_ap[arm_b], blend_hit[~arm_b], v2_hit[arm_b]
t_res = stats.ttest_ind(b_ap, a_ap, equal_var=False)
p1, p2, n1, n2 = a_hit.mean(), b_hit.mean(), len(a_hit), len(b_hit)
pp = (a_hit.sum() + b_hit.sum()) / (n1 + n2)
z = (p2 - p1) / math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
za, zb = stats.norm.ppf(0.975), stats.norm.ppf(0.80)
d_map = 0.05 * a_ap.mean(); d_hit = 0.05 * p1
n_map = math.ceil(2 * (za + zb) ** 2 * a_ap.var(ddof=1) / d_map ** 2)
n_hit = math.ceil((za + zb) ** 2 * (p1 * (1 - p1) + (p1 + d_hit) * (1 - p1 - d_hit)) / d_hit ** 2)
ab = {"arm_a_customers": int(n1), "arm_b_customers": int(n2), "arm_a_map12": float(a_ap.mean()),
      "arm_b_map12": float(b_ap.mean()), "map_lift_pct": float((b_ap.mean() / a_ap.mean() - 1) * 100),
      "welch_t": float(t_res.statistic), "welch_p": float(t_res.pvalue),
      "arm_a_hit_rate": float(p1), "arm_b_hit_rate": float(p2), "hit_rate_diff": float(p2 - p1),
      "hit_rate_diff_ci95": [float(p2 - p1 - za * se), float(p2 - p1 + za * se)],
      "z_hit_rate": float(z), "p_hit_rate": float(2 * (1 - stats.norm.cdf(abs(z)))),
      "n_per_arm_for_5pct_map_lift": n_map, "n_per_arm_for_5pct_hit_lift": n_hit,
      "weekly_buyers_avg": float(np.mean([len(WEEKS[w]["ctx"]["eval_ids"]) for w in CV_WEEKS]))}
SELECTED = "v2" if tests["v2_vs_v1"]["diff_ci95"][0] > 0 else "v1"
RESULTS["tests"] = tests; RESULTS["ab_simulation"] = ab; RESULTS["selected_model"] = SELECTED
for k, v in tests.items():
    print(f"{k}: lift {v['lift_pct']:+.1f}% (95% CI {v['lift_ci95_pct'][0]:+.1f}% to {v['lift_ci95_pct'][1]:+.1f}%), "
          f"paired t p={v['p_value_paired_t']:.2g}")
print("A/B simulation:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in ab.items()})
print("selected model for the test week:", SELECTED)
save("statistical tests")

# %% [markdown]
# ## 8. Held-out test week (Sep 16–22, 2020) — scored once

# %%
w = TEST_WEEK; ctx = WEEKS[w]["ctx"]; cand_all = WEEKS[w]["cand"]
test_rows = []
cand_v1 = cand_all.filter(pl.col("in_v1"))
m, _ = evaluate(rank_lists(cand_v1, rules_blend_scores(cand_v1), ctx), ctx)
test_rows.append({"model": "Rules blend (Week 3)", **m})
_, c1, s1 = score_fold(w, "v1", F_V1)
m, _ = evaluate(rank_lists(c1, s1, ctx), ctx); test_rows.append({"model": "Ranker v1 (Week 4 production)", **m})
final_booster, c2, s2 = score_fold(w, "v2", F_V2)
m, _ = evaluate(rank_lists(c2, s2, ctx), ctx); test_rows.append({"model": "Ranker v2", **m})
m, _ = evaluate(rank_lists(c2, s2, ctx, discovery=DISCOVERY_SLOTS), ctx)
test_rows.append({"model": "Ranker v2 + discovery slots", **m})
test_df = pl.DataFrame(test_rows)
with pl.Config(tbl_rows=10, tbl_cols=14, float_precision=4, tbl_width_chars=250):
    print(test_df)
RESULTS["test_week"] = test_rows
save("test week")

# %% [markdown]
# ## 9. Error analysis (CV weeks, ranker v2)
#
# Every purchase in the four CV weeks is traced to one outcome: **hit** (in the top 12), **ranked too low** (a
# candidate but not in the top 12), or **not retrieved**, split by the likely cause: the item was new to the
# catalog, the item had not sold in the last 4 weeks (so it was filtered out), the customer had no purchases in the
# 12-week window, or none of the sources proposed it.

# %%
rows = []
for w in CV_WEEKS:
    ctx = WEEKS[w]["ctx"]; cand = WEEKS[w]["cand"]
    top = PREDS[w][f"Ranker v2, seed {SEED}"]
    hits = pl.DataFrame({"cidx": [c for c, l in top.items() for _ in l], "aidx": [i for l in top.values() for i in l]},
                        schema={"cidx": pl.Int32, "aidx": pl.Int32}).with_columns(pl.lit(True).alias("in_top12"))
    pur = (pl.DataFrame({"cidx": [c for c, s in ctx["actual"].items() for _ in s],
                         "aidx": [i for s in ctx["actual"].values() for i in s]}, schema={"cidx": pl.Int32, "aidx": pl.Int32})
           .join(cand.select("cidx", "aidx", "in_v1").with_columns(pl.lit(True).alias("in_v2")), on=["cidx", "aidx"], how="left")
           .join(hits.unique(), on=["cidx", "aidx"], how="left").join(first_day, on="aidx", how="left")
           .with_columns(pl.col("in_v1").fill_null(False), pl.col("in_v2").fill_null(False),
                         pl.col("in_top12").fill_null(False), pl.lit(w).alias("week")))
    prior = ctx["prior_items"]
    pur = pur.with_columns(
        pl.Series("repeat", [a in prior.get(c, ()) for c, a in zip(pur["cidx"].to_list(), pur["aidx"].to_list())]),
        pl.Series("active_item", [a in ctx["active"] for a in pur["aidx"].to_list()]),
        pl.Series("cust_in_window", [c in ctx["win_customers"] for c in pur["cidx"].to_list()]),
        pl.Series("history", [ctx["history"][c] for c in pur["cidx"].to_list()]),
        pl.Series("age_group", [ctx["age"][c] for c in pur["cidx"].to_list()]))
    pur = pur.with_columns(
        pl.when(pl.col("first_day") >= ctx["cutoff_day"]).then(pl.lit("new to catalog (first sold this week)"))
        .when(pl.col("first_day") >= ctx["cutoff_day"] - NEW_DAYS).then(pl.lit("recent launch (first sold <=14 days ago)"))
        .when(~pl.col("active_item")).then(pl.lit("inactive (no sales in last 4 weeks)"))
        .otherwise(pl.lit("established")).alias("item_status"))
    rows.append(pur)
purch = pl.concat(rows).join(art_names, on="aidx", how="left")
purch = purch.with_columns(
    pl.when(pl.col("in_top12")).then(pl.lit("1 hit (in top 12)"))
    .when(pl.col("in_v2")).then(pl.lit("2 ranked too low"))
    .when(pl.col("item_status").str.starts_with("new to catalog")).then(pl.lit("3 not retrieved: new to catalog"))
    .when(pl.col("item_status").str.starts_with("inactive")).then(pl.lit("4 not retrieved: inactive item"))
    .when(~pl.col("cust_in_window")).then(pl.lit("5 not retrieved: customer has no 12-week history"))
    .otherwise(pl.lit("6 not retrieved: no source proposed it")).alias("outcome"))
n_p = purch.height


def share_table(by: str, min_n: int = 0):
    return (purch.group_by(by).agg(pl.len().alias("purchases"), pl.col("in_top12").mean().alias("recall_top12"),
                                   pl.col("in_v2").mean().alias("candidate_recall"))
            .with_columns((pl.col("purchases") / n_p).alias("share_of_purchases"))
            .filter(pl.col("purchases") >= min_n).sort("purchases", descending=True))


outcomes = purch.group_by("outcome").len().with_columns((pl.col("len") / n_p).alias("share")).sort("outcome")
by_status = share_table("item_status"); by_repeat = share_table("repeat"); by_history = share_table("history")
by_age = share_table("age_group")
dept_col = "department_name" if "department_name" in purch.columns else "item_status"
by_dept = share_table(dept_col, min_n=max(50, int(0.005 * n_p)))
per_week = purch.group_by("week").agg(pl.col("in_top12").mean().alias("recall_top12"), pl.col("in_v2").mean().alias("candidate_recall"),
                                      (pl.col("item_status") != "established").mean().alias("share_new_or_inactive")).sort("week")
cust_hits = purch.group_by(["week", "cidx", "history"]).agg(pl.col("in_top12").any().alias("any_hit"), pl.len().alias("n_bought"))
zero_hit = {"share_customers_no_hit": float(1 - cust_hits["any_hit"].mean()),
            "by_items_bought": cust_hits.with_columns(pl.when(pl.col("n_bought") == 1).then(pl.lit("1"))
                                                      .when(pl.col("n_bought") <= 3).then(pl.lit("2-3")).otherwise(pl.lit("4+")).alias("bought"))
            .group_by("bought").agg((1 - pl.col("any_hit").mean()).alias("no_hit_share"), pl.len().alias("customers"))
            .sort("bought").to_dicts()}
# three concrete failures: established customers (10+ purchases) who bought 3+ items and got no hit
fail_ids = cust_hits.filter(~pl.col("any_hit") & (pl.col("history") == "10+") & (pl.col("n_bought") >= 3)) \
    .sort(["week", "cidx"]).head(3)
examples = []
name_col = "product_type_name" if "product_type_name" in art_names.columns else "prod_name"
for wk, c in fail_ids.select("week", "cidx").iter_rows():
    bought_types = purch.filter((pl.col("week") == wk) & (pl.col("cidx") == c))[name_col].to_list()
    rec = PREDS[wk][f"Ranker v2, seed {SEED}"][c][:6]
    rec_types = art_names.filter(pl.col("aidx").is_in(rec))[name_col].to_list()
    outc = purch.filter((pl.col("week") == wk) & (pl.col("cidx") == c))["outcome"].to_list()
    examples.append({"week": wk, "bought": bought_types, "outcomes": outc, "recommended_top6": rec_types})
with pl.Config(tbl_rows=40, float_precision=4, tbl_width_chars=200, fmt_str_lengths=60):
    for title, tbl in (("Outcome of every purchase", outcomes), ("By item status", by_status),
                       ("Repeat vs new-to-customer", by_repeat), ("By customer history", by_history),
                       ("By age group", by_age), ("By department (largest first)", by_dept), ("By week", per_week)):
        print(f"\n{title}\n", tbl)
print("\nzero-hit customers:", zero_hit)
for e in examples:
    print("failure example:", e)
RESULTS["error_analysis"] = {"purchases": n_p, "outcomes": outcomes.to_dicts(), "by_item_status": by_status.to_dicts(),
                             "by_repeat": by_repeat.to_dicts(), "by_history": by_history.to_dicts(),
                             "by_age": by_age.to_dicts(), "by_department": by_dept.to_dicts(),
                             "per_week": per_week.to_dicts(), "zero_hit": zero_hit, "examples": examples}
save("error analysis")

# %% [markdown]
# ## 10. Reliability checks
#
# 1. **Rebuild check** — week −1 is rebuilt from scratch and must match the stored candidates exactly.
# 2. **Explanation fix** — Week 4 found 17% of reasons were generic because a customer-level feature (same for
#    every item) contributed most. Reasons are now chosen only among item and customer × item features; the
#    faithfulness test is rerun.

# %%
t = time.time()
rebuilt = build_week(CV_WEEKS[-1])["cand"]
stored = WEEKS[CV_WEEKS[-1]]["cand"]
try:
    identical = rebuilt.equals(stored)
except AttributeError:
    identical = rebuilt.frame_equal(stored)
digest = lambda df: hashlib.sha256(df.hash_rows(seed=0).to_numpy().tobytes()).hexdigest()[:16]
RESULTS["rebuild_check"] = {"week": CV_WEEKS[-1], "identical": bool(identical), "rows": stored.height,
                            "digest_stored": digest(stored), "digest_rebuilt": digest(rebuilt)}
print("rebuild check:", RESULTS["rebuild_check"], f"({time.time() - t:.0f}s)")
del rebuilt; gc.collect()

# Week 4 mapping (kept to measure "before"); the fixed mapping only lets item and customer x item features
# give the reason, and names category features honestly.
REASONS_W4 = [(("ba_",), "You bought this before"), (("bt",), "Often bought together with your recent items"),
              (("x_text_sim", "x_type_share", "txt_"), "Similar to items you bought"),
              (("mf", "x_mf_score"), "Popular with shoppers like you"),
              (("i_sales", "i_trend", "pop_", "i_buyers", "i_age_days", "new_"), "Trending this week"),
              (("x_price_ratio", "i_price", "i_rel_price", "c_mean_price"), "Fits your usual price range")]
REASONS_FIXED = REASONS_W4[:5] + [(("x_price_ratio", "i_price", "i_rel_price"), "Fits your usual price range"),
                                  (("product_", "colour_", "department_", "index_", "garment_"),
                                   "Popular in this product category"),
                                  (("i_rebuy_rate",), "Shoppers often buy this again")]
GENERIC = "Matches your shopping profile"


def reason_for(f, table):
    return next((txt for keys, txt in table if any(f.startswith(k) for k in keys)), GENERIC)


w = CV_WEEKS[-1]; booster = MODELS[w]; cand = WEEKS[w]["cand"]
Xc = matrix(cand, F_V2); sc = booster.predict(Xc)
top = (cand.select("cidx", "aidx").with_row_index("row").with_columns(pl.Series("score", sc))
       .sort(["cidx", "score", "aidx"], descending=[False, True, False]).group_by("cidx", maintain_order=True).head(K))
sample_c = np.random.default_rng(SEED).permutation(top["cidx"].unique().sort().to_numpy())[:5000]
top = keep(top, "cidx", sample_c).sort(["cidx", "score", "aidx"], descending=[False, True, False])
rows_idx = top["row"].to_numpy()
contrib = booster.predict(Xc[rows_idx], pred_contrib=True)[:, :-1]
feat_arr = np.array(F_V2)
allowed = np.array([f not in CUST_ONLY for f in F_V2])
old_feat = feat_arr[contrib.argmax(axis=1)]
new_feat = feat_arr[np.where(allowed, contrib, -np.inf).argmax(axis=1)]
old_reasons = [reason_for(f, REASONS_W4) for f in old_feat]
new_reasons = [reason_for(f, REASONS_FIXED) for f in new_feat]
twelfth = dict(top.group_by("cidx").agg(pl.col("score").min()).iter_rows())
row_cidx = top["cidx"].to_numpy()


def faithfulness(feats):
    """Blank the explaining feature of every shown item; does its score fall / does it leave the top 12?"""
    X_mod = Xc[rows_idx].copy()
    X_mod[np.arange(len(rows_idx)), [F_V2.index(f) for f in feats]] = np.nan
    new_s = booster.predict(X_mod); old_s = sc[rows_idx]
    cut = np.array([twelfth[c] for c in row_cidx])
    return {"items_tested": int(len(rows_idx)), "score_dropped_share": float(np.mean(new_s < old_s)),
            "fell_out_of_top12_share": float(np.mean(new_s < cut))}


share = lambda lst: pl.DataFrame({"reason": lst}).group_by("reason").len() \
    .with_columns((pl.col("len") / len(lst)).alias("share")).sort(["share", "reason"], descending=[True, False]).to_dicts()
shap_rows = np.random.default_rng(SEED).choice(len(Xc), min(50_000, len(Xc)), replace=False)
shap_imp = sorted(zip(F_V2, np.abs(booster.predict(Xc[shap_rows], pred_contrib=True)[:, :-1]).mean(axis=0).tolist()),
                  key=lambda x: -x[1])
RESULTS["explanations"] = {"scope": "top-12 items shown to 5,000 random customers, week -1, ranker v2",
                           "reasons_before": share(old_reasons), "reasons_after": share(new_reasons),
                           "generic_share_before": float(np.mean([r == GENERIC for r in old_reasons])),
                           "generic_share_after": float(np.mean([r == GENERIC for r in new_reasons])),
                           "customer_only_feature_top_share": float(np.mean(~allowed[contrib.argmax(axis=1)])),
                           "faithfulness_before": faithfulness(old_feat), "faithfulness_after": faithfulness(new_feat),
                           "shap_top15_v2": shap_imp[:15]}
print(json.dumps({k: v for k, v in RESULTS["explanations"].items() if k != "shap_top15_v2"}, indent=1, default=str))
print("top SHAP features (v2):", [(f, round(v, 3)) for f, v in shap_imp[:10]])
save("reliability checks")

# %%
# Charts
INK, MUTED, GRID = "#1f1e1c", "#6b6a64", "#e6e5e0"
COLORS = {"Rules blend (Week 3)": "#eb6834", "Ranker v1 (Week 4 production)": "#8a8983", f"Ranker v2, seed {SEED}": "#2a78d6"}
labels = ["Aug 19-25", "Aug 26-Sep 1", "Sep 2-8", "Sep 9-15", "Test: Sep 16-22"]
fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
x = np.arange(len(labels)); bw = 0.26
test_map = {r["model"]: r["map12"] for r in test_rows}
test_map[f"Ranker v2, seed {SEED}"] = test_map.pop("Ranker v2")
for j, (name, col) in enumerate(COLORS.items()):
    vals = [r["map12"] for r in runs if r["model"] == name] + [test_map[name]]
    ax.bar(x + (j - 1) * (bw + 0.02), vals, width=bw, color=col, label=name.replace(f", seed {SEED}", ""))
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5, color=INK)
ax.set_ylabel("MAP@12", fontsize=9, color=MUTED); ax.tick_params(axis="y", colors=MUTED, labelsize=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.axvline(3.5, color="#c9c8c2", lw=1, ls="--")
ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
ax.set_title("MAP@12 by week: four CV folds and the held-out test week", loc="left", fontsize=10.5, color=INK, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT_DIR / "week6_map12_by_week.png"); plt.show()

oc = outcomes.to_dicts()
fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
names = [o["outcome"][2:] for o in oc][::-1]; vals = [o["share"] * 100 for o in oc][::-1]
cols = ["#2a78d6" if n.startswith("hit") else ("#8a8983" if n.startswith("ranked") else "#eb6834") for n in names]
ax.barh(range(len(names)), vals, color=cols, height=0.6)
for i, v in enumerate(vals):
    ax.text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=8, color=INK)
ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8.5, color=INK)
ax.set_xlabel("Share of next-week purchases (4 CV weeks)", fontsize=9, color=MUTED)
ax.tick_params(axis="x", colors=MUTED, labelsize=8); ax.tick_params(axis="y", length=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("Where purchases are lost", loc="left", fontsize=10.5, color=INK, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT_DIR / "week6_error_outcomes.png"); plt.show()
save("complete")
