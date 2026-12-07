# %% [markdown]
# # Week 4: Model Optimization — Learning-to-Rank Recommender (H&M)
#
# **Yikebali Mutalipu** · MSAI-699-B01 Capstone · University of the Cumberlands
#
# Week 3 set the bar: the **rules blend** (buy again → bought together → popularity) scored
# **MAP@12 = 0.0229** on four rolling validation weeks. This notebook tries to beat it with the
# second stage of the planned two-stage system:
#
# 1. **Candidate generation** — merge buy again, bought together, matrix factorization (ALS) and
#    popularity into one candidate list per customer, and measure how many next-week purchases it contains.
# 2. **Feature engineering** — customer, item, and customer-item features, including a text-similarity
#    feature built from product descriptions (TF-IDF + SVD, an NLP method from Jurafsky & Martin).
# 3. **Ranking model** — LightGBM LambdaRank, compared with a binary classifier, with hyperparameters tuned
#    on a separate week (Optuna, or random search if Optuna is missing).
# 4. **Experiments** — default vs. tuned, objective comparison, feature-group ablations, a model without
#    age, and a cap on repeat purchases.
# 5. **Explainability** — TreeSHAP values from LightGBM, turned into plain-language reason codes, with a
#    faithfulness test.
# 6. **Ethics checks** — accuracy by age group, popularity bias (long-tail share, coverage), repeat dependence.
#
# **Evaluation** matches Week 3 exactly: weeks Aug 19 – Sep 15, 2020, each predicted from data before it;
# Sep 16–22 stays held out. Metrics: MAP@12, hit rate@12 (accuracy), Precision@12, Recall@12, F1@12, NDCG@12,
# spend-weighted hit rate, coverage, long-tail share, repeat share of hits, new-item recall, and candidate-level
# AUC for the ranker.
#
# **How to run on Kaggle.** Open a notebook from the competition page (you must have joined the competition),
# attach the competition data (right panel → Input → + Add Input → Competitions → H&M), turn **Internet on**
# in Settings, import this file (File → Import Notebook) and choose **Run All**. Outputs land in
# `/kaggle/working/results_week4/`. Expect roughly 45–90 minutes on the free CPU tier.

# %%
# --- Setup -----------------------------------------------------------------------------------
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import importlib.util, subprocess, sys
for pkg in ("polars", "lightgbm", "implicit", "optuna"):
    if importlib.util.find_spec(pkg) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--retries", "0", "--timeout", "10", pkg],
                       check=False)

import gc, json, math, platform, time, warnings
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from implicit.als import AlternatingLeastSquares
    import implicit
    HAS_IMPLICIT = True
except ImportError:
    HAS_IMPLICIT = False
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False
warnings.filterwarnings("ignore", category=UserWarning)

print("polars", pl.__version__, "| lightgbm", lgb.__version__,
      "| implicit", implicit.__version__ if HAS_IMPLICIT else "missing (PureSVD used)",
      "| optuna", optuna.__version__ if HAS_OPTUNA else "missing (random search used)",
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
    raise FileNotFoundError(
        "H&M data not found. In Kaggle: right panel -> Input -> + Add Input -> Competitions -> "
        "'H&M Personalized Fashion Recommendations' -> Add, then rerun.")


DATA_DIR = find_data_dir()
ON_KAGGLE = str(DATA_DIR).startswith("/kaggle/")
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
OUT_DIR = Path(os.environ.get("HM_OUT_DIR", WORK_DIR / "results_week4"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

K = 12
TEST_WEEK_START = date(2020, 9, 16)      # week 0 = Sep 16-22, 2020 (held out)
EVAL_WEEKS = [-4, -3, -2, -1]            # same four validation weeks as Week 3
TRAIN_WEEKS = 3                          # each fold trains on the 3 weeks right before it
TUNE_WEEK = -5                           # hyperparameters are tuned on this week only (no overlap with evaluation)
WINDOW_WEEKS = 12                        # Week 3 result: the 12-week window wins
ACTIVE_WEEKS = 4                         # only items sold in the last 4 weeks are recommendable
FILL_WEEKS, HALF_LIFE_DAYS = 4, 7
N_BUY, N_BT, N_MF, N_POP = 20, 20, 20, 12   # candidates per source
MAX_BASKET, SEED_ITEMS = 30, 10
MF_FACTORS, MF_ITERS, MF_ALPHA = 64, 15, 40.0
TEXT_DIMS = 64                           # TF-IDF -> SVD dimensions for product text
NEG_FRAC = 0.15                          # share of negative candidates kept for training
N_TRIALS = int(os.environ.get("HM_TRIALS", 15))
REPEAT_CAP = 6                           # ethics experiment: at most 6 rebuys in a 12-item list
SEED = 42
DEFAULT_PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0)
DEFAULT_ROUNDS = 300
AGE_GROUPS = [(0, 24, "16-24"), (25, 34, "25-34"), (35, 49, "35-49"), (50, 200, "50+")]
HISTORY_BUCKETS = [(0, 0, "0"), (1, 2, "1-2"), (3, 9, "3-9"), (10, 10**9, "10+")]
print("data:", DATA_DIR.resolve(), "| results:", OUT_DIR.resolve())

# %% [markdown]
# ## 1. Load and preprocess
#
# Same preprocessing as Week 3 (integer IDs, day and week index), plus the customer and article attributes
# used as features. Categorical text columns are encoded as integer codes.

# %%
t0 = time.time()
RUN_START = t0
customers = pl.read_csv(DATA_DIR / "customers.csv", infer_schema_length=10_000)
articles = pl.read_csv(DATA_DIR / "articles.csv", schema_overrides={"article_id": pl.Int64},
                       infer_schema_length=10_000)
tx_raw = pl.read_csv(DATA_DIR / "transactions_train.csv",
                     schema_overrides={"t_dat": pl.Utf8, "customer_id": pl.Utf8, "article_id": pl.Int64,
                                       "price": pl.Float32, "sales_channel_id": pl.Int8})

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
del tx_raw; gc.collect()


def code(col: str) -> pl.Expr:
    """Integer code for a text category (missing -> -1)."""
    return pl.col(col).cast(pl.Utf8).fill_null("~missing").rank("dense").cast(pl.Int32).alias(col + "_code")


cust_static = (customers.join(cust_map, on="customer_id")
               .with_columns(pl.col("fashion_news_frequency").cast(pl.Utf8).str.to_lowercase())
               .select("cidx", pl.col("age").cast(pl.Float32), pl.col("FN").fill_null(0).cast(pl.Float32),
                       pl.col("Active").fill_null(0).cast(pl.Float32),
                       code("club_member_status"), code("fashion_news_frequency")))
cat_cols = [c for c in ("product_type_name", "product_group_name", "colour_group_name", "department_name",
                        "index_group_name", "garment_group_name") if c in articles.columns]
art_static = articles.join(art_map, on="article_id").select("aidx", *[code(c) for c in cat_cols])
print(f"{tx.height:,} transactions | {N_CUST:,} customers | {N_ART:,} articles | {time.time() - t0:.0f}s")

# %% [markdown]
# **Product-text embeddings.** Each article's name, type, colour, department, and description are joined
# into one text, turned into TF-IDF vectors (unigrams + bigrams), and compressed to 64 dimensions with
# truncated SVD (latent semantic analysis). A customer's text profile is the average embedding of their
# recent purchases; cosine similarity between profile and candidate becomes a feature.

# %%
t = time.time()
text_cols = [c for c in ("prod_name", "product_type_name", "colour_group_name", "department_name", "detail_desc")
             if c in articles.columns]
art_text = (articles.join(art_map, on="article_id").sort("aidx")
            .select(pl.concat_str([pl.col(c).cast(pl.Utf8).fill_null("") for c in text_cols], separator=" ")
                    .alias("text"))["text"].to_list())
tfidf = TfidfVectorizer(min_df=2, max_features=50_000, ngram_range=(1, 2), sublinear_tf=True)
X_text = tfidf.fit_transform(art_text)
svd = TruncatedSVD(n_components=min(TEXT_DIMS, X_text.shape[1] - 1), random_state=SEED)
item_emb = svd.fit_transform(X_text).astype(np.float32)
item_emb /= np.linalg.norm(item_emb, axis=1, keepdims=True) + 1e-9
print(f"text embeddings {item_emb.shape} | vocabulary {X_text.shape[1]:,} | "
      f"explained variance {svd.explained_variance_ratio_.sum():.2f} | {time.time() - t:.0f}s")

# %% [markdown]
# ## 2. Metrics
#
# MAP@12 uses the competition definition (as in Week 3). Hit rate@12 is the share of customers with at
# least one correct item, the closest analogue of "accuracy" for a top-12 list. F1@12 is the harmonic mean of
# each customer's precision@12 and recall@12. Long-tail share is the share of recommended slots filled by items
# outside the 1,000 best sellers of the last four weeks.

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


assert apk({1, 2}, [1, 2]) == 1.0 and apk({1, 2}, [3, 1]) == 0.25 and ndcgk({1}, [1]) == 1.0


def keep(df: pl.DataFrame, col: str, values) -> pl.DataFrame:
    vals = pl.DataFrame({col: pl.Series(values).cast(df.schema[col])}).unique()
    return df.join(vals, on=col, how="semi")


def group_of(value, table):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "unknown"
    return next((lbl for lo, hi, lbl in table if lo <= value <= hi), "unknown")


def evaluate(preds: dict, ctx: dict, with_groups: bool = False):
    aps, precs, recs, f1s, ndcgs, hit_any = [], [], [], [], [], []
    hit_spend = total_spend = 0.0
    rep_hits = new_hits = new_bought = slots = tail_slots = 0
    recommended, by_group = set(), {}
    for c in ctx["eval_ids"]:
        p = preds.get(c, [])[:K]
        a = ctx["actual"][c]
        prior = ctx["prior_items"].get(c, set())
        hits = a.intersection(p)
        ap = apk(a, p)
        pr, rc = len(hits) / K, len(hits) / len(a)
        aps.append(ap); precs.append(pr); recs.append(rc); ndcgs.append(ndcgk(a, p))
        f1s.append(2 * pr * rc / (pr + rc) if hits else 0.0); hit_any.append(1.0 if hits else 0.0)
        sp_c = ctx["spend"][c]
        total_spend += sum(sp_c.values()); hit_spend += sum(sp_c[i] for i in hits)
        rep_hits += len(hits & prior); new_hits += len(hits - prior); new_bought += len(a - prior)
        recommended.update(p); slots += len(p); tail_slots += sum(1 for i in p if i not in ctx["top1000"])
        if with_groups:
            for gname in ("history", "age"):
                by_group.setdefault((gname, ctx[gname][c]), []).append(ap)
    n_hits = rep_hits + new_hits
    m = {"map12": float(np.mean(aps)), "hit_rate12": float(np.mean(hit_any)),
         "precision12": float(np.mean(precs)), "recall12": float(np.mean(recs)), "f1_12": float(np.mean(f1s)),
         "ndcg12": float(np.mean(ndcgs)), "spend_hit_rate": hit_spend / total_spend if total_spend else 0.0,
         "coverage": len(recommended) / max(ctx["n_active"], 1), "long_tail_share": tail_slots / max(slots, 1),
         "repeat_share_of_hits": rep_hits / n_hits if n_hits else 0.0,
         "new_item_recall": new_hits / new_bought if new_bought else 0.0, "customers": len(ctx["eval_ids"])}
    groups = {f"{g}:{lbl}": {"map12": float(np.mean(v)), "customers": len(v)} for (g, lbl), v in by_group.items()}
    return m, groups

# %% [markdown]
# ## 3. Candidates and features for one week
#
# For a target week *w*, everything is computed from purchases **before** *w* (a check stops the run otherwise).
# Customers scored are those who bought in week *w*, as in Week 3.
#
# | Group | Features |
# |---|---|
# | Candidate scores | source flags and ranks; buy-again count and days since; bought-together score; MF score; popularity rank |
# | Item | sales last 1/4/12 weeks, trend, item age, price, relative price within product type, buyers, rebuy rate, mean buyer age, category codes |
# | Customer | age, newsletter flags, club and news codes, purchases (all / 12 weeks), days since last purchase, mean price, channel-2 share, distinct items |
# | Customer × item | text similarity, product-type share, price ratio, age gap to the item's buyers |

# %%
def decayed_counts(df: pl.DataFrame, cutoff_day: int) -> pl.DataFrame:
    age = (cutoff_day - pl.col("day") - 1).cast(pl.Float64)
    return (df.with_columns((0.5 ** (age / HALF_LIFE_DAYS)).alias("w")).group_by("aidx")
            .agg(pl.col("w").sum().alias("score")).sort(["score", "aidx"], descending=[True, False]))


def fit_mf(win: pl.DataFrame):
    """User and item factors from ALS (implicit) or, without implicit, PureSVD."""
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
        uf, itf = (U * S).astype(np.float32), VT.T.astype(np.float32)
    return uf.astype(np.float32), itf.astype(np.float32), set(counts["cidx"].unique().to_list())


def rowwise_dot(A: np.ndarray, B: np.ndarray, rows_a: np.ndarray, rows_b: np.ndarray, chunk=1_000_000):
    out = np.empty(len(rows_a), dtype=np.float32)
    for s in range(0, len(rows_a), chunk):
        out[s:s + chunk] = np.einsum("ij,ij->i", A[rows_a[s:s + chunk]], B[rows_b[s:s + chunk]])
    return out


def build_week(w: int) -> dict:
    """Candidates, features and labels for target week w, using only data before w."""
    t = time.time()
    hist = tx.filter(pl.col("week") < w)
    assert hist["week"].max() < w
    win = hist.filter(pl.col("week") >= w - WINDOW_WEEKS)
    target = tx.filter(pl.col("week") == w)
    cust = target.select("cidx").unique().sort("cidx")
    cust_ids = cust["cidx"]
    cutoff_day = w * 7
    recent4 = hist.filter(pl.col("week") >= w - ACTIVE_WEEKS)
    active = recent4["aidx"].unique()
    fill = decayed_counts(hist.filter(pl.col("week") >= w - FILL_WEEKS), cutoff_day)["aidx"].head(200).to_list()
    winc = keep(win, "cidx", cust_ids)

    # --- source 1: buy again
    ba = (keep(winc, "aidx", active).group_by(["cidx", "aidx"])
          .agg(pl.col("day").max().alias("last"), pl.len().alias("ba_count"))
          .sort(["cidx", "last", "ba_count", "aidx"], descending=[False, True, True, False])
          .with_columns(pl.int_range(pl.len()).over("cidx").alias("ba_rank"))
          .filter(pl.col("ba_rank") < N_BUY)
          .with_columns((cutoff_day - pl.col("last")).alias("ba_days_since")).drop("last"))
    # --- source 2: bought together (same basket, last 10 distinct items as seeds)
    seeds = (winc.group_by(["cidx", "aidx"]).agg(pl.col("day").max().alias("last"))
             .sort(["cidx", "last", "aidx"], descending=[False, True, False])
             .group_by("cidx", maintain_order=True).agg(pl.col("aidx").head(SEED_ITEMS))
             .explode("aidx").with_columns(pl.int_range(pl.len()).over("cidx").alias("srank")))
    baskets = win.select("cidx", "day", "aidx").unique()
    sizes = baskets.group_by(["cidx", "day"]).len().filter(pl.col("len") <= MAX_BASKET).drop("len")
    baskets = baskets.join(sizes, on=["cidx", "day"], how="semi")
    left = keep(baskets, "aidx", seeds["aidx"].unique())
    right = keep(baskets, "aidx", active).rename({"aidx": "cand"})
    pairs = (left.join(right, on=["cidx", "day"]).filter(pl.col("aidx") != pl.col("cand"))
             .group_by(["aidx", "cand"]).len().sort(["aidx", "len", "cand"], descending=[False, True, False])
             .group_by("aidx", maintain_order=True).head(N_BT))
    bt = (seeds.join(pairs, on="aidx").with_columns((pl.col("len") / (pl.col("srank") + 1)).alias("s"))
          .join(seeds.select("cidx", pl.col("aidx").alias("cand")), on=["cidx", "cand"], how="anti")
          .group_by(["cidx", "cand"]).agg(pl.col("s").sum().alias("bt_score"))
          .sort(["cidx", "bt_score", "cand"], descending=[False, True, False])
          .with_columns(pl.int_range(pl.len()).over("cidx").alias("bt_rank"))
          .filter(pl.col("bt_rank") < N_BT).rename({"cand": "aidx"}))
    # --- source 3: matrix factorization
    uf, itf, mf_users = fit_mf(win)
    act = np.sort(active.to_numpy()).astype(np.int32)
    known = np.array(sorted(set(cust_ids.to_list()) & mf_users), dtype=np.int32)
    mf_rows = []
    for s in range(0, len(known), 5_000):
        b = known[s:s + 5_000]
        scores = uf[b] @ itf[act].T
        top = np.argpartition(-scores, N_MF, axis=1)[:, :N_MF] if scores.shape[1] > N_MF else \
            np.tile(np.arange(scores.shape[1]), (len(b), 1))
        order = np.take_along_axis(scores, top, axis=1).argsort(axis=1)[:, ::-1]
        ranked = act[np.take_along_axis(top, order, axis=1)]
        mf_rows.append(pl.DataFrame({"cidx": np.repeat(b, ranked.shape[1]), "aidx": ranked.ravel().astype(np.int32),
                                     "mf_rank": np.tile(np.arange(ranked.shape[1]), len(b))}))
    mf = (pl.concat(mf_rows) if mf_rows else pl.DataFrame(schema={"cidx": pl.Int32, "aidx": pl.Int32, "mf_rank": pl.Int64})) \
        .with_columns(pl.col("cidx").cast(pl.Int32), pl.col("aidx").cast(pl.Int32))
    # --- source 4: popularity
    pop_items = fill[:N_POP]                      # same trending list as the fallback fill (Kaggle-run version)
    pop = cust.join(pl.DataFrame({"aidx": pl.Series(pop_items, dtype=pl.Int32),
                                  "pop_rank": list(range(len(pop_items)))}), how="cross")

    # --- union + source features
    cast = lambda df: df.with_columns(pl.col("cidx").cast(pl.Int32), pl.col("aidx").cast(pl.Int32))
    ba, bt, mf, pop = cast(ba), cast(bt), cast(mf), cast(pop)
    cand = pl.concat([d.select("cidx", "aidx") for d in (ba, bt, mf, pop)]).unique()
    cand = (cand.join(ba, on=["cidx", "aidx"], how="left").join(bt, on=["cidx", "aidx"], how="left")
            .join(mf, on=["cidx", "aidx"], how="left").join(pop, on=["cidx", "aidx"], how="left"))

    # --- customer features
    cfeat = (hist.join(cust, on="cidx", how="semi").group_by("cidx")
             .agg(pl.len().alias("c_n_all"), (cutoff_day - pl.col("day").max()).alias("c_days_since_last"))
             .join(winc.group_by("cidx").agg(pl.len().alias("c_n_12w"), pl.col("price").mean().alias("c_mean_price"),
                                             (pl.col("sales_channel_id") == 2).mean().alias("c_channel2_share"),
                                             pl.col("aidx").n_unique().alias("c_n_items_12w")), on="cidx", how="left"))
    # --- item features
    i_sales = (recent4.group_by("aidx").agg(pl.len().alias("i_sales_4w"), pl.col("price").mean().alias("i_price_4w"),
                                            pl.col("cidx").n_unique().alias("i_buyers_4w"),
                                            (pl.col("week") == w - 1).sum().alias("i_sales_1w"))
               .join(win.group_by("aidx").agg(pl.len().alias("i_sales_12w")), on="aidx", how="left")
               .join(hist.group_by("aidx").agg((cutoff_day - pl.col("day").min()).alias("i_age_days")), on="aidx",
                     how="left")
               .join(win.group_by(["cidx", "aidx"]).len().group_by("aidx")
                     .agg((pl.col("len") > 1).mean().alias("i_rebuy_rate")), on="aidx", how="left")
               .join(recent4.select("cidx", "aidx").unique().join(cust_static.select("cidx", "age"), on="cidx")
                     .group_by("aidx").agg(pl.col("age").mean().alias("i_buyer_age")), on="aidx", how="left")
               .join(art_static, on="aidx", how="left")
               .with_columns((pl.col("i_sales_1w") / (pl.col("i_sales_4w") / 4 + 1)).alias("i_trend")))
    if "product_type_name_code" in i_sales.columns:
        i_sales = i_sales.with_columns(
            (pl.col("i_price_4w") / pl.col("i_price_4w").median().over("product_type_name_code")).alias("i_rel_price"))
    top1000 = set(recent4.group_by("aidx").len().sort(["len", "aidx"], descending=[True, False])["aidx"]
                  .head(1000).to_list())
    # --- customer x item features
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
    # text profile = mean embedding of the customer's recent distinct items
    prof_items = (seeds.select("cidx", "aidx"))
    cust_arr = cust_ids.to_numpy()                # sorted, unique: row lookup by binary search
    n_rows = len(cust_arr)
    if prof_items.height:
        r = np.searchsorted(cust_arr, prof_items["cidx"].to_numpy())
        P = sp.csr_matrix((np.ones(len(r), np.float32), (r, prof_items["aidx"].to_numpy())), shape=(n_rows, N_ART))
        P = sp.diags(1.0 / np.maximum(np.asarray(P.sum(axis=1)).ravel(), 1)) @ P
        profile = np.asarray(P @ item_emb, dtype=np.float32)
        profile /= np.linalg.norm(profile, axis=1, keepdims=True) + 1e-9
    else:
        profile = np.zeros((n_rows, item_emb.shape[1]), np.float32)
    crow = np.searchsorted(cust_arr, cand["cidx"].to_numpy())
    has_prof = np.asarray(np.abs(profile).sum(axis=1) > 0)[crow]
    text_sim = rowwise_dot(profile, item_emb, crow, cand["aidx"].to_numpy())
    mf_score = rowwise_dot(uf, itf, cand["cidx"].to_numpy(), cand["aidx"].to_numpy())
    mf_known = np.isin(cand["cidx"].to_numpy(), known)
    cand = cand.with_columns(pl.Series("x_text_sim", np.where(has_prof, text_sim, np.nan).astype(np.float32)),
                             pl.Series("x_mf_score", np.where(mf_known, mf_score, np.nan).astype(np.float32)))
    # --- labels
    bought = target.select("cidx", "aidx").unique().with_columns(pl.lit(1, pl.Int8).alias("label"))
    cand = cand.join(bought, on=["cidx", "aidx"], how="left").with_columns(pl.col("label").fill_null(0)) \
        .sort(["cidx", "aidx"])
    float_cols = [c for c, dt in cand.schema.items() if c not in ("cidx", "aidx", "label") and dt != pl.Float32]
    cand = cand.with_columns([pl.col(c).cast(pl.Float32) for c in float_cols])

    # --- evaluation context (same definitions as Week 3)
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
               top1000=top1000, n_active=len(active),
               history={c: group_of(n_prior.get(c, 0), HISTORY_BUCKETS) for c in eval_ids},
               age={c: group_of(ages.get(c), AGE_GROUPS) for c in eval_ids})
    recall = {"union": cand["label"].sum() / n_pos}
    for src, col in (("buy_again", "ba_rank"), ("bought_together", "bt_rank"), ("matrix_factorization", "mf_rank"),
                     ("popularity", "pop_rank")):
        recall[src] = cand.filter(pl.col(col).is_not_null())["label"].sum() / n_pos
    print(f"week {w}: {len(eval_ids):,} customers | {cand.height:,} candidates "
          f"({cand.height / len(eval_ids):.0f} per customer) | candidate recall {recall['union']:.3f} | "
          f"{time.time() - t:.0f}s")
    return dict(cand=cand, ctx=ctx, recall=recall, per_customer=cand.height / len(eval_ids))

# %% [markdown]
# ## 4. Build all weeks
#
# Weeks −8 to −1: weeks −8…−6 train the tuning model, week −5 tunes it, and each evaluation week *w* is scored
# by a model trained on weeks *w*−3 … *w*−1. Training weeks keep every positive and 15% of negatives
# (LambdaRank ignores customers with no positive anyway).

# %%
ALL_WEEKS = sorted(set(range(min(EVAL_WEEKS) - TRAIN_WEEKS, max(EVAL_WEEKS) + 1)) |
                   set(range(TUNE_WEEK - TRAIN_WEEKS, TUNE_WEEK + 1)))
WEEKS, SAMPLED = {}, {}
for w in ALL_WEEKS:
    data = build_week(w)
    c = data["cand"]
    pos_groups = c.filter(pl.col("label") == 1).select("cidx").unique()
    h = ((pl.col("cidx").cast(pl.Int64) * 1_000_003 + pl.col("aidx").cast(pl.Int64) * 97 + (w + 100)) % 1000)
    SAMPLED[w] = (c.join(pos_groups, on="cidx", how="semi")
                  .filter((pl.col("label") == 1) | (h < int(NEG_FRAC * 1000)))
                  .with_columns(pl.lit(w, pl.Int16).alias("week")))
    if w in EVAL_WEEKS or w == TUNE_WEEK:
        WEEKS[w] = data
    else:
        del data
    gc.collect()

FEATURES_ALL = [c for c in WEEKS[EVAL_WEEKS[0]]["cand"].columns if c not in ("cidx", "aidx", "label")]
SCORE_F = [c for c in FEATURES_ALL if c.startswith(("ba_", "bt_", "mf_", "pop_")) or c == "x_mf_score"]
ITEM_F = [c for c in FEATURES_ALL if c.startswith("i_") or c.endswith("_code") and not c.startswith(("club", "fashion"))]
CUST_F = [c for c in FEATURES_ALL if c.startswith("c_") or c in ("age", "FN", "Active", "club_member_status_code",
                                                                     "fashion_news_frequency_code")]
CROSS_F = [c for c in FEATURES_ALL if c.startswith("x_") and c != "x_mf_score"]
assert set(SCORE_F + ITEM_F + CUST_F + CROSS_F) == set(FEATURES_ALL), set(FEATURES_ALL) - set(SCORE_F + ITEM_F + CUST_F + CROSS_F)
print(len(FEATURES_ALL), "features:", FEATURES_ALL)
candidate_recall = {w: WEEKS[w]["recall"] for w in EVAL_WEEKS}
print("candidate recall by source (eval weeks, mean):",
      {k: round(float(np.mean([candidate_recall[w][k] for w in EVAL_WEEKS])), 4) for k in candidate_recall[EVAL_WEEKS[0]]})

# %% [markdown]
# ## 5. Training helpers

# %%
def matrix(df: pl.DataFrame, feats: list) -> np.ndarray:
    return df.select(feats).to_numpy().astype(np.float32)


def train_model(train_weeks: list, feats: list, params: dict, rounds: int, objective="lambdarank",
                valid: pl.DataFrame | None = None):
    tr = pl.concat([SAMPLED[w] for w in train_weeks]).sort(["week", "cidx", "aidx"])
    base = dict(objective=objective, metric="map" if objective == "lambdarank" else "auc", eval_at=[K],
                verbosity=-1, seed=SEED, deterministic=True, num_threads=os.cpu_count() or 4)
    if objective == "lambdarank":
        base["lambdarank_truncation_level"] = 20
    groups = tr.group_by(["week", "cidx"], maintain_order=True).len()["len"].to_numpy()
    dtrain = lgb.Dataset(matrix(tr, feats), tr["label"].to_numpy(), group=groups if objective == "lambdarank" else None,
                         feature_name=feats, free_raw_data=True)
    callbacks, valid_sets = [], []
    if valid is not None:
        vg = valid.group_by(["cidx"], maintain_order=True).len()["len"].to_numpy()
        valid_sets = [lgb.Dataset(matrix(valid, feats), valid["label"].to_numpy(),
                                  group=vg if objective == "lambdarank" else None, reference=dtrain)]
        callbacks = [lgb.early_stopping(30, verbose=False)]
    booster = lgb.train({**base, **params}, dtrain, num_boost_round=rounds, valid_sets=valid_sets, callbacks=callbacks)
    return booster


def rank_lists(cand: pl.DataFrame, scores: np.ndarray, fill: list, repeat_cap: int | None = None) -> dict:
    df = cand.select("cidx", "aidx", "ba_rank").with_columns(pl.Series("score", scores)) \
        .sort(["cidx", "score", "aidx"], descending=[False, True, False])
    if repeat_cap is not None:
        df = df.with_columns(pl.col("ba_rank").is_not_null().cast(pl.Int32).cum_sum().over("cidx").alias("n_rep")) \
            .filter(pl.col("ba_rank").is_null() | (pl.col("n_rep") <= repeat_cap))
    lists = df.group_by("cidx", maintain_order=True).agg(pl.col("aidx").head(K))
    out = {}
    for c, items in zip(lists["cidx"].to_list(), lists["aidx"].to_list()):
        seen, lst = set(), []
        for i in items + fill:
            if i not in seen:
                lst.append(i); seen.add(i)
            if len(lst) == K:
                break
        out[c] = lst
    return out


def rules_blend_scores(cand: pl.DataFrame) -> np.ndarray:
    """Week 3 best baseline expressed as a score: rebuys (by recency), then bought together, then popularity."""
    s = cand.select(pl.when(pl.col("ba_rank") < K).then(3000 - pl.col("ba_rank"))
                    .when(pl.col("bt_rank") < K).then(2000 - pl.col("bt_rank"))
                    .when(pl.col("pop_rank").is_not_null()).then(1000 - pl.col("pop_rank"))
                    .otherwise(0.0).alias("s"))["s"]
    return s.to_numpy().astype(np.float32)

# %% [markdown]
# ## 6. Hyperparameter tuning (week −5 only)
#
# Search space: learning rate, leaves, minimum leaf size, feature and bagging fractions, L2 penalty. Each trial
# trains on weeks −8…−6 with early stopping and is scored by MAP@12 on the full week −5 candidate set.
# The evaluation weeks are never used here, so the tuned model's results below are not optimistically biased.

# %%
tune_train = [TUNE_WEEK - i for i in range(TRAIN_WEEKS, 0, -1)]
tune_valid_sampled = SAMPLED[TUNE_WEEK].sort(["cidx", "aidx"])
tune_data = WEEKS[TUNE_WEEK]
tune_X = matrix(tune_data["cand"], FEATURES_ALL)
trials = []


def run_trial(params: dict) -> tuple[float, int]:
    booster = train_model(tune_train, FEATURES_ALL, params, rounds=600, valid=tune_valid_sampled)
    preds = rank_lists(tune_data["cand"], booster.predict(tune_X, num_iteration=booster.best_iteration),
                       tune_data["ctx"]["fill"])
    m, _ = evaluate(preds, tune_data["ctx"])
    trials.append({**params, "map12": m["map12"], "rounds": booster.best_iteration})
    return m["map12"], booster.best_iteration


t = time.time()
default_map, default_iter = run_trial(DEFAULT_PARAMS)
print(f"default params on tune week: MAP@12 {default_map:.5f} ({default_iter} rounds)")
if HAS_OPTUNA:
    def objective(trial):
        p = dict(learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                 num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
                 min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 20, 500, log=True),
                 feature_fraction=trial.suggest_float("feature_fraction", 0.5, 1.0),
                 bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0), bagging_freq=1,
                 lambda_l2=trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True))
        return run_trial(p)[0]
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.enqueue_trial({k: v for k, v in DEFAULT_PARAMS.items() if k != "bagging_freq"})
    study.optimize(objective, n_trials=N_TRIALS)
    TUNER = "Optuna TPE"
else:
    rng = np.random.default_rng(SEED)
    for _ in range(N_TRIALS):
        run_trial(dict(learning_rate=float(np.exp(rng.uniform(np.log(0.02), np.log(0.2)))),
                       num_leaves=int(np.exp(rng.uniform(np.log(15), np.log(255)))),
                       min_data_in_leaf=int(np.exp(rng.uniform(np.log(20), np.log(500)))),
                       feature_fraction=float(rng.uniform(0.5, 1.0)), bagging_fraction=float(rng.uniform(0.5, 1.0)),
                       bagging_freq=1, lambda_l2=float(np.exp(rng.uniform(np.log(1e-3), np.log(10))))))
    TUNER = "random search"
best_trial = max(trials, key=lambda r: r["map12"])
TUNED_PARAMS = {k: best_trial[k] for k in DEFAULT_PARAMS if k in best_trial}
TUNED_PARAMS["bagging_freq"] = 1
TUNED_ROUNDS = max(int(best_trial["rounds"] or DEFAULT_ROUNDS), 20)
print(f"{TUNER}: {len(trials)} trials in {time.time() - t:.0f}s | best tune-week MAP@12 {best_trial['map12']:.5f} "
      f"vs default {default_map:.5f} | rounds {TUNED_ROUNDS}\n", TUNED_PARAMS)

# %% [markdown]
# ## 7. Experiments on the four evaluation weeks

# %%
NO_AGE = [f for f in FEATURES_ALL if f not in ("age", "x_age_gap", "i_buyer_age")]
EXPERIMENTS = {
    # name: (features, params, rounds, objective, repeat_cap)
    "LambdaRank, default params": (FEATURES_ALL, DEFAULT_PARAMS, DEFAULT_ROUNDS, "lambdarank", None),
    "LambdaRank, tuned (final)": (FEATURES_ALL, TUNED_PARAMS, TUNED_ROUNDS, "lambdarank", None),
    "Binary classifier, tuned": (FEATURES_ALL, TUNED_PARAMS, TUNED_ROUNDS, "binary", None),
    "Ablation: candidate scores only": (SCORE_F, TUNED_PARAMS, TUNED_ROUNDS, "lambdarank", None),
    "Ablation: + item features": (SCORE_F + ITEM_F, TUNED_PARAMS, TUNED_ROUNDS, "lambdarank", None),
    "Ablation: + customer features": (SCORE_F + ITEM_F + CUST_F, TUNED_PARAMS, TUNED_ROUNDS, "lambdarank", None),
    "Fairness: tuned, without age": (NO_AGE, TUNED_PARAMS, TUNED_ROUNDS, "lambdarank", None),
}
runs, group_rows, cand_metrics, final_models = [], [], [], {}
for w in EVAL_WEEKS:
    data = WEEKS[w]; cand, ctx = data["cand"], data["ctx"]
    train_weeks = [w - i for i in range(TRAIN_WEEKS, 0, -1)]
    t = time.time()
    m, g = evaluate(rank_lists(cand, rules_blend_scores(cand), ctx["fill"]), ctx, with_groups=True)
    runs.append({"week": w, "experiment": "Week 3 best: rules blend", **m})
    group_rows += [{"week": w, "experiment": "Week 3 best: rules blend", "group": k, **v} for k, v in g.items()]
    for name, (feats, params, rounds, obj, cap) in EXPERIMENTS.items():
        booster = train_model(train_weeks, feats, params, rounds, objective=obj)
        scores = booster.predict(matrix(cand, feats))
        m, g = evaluate(rank_lists(cand, scores, ctx["fill"]), ctx, with_groups=True)
        runs.append({"week": w, "experiment": name, **m})
        group_rows += [{"week": w, "experiment": name, "group": k, **v} for k, v in g.items()]
        y = cand["label"].to_numpy()
        cand_metrics.append({"week": w, "experiment": name, "auc": float(roc_auc_score(y, scores)),
                             "avg_precision": float(average_precision_score(y, scores))})
        if name == "LambdaRank, tuned (final)":
            final_models[w] = booster
            m, g = evaluate(rank_lists(cand, scores, ctx["fill"], repeat_cap=REPEAT_CAP), ctx, with_groups=True)
            cap_name = f"Ethics: tuned, max {REPEAT_CAP} rebuys per list"
            runs.append({"week": w, "experiment": cap_name, **m})
            group_rows += [{"week": w, "experiment": cap_name, "group": k, **v} for k, v in g.items()]
    print(f"week {w}: {len(EXPERIMENTS) + 2} experiments in {time.time() - t:.0f}s | "
          f"blend {runs[-len(EXPERIMENTS) - 2]['map12']:.5f} | tuned ranker "
          f"{[r['map12'] for r in runs if r['week'] == w and r['experiment'] == 'LambdaRank, tuned (final)'][0]:.5f}")

# %% [markdown]
# ## 8. Results

# %%
runs_df = pl.DataFrame(runs)
metric_cols = ["map12", "hit_rate12", "precision12", "recall12", "f1_12", "ndcg12", "spend_hit_rate", "coverage",
               "long_tail_share", "repeat_share_of_hits", "new_item_recall"]
order = ["Week 3 best: rules blend"] + list(EXPERIMENTS) + [f"Ethics: tuned, max {REPEAT_CAP} rebuys per list"]
summary = (runs_df.group_by("experiment")
           .agg([pl.col(m).mean() for m in metric_cols] + [pl.col("map12").std().alias("map12_std")])
           .join(pl.DataFrame({"experiment": order, "order": list(range(len(order)))}), on="experiment")
           .sort("order").drop("order"))
base_map = summary.filter(pl.col("experiment") == "Week 3 best: rules blend")["map12"].item()
summary = summary.with_columns(((pl.col("map12") / base_map - 1) * 100).round(1).alias("map12_change_pct"))
wins = (runs_df.filter(pl.col("experiment") == "LambdaRank, tuned (final)").select("week", pl.col("map12").alias("r"))
        .join(runs_df.filter(pl.col("experiment") == "Week 3 best: rules blend").select("week", pl.col("map12").alias("b")),
              on="week"))
weeks_won = int((wins["r"] > wins["b"]).sum())
cand_df = pl.DataFrame(cand_metrics).group_by("experiment").agg(pl.col("auc").mean(), pl.col("avg_precision").mean())
groups_df = (pl.DataFrame(group_rows).group_by(["experiment", "group"])
             .agg(pl.col("map12").mean(), pl.col("customers").mean().round(0)).sort(["experiment", "group"]))
with pl.Config(tbl_rows=20, tbl_cols=16, float_precision=4, tbl_width_chars=250):
    print(summary)
    print(cand_df.sort("auc", descending=True))
    print(f"tuned ranker beats the rules blend in {weeks_won} of {len(EVAL_WEEKS)} weeks")
    print(groups_df.filter(pl.col("experiment").is_in(["Week 3 best: rules blend", "LambdaRank, tuned (final)",
                                                      "Fairness: tuned, without age"])))

# save the core results now, so a failure in the SHAP stage cannot lose them
core = {"summary": summary.to_dicts(), "candidate_level": cand_df.to_dicts(), "groups": groups_df.to_dicts(),
        "weeks_won_vs_blend": weeks_won, "candidate_recall": {str(w): v for w, v in candidate_recall.items()},
        "tuning": {"default_map12_tune_week": default_map, "best": best_trial, "tuned_params": TUNED_PARAMS,
                   "rounds": TUNED_ROUNDS, "trials": trials}, "runs": runs}
(OUT_DIR / "week4_results_core.json").write_text(json.dumps(core, indent=2, default=str))
print("saved", OUT_DIR / "week4_results_core.json")

# %% [markdown]
# ## 9. Explainability: SHAP reason codes
#
# LightGBM computes exact TreeSHAP values (`pred_contrib=True`; Lundberg et al., 2020) for the final model on the
# last evaluation week. Global importance is the mean |SHAP| per feature. For each recommended item, the feature
# with the largest positive contribution is mapped to a plain-language reason. **Faithfulness test:** blank out
# that feature (set it to missing) and re-score; a faithful reason should lower the item's score.

# %%
REASONS = [  # (feature prefix or name, reason text) -- first match wins
    (("ba_",), "You bought this before"),
    (("bt_",), "Often bought together with your recent items"),
    (("x_text_sim", "x_type_share"), "Similar to items you bought"),
    (("mf_", "x_mf_score"), "Popular with shoppers like you"),
    (("i_sales", "i_trend", "pop_", "i_buyers", "i_age_days"), "Trending this week"),
    (("x_price_ratio", "i_price", "i_rel_price", "c_mean_price"), "Fits your usual price range"),
]


def reason_for(feature: str) -> str:
    for keys, text in REASONS:
        if any(feature.startswith(k) for k in keys):
            return text
    return "Matches your shopping profile"


w_last = EVAL_WEEKS[-1]
per_customer = {w: WEEKS[w]["per_customer"] for w in EVAL_WEEKS}
SAMPLED.clear()                                   # free training samples and other weeks before SHAP (memory)
for w in [w for w in WEEKS if w != w_last]:
    WEEKS[w]["cand"] = None
gc.collect()
booster = final_models[w_last]
cand = WEEKS[w_last]["cand"]
Xc = matrix(cand, FEATURES_ALL)
rng = np.random.default_rng(SEED)
sample_idx = rng.choice(len(cand), size=min(50_000, len(cand)), replace=False)
contrib = booster.predict(Xc[sample_idx], pred_contrib=True)[:, :-1]       # last column = expected value
shap_importance = sorted(zip(FEATURES_ALL, np.abs(contrib).mean(axis=0).tolist()), key=lambda x: -x[1])

# reasons for the top-12 lists of up to 5,000 customers
scores = booster.predict(Xc)
top = (cand.select("cidx", "aidx").with_row_index("row").with_columns(pl.Series("score", scores))
       .sort(["cidx", "score", "aidx"], descending=[False, True, False])
       .group_by("cidx", maintain_order=True).head(K))
keep_c = sorted(top["cidx"].unique().to_list())[:5000]
top = keep(top, "cidx", keep_c)
rows = top["row"].to_numpy()
contrib_top = booster.predict(Xc[rows], pred_contrib=True)[:, :-1]
best_feat = np.array(FEATURES_ALL)[contrib_top.argmax(axis=1)]
reasons = [reason_for(f) for f in best_feat]
reason_share = pl.DataFrame({"reason": reasons}).group_by("reason").len() \
    .with_columns((pl.col("len") / len(reasons)).alias("share")).sort("share", descending=True)

# faithfulness: blank the top feature of each customer's #1 item and re-score
first = top.group_by("cidx", maintain_order=True).first()
r1 = first["row"].to_numpy()
pos_in_top = {r: i for i, r in enumerate(rows)}
X_mod = Xc[r1].copy()
for j, r in enumerate(r1):
    X_mod[j, FEATURES_ALL.index(best_feat[pos_in_top[r]])] = np.nan
new_s, old_s = booster.predict(X_mod), scores[r1]
twelfth = top.group_by("cidx", maintain_order=True).agg(pl.col("score").min())["score"].to_numpy()
faithfulness = {"items_tested": int(len(r1)), "score_dropped_share": float(np.mean(new_s < old_s)),
                "fell_out_of_top12_share": float(np.mean(new_s < twelfth))}

# example explanations for three customers
names = articles.join(art_map, on="article_id").select("aidx", "prod_name", *[c for c in ("product_type_name",) if c in articles.columns])
examples = (top.with_columns(pl.Series("reason", reasons), pl.Series("top_feature", best_feat))
            .filter(pl.col("cidx").is_in(keep_c[:3])).join(names, on="aidx", how="left")
            .group_by("cidx", maintain_order=True).head(5))
with pl.Config(tbl_rows=30, fmt_str_lengths=60, tbl_width_chars=200):
    print("Top 15 features by mean |SHAP|:")
    for f, v in shap_importance[:15]:
        print(f"  {f:<28} {v:.4f}")
    print(reason_share)
    print("faithfulness:", faithfulness)
    print(examples.select("cidx", "prod_name", *[c for c in ("product_type_name",) if c in examples.columns],
                          "reason", "top_feature"))

# %%
# Charts (single-series bars; validated palette, recessive grid)
INK, MUTED, GRID, BLUE, ORANGE = "#1f1e1c", "#6b6a64", "#e6e5e0", "#2a78d6", "#eb6834"


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c9c8c2"); ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.tick_params(axis="y", length=0); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)


rows_plot = summary.select("experiment", "map12", "map12_std").to_dicts()[::-1]
fig, ax = plt.subplots(figsize=(8, 4.4), dpi=150)
colors = [ORANGE if r["experiment"].startswith("Week 3") else BLUE for r in rows_plot]
ax.barh(range(len(rows_plot)), [r["map12"] for r in rows_plot], color=colors, height=0.6,
        xerr=[r["map12_std"] or 0 for r in rows_plot], error_kw=dict(ecolor=MUTED, lw=1))
for i, r in enumerate(rows_plot):
    ax.text(r["map12"] + (r["map12_std"] or 0) + 0.0003, i, f"{r['map12']:.4f}", va="center", fontsize=7.5, color=INK)
ax.set_yticks(range(len(rows_plot))); ax.set_yticklabels([r["experiment"] for r in rows_plot], fontsize=8, color=INK)
ax.axvline(base_map, color=ORANGE, lw=1, ls="--")
ax.set_xlabel("MAP@12, mean of 4 validation weeks (line = 1 std; dashed = Week 3 best)", fontsize=8.5, color=MUTED)
ax.set_title("MAP@12 by experiment", loc="left", fontsize=11, color=INK, fontweight="bold"); style(ax)
fig.tight_layout(); fig.savefig(OUT_DIR / "week4_map12_by_experiment.png"); plt.show()

fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
top15 = shap_importance[:15][::-1]
ax.barh(range(len(top15)), [v for _, v in top15], color=BLUE, height=0.6)
ax.set_yticks(range(len(top15))); ax.set_yticklabels([f for f, _ in top15], fontsize=8, color=INK)
ax.set_xlabel("Mean |SHAP value| (contribution to the ranking score)", fontsize=8.5, color=MUTED)
ax.set_title("What drives the tuned ranker (top 15 features)", loc="left", fontsize=11, color=INK, fontweight="bold")
style(ax); fig.tight_layout(); fig.savefig(OUT_DIR / "week4_shap_importance.png"); plt.show()

# %% [markdown]
# ## 10. Save results

# %%
results = {
    "config": {"K": K, "eval_weeks": EVAL_WEEKS, "tune_week": TUNE_WEEK, "train_weeks_per_fold": TRAIN_WEEKS,
               "window_weeks": WINDOW_WEEKS, "candidates_per_source": {"buy_again": N_BUY, "bought_together": N_BT,
               "matrix_factorization": N_MF, "popularity": N_POP}, "neg_frac": NEG_FRAC, "repeat_cap": REPEAT_CAP,
               "mf_method": "ALS (implicit)" if HAS_IMPLICIT else "PureSVD", "text_dims": TEXT_DIMS},
    "environment": {"python": platform.python_version(), "polars": pl.__version__, "lightgbm": lgb.__version__,
                    "on_kaggle": ON_KAGGLE, "tuner": TUNER},
    "features": {"all": FEATURES_ALL, "score": SCORE_F, "item": ITEM_F, "customer": CUST_F, "cross": CROSS_F},
    "candidate_recall": {str(w): v for w, v in candidate_recall.items()},
    "candidates_per_customer": {str(w): v for w, v in per_customer.items()},
    "tuning": {"default_map12_tune_week": default_map, "best": best_trial, "tuned_params": TUNED_PARAMS,
               "rounds": TUNED_ROUNDS, "trials": trials},
    "runs": runs, "summary": summary.to_dicts(), "weeks_won_vs_blend": weeks_won,
    "candidate_level": cand_df.to_dicts(), "groups": groups_df.to_dicts(),
    "shap_importance": shap_importance, "reason_share": reason_share.to_dicts(), "faithfulness": faithfulness,
    "examples": examples.select([c for c in examples.columns if c != "row"]).to_dicts(),
    "runtime_minutes": round((time.time() - RUN_START) / 60, 1),
}
(OUT_DIR / "week4_results.json").write_text(json.dumps(results, indent=2, default=str))
summary.write_csv(OUT_DIR / "week4_summary.csv")
print("saved:", sorted(p.name for p in OUT_DIR.iterdir()), "| runtime", results["runtime_minutes"], "min")
best = summary.filter(pl.col("experiment") == "LambdaRank, tuned (final)").row(0, named=True)
print(f"tuned ranker MAP@12 {best['map12']:.5f} vs Week 3 blend {base_map:.5f} ({best['map12_change_pct']:+.1f}%)")
