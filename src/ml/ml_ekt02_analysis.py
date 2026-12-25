import json
import math
import os
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.storagelevel import StorageLevel
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler, PCA
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.stat import Correlation, ChiSquareTest

DATA_PATH = os.environ.get("PAYSIM_DATA_PATH", "data/processed/paysim")
MODEL_DIR = os.environ.get("PAYSIM_CLUSTER_MODEL", "models/pca_kmeans_model")
REPORT_DIR = "report"
os.makedirs(REPORT_DIR, exist_ok=True)


def clean_float(val, ndigits=6):
    if val is None:
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, ndigits) if ndigits is not None else f


spark = (
    SparkSession.builder
    .appName("PaySim ML EKT-02 Additional Analysis")
    .master("local[*]")
    .config("spark.hadoop.hadoop.native.lib", "false")
    .config("spark.hadoop.io.nativeio", "false")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

df_feat = None
df_pca = None
t0 = time.perf_counter()

try:
    df = spark.read.parquet(DATA_PATH)
    required_cols = [
        "step", "type", "amount", "nameDest",
        "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest", "isFraud",
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in {DATA_PATH}: {missing_cols}")

    null_exprs = []
    for c in required_cols:
        dtype_name = df.schema[c].dataType.simpleString()
        cond = (F.col(c).isNull() | F.isnan(F.col(c))) if dtype_name in ("double", "float") else F.col(c).isNull()
        null_exprs.append(F.sum(F.when(cond, 1).otherwise(0)).alias(c))
    null_row = df.agg(*null_exprs).head()
    null_or_nan_counts = {c: int(null_row[c] or 0) for c in required_cols}
    print(f"Null/NaN check ({DATA_PATH}): {null_or_nan_counts}", flush=True)
    bad_cols = {k: v for k, v in null_or_nan_counts.items() if v > 0}
    if bad_cols:
        raise ValueError(f"Found NULL/NaN values in required columns: {bad_cols}")

    df_feat = (
        df
        .withColumn("errorBalanceOrig", F.col("oldbalanceOrg") - F.col("amount") - F.col("newbalanceOrig"))
        .withColumn("errorBalanceDest", F.col("oldbalanceDest") + F.col("amount") - F.col("newbalanceDest"))
        .withColumn("amountToOldBalOrigRatio", F.col("amount") / (F.col("oldbalanceOrg") + F.lit(1.0)))
        .withColumn("isAccountDrained", F.when((F.col("oldbalanceOrg") > 0) & (F.col("newbalanceOrig") == 0), 1.0).otherwise(0.0))
        .withColumn("isDestMerchant", F.when(F.col("nameDest").startswith("M"), 1.0).otherwise(0.0))
        .withColumn("hourOfDay", (F.col("step") % 24).cast("double"))
        .withColumn("dayOfMonth", (F.floor(F.col("step") / 24)).cast("double"))
        .withColumn("label", F.col("isFraud").cast("double"))
        .persist(StorageLevel.MEMORY_AND_DISK)
    )

    counts_row = df_feat.agg(
        F.count("*").alias("total_rows"),
        F.sum(F.when(F.col("isFraud") == 1, 1).otherwise(0)).alias("fraud_total"),
    ).head()
    total_rows = int(counts_row["total_rows"])
    fraud_total = int(counts_row["fraud_total"] or 0)
    normal_total = total_rows - fraud_total
    t_load = time.perf_counter() - t0
    print(f"Loaded {total_rows:,} rows (fraud={fraud_total:,}, normal={normal_total:,}) in {t_load:.2f}s", flush=True)

    numeric_cols = [
        "amount", "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest",
        "errorBalanceOrig", "errorBalanceDest",
        "amountToOldBalOrigRatio", "isAccountDrained",
        "isDestMerchant", "hourOfDay", "dayOfMonth",
    ]

    # ==========================================
    # 1. Uji Korelasi Pearson (Full 13x13) & Chi-Square
    # ==========================================
    t1 = time.perf_counter()
    corr_cols = numeric_cols + ["label"]
    corr_assembler = VectorAssembler(inputCols=corr_cols, outputCol="corrVec")
    df_corr = corr_assembler.transform(df_feat).select("corrVec")
    corr_matrix = Correlation.corr(df_corr, "corrVec", "pearson").head()[0].toArray()

    corr_matrix_rounded = [
        [clean_float(corr_matrix[i, j], 6) for j in range(len(corr_cols))]
        for i in range(len(corr_cols))
    ]
    label_idx = corr_cols.index("label")
    pearson_with_label = sorted(
        [(numeric_cols[i], clean_float(corr_matrix[i, label_idx], 6)) for i in range(len(numeric_cols))],
        key=lambda x: abs(x[1]) if x[1] is not None else -1.0,
        reverse=True,
    )

    type_indexer = StringIndexer(inputCol="type", outputCol="typeIdx", handleInvalid="keep").fit(df_feat)
    df_chi = VectorAssembler(inputCols=["typeIdx"], outputCol="chiVec").transform(type_indexer.transform(df_feat))
    chi_res = ChiSquareTest.test(df_chi, "chiVec", "label").head()
    chi_p = clean_float(chi_res.pValues[0], None)
    chi_summary = {
        "statistic": clean_float(chi_res.statistics[0], 4),
        "degreesOfFreedom": int(chi_res.degreesOfFreedom[0]),
        "pValue": chi_p,
        "pValue_underflow_zero": (chi_p == 0.0),
        "indexed_labels": list(type_indexer.labels),
    }

    type_rows = (
        df_feat.groupBy("type")
        .agg(
            F.count("*").alias("total_tx"),
            F.sum("isFraud").alias("fraud_tx"),
            F.avg("amount").alias("avg_amount"),
        )
        .orderBy(F.desc("total_tx"))
        .collect()
    )
    type_contingency = []
    for r in type_rows:
        ttx = int(r["total_tx"])
        ftx = int(r["fraud_tx"] or 0)
        type_contingency.append({
            "type": r["type"],
            "total_tx": ttx,
            "fraud_tx": ftx,
            "fraud_rate_pct": round(100.0 * ftx / ttx, 4) if ttx > 0 else 0.0,
            "avg_amount": clean_float(r["avg_amount"], 2),
        })
    t_stat = time.perf_counter() - t1

    print("\n=== PEARSON CORRELATION WITH isFraud ===", flush=True)
    for col_name, r in pearson_with_label:
        val_str = f"{r:+.4f}" if r is not None else "NaN/None"
        print(f"{col_name:<28}: {val_str}", flush=True)
    print("\n=== CHI-SQUARE TEST (type vs isFraud) ===", flush=True)
    print(f"stat={chi_summary['statistic']}, df={chi_summary['degreesOfFreedom']}, p={chi_summary['pValue']} (underflow_zero={chi_summary['pValue_underflow_zero']})", flush=True)
    print("\n=== TYPE CONTINGENCY TABLE ===", flush=True)
    for row in type_contingency:
        print(f"{row['type']:<10} | total={row['total_tx']:>9,} | fraud={row['fraud_tx']:>5,} | rate={row['fraud_rate_pct']:.4f}% | avg_amt={row['avg_amount']}", flush=True)
    print(f"Stat analysis time: {t_stat:.2f}s", flush=True)

    # ==========================================
    # 2. PCA (k=5) & Loop Pemilihan k K-Means (k = 2..6)
    # ==========================================
    t2 = time.perf_counter()
    assembler = VectorAssembler(inputCols=numeric_cols, outputCol="rawFeatures")
    scaler = StandardScaler(inputCol="rawFeatures", outputCol="scaledFeatures", withStd=True, withMean=True)
    pca = PCA(k=5, inputCol="scaledFeatures", outputCol="pcaFeatures")

    df_raw = assembler.transform(df_feat)
    df_scaled = scaler.fit(df_raw).transform(df_raw)
    pca_model = pca.fit(df_scaled)
    df_pca = pca_model.transform(df_scaled).select("pcaFeatures").persist(StorageLevel.MEMORY_AND_DISK)
    df_pca.count()
    t_pca = time.perf_counter() - t2

    explained_var = [clean_float(v, 6) for v in pca_model.explainedVariance.toArray()]
    pc_arr = pca_model.pc.toArray()
    pca_loadings = {}
    if pc_arr.shape == (len(numeric_cols), len(explained_var)):
        for i, col_name in enumerate(numeric_cols):
            pca_loadings[col_name] = [clean_float(pc_arr[i, j], 6) for j in range(pc_arr.shape[1])]
    else:
        print(f"WARNING: unexpected PCA loadings shape {pc_arr.shape}", flush=True)

    print(f"\n=== PCA (k=5) EXPLAINED VARIANCE (time={t_pca:.2f}s) ===", flush=True)
    cum_var = 0.0
    for idx, ev in enumerate(explained_var, 1):
        cum_var += (ev or 0.0)
        ev_str = f"{ev:.6f}" if ev is not None else "None"
        print(f"PC{idx}: {ev_str} (cum={cum_var:.6f})", flush=True)

    t_km_start = time.perf_counter()
    distance_measure = "squaredEuclidean"
    sil_eval = ClusteringEvaluator(
        featuresCol="pcaFeatures",
        predictionCol="cluster",
        metricName="silhouette",
        distanceMeasure=distance_measure,
    )

    k_results = []
    print(f"\n=== K-MEANS SELECTION LOOP (PCA k=5, distance={distance_measure}, seed=42) ===", flush=True)
    for k in [2, 3, 4, 5, 6]:
        tk = time.perf_counter()
        km = KMeans(k=k, seed=42, featuresCol="pcaFeatures", predictionCol="cluster")
        km_model = km.fit(df_pca)
        preds = km_model.transform(df_pca)
        sil = clean_float(sil_eval.evaluate(preds), 6)
        wssse = clean_float(km_model.summary.trainingCost, 2)
        num_iter = getattr(km_model.summary, "numIter", None)
        dt = time.perf_counter() - tk
        k_results.append({
            "k": k,
            "silhouette": sil,
            "wssse": wssse,
            "iterations": int(num_iter) if num_iter is not None else None,
            "duration_sec": round(dt, 2),
        })
        sil_str = f"{sil:.4f}" if sil is not None else "None"
        wssse_str = f"{wssse:,.2f}" if wssse is not None else "None"
        print(f"k={k} | Silhouette={sil_str} | WSSSE={wssse_str} | iter={num_iter} | time={dt:.2f}s", flush=True)
    t_kmeans_loop = time.perf_counter() - t_km_start

    # Bebaskan cache PCA sebelum memuat model tersimpan
    df_pca.unpersist()
    df_pca = None

    # ==========================================
    # 3. Audit Profil Cluster (models/pca_kmeans_model) & Sampel 2D PCA
    # ==========================================
    t3 = time.perf_counter()
    cluster_profile = []
    cluster_totals = []
    model_metadata = {"path": MODEL_DIR, "exists": os.path.exists(MODEL_DIR)}
    sampling_metadata = None
    integrity_checks = {}

    if os.path.exists(MODEL_DIR):
        unsup_model = PipelineModel.load(MODEL_DIR)
        stages_info = []
        saved_pca_ev = None
        saved_kmeans_k = None
        for st in unsup_model.stages:
            info = {"class": type(st).__name__}
            if hasattr(st, "getInputCols"):
                info["inputCols"] = list(st.getInputCols())
            if hasattr(st, "getWithMean"):
                info["withMean"] = bool(st.getWithMean())
            if hasattr(st, "getWithStd"):
                info["withStd"] = bool(st.getWithStd())
            if hasattr(st, "explainedVariance"):
                saved_pca_ev = [clean_float(v, 6) for v in st.explainedVariance.toArray()]
                info["pca_k"] = len(saved_pca_ev)
                info["explainedVariance"] = saved_pca_ev
            if hasattr(st, "clusterCenters"):
                saved_kmeans_k = len(st.clusterCenters())
                info["kmeans_k"] = saved_kmeans_k
            stages_info.append(info)
        model_metadata["stages"] = stages_info
        model_metadata["saved_kmeans_k"] = saved_kmeans_k
        if (
            saved_pca_ev is not None
            and len(saved_pca_ev) == len(explained_var)
            and all(v is not None for v in saved_pca_ev + explained_var)
        ):
            max_ev_diff = max(abs(a - b) for a, b in zip(saved_pca_ev, explained_var))
            model_metadata["pca_ev_max_abs_diff_vs_fresh"] = round(max_ev_diff, 8)
            model_metadata["pca_matches_fresh_tol_1e5"] = (max_ev_diff < 1e-5)

        clustered = unsup_model.transform(df_feat)
        expected_out_cols = {"cluster", "pcaFeatures"}
        missing_out_cols = sorted(expected_out_cols - set(clustered.columns))
        if missing_out_cols:
            raise ValueError(f"Saved model {MODEL_DIR} missing expected output columns: {missing_out_cols}")

        prof_rows = (
            clustered.groupBy("cluster", "type", "isDestMerchant")
            .agg(
                F.count("*").alias("total_tx"),
                F.sum("isFraud").alias("fraud_tx"),
                F.sum("amount").alias("sum_amount"),
            )
            .orderBy("cluster", F.desc("total_tx"))
            .collect()
        )
        agg_by_cluster = {}
        for r in prof_rows:
            cid = int(r["cluster"])
            ttx = int(r["total_tx"])
            ftx = int(r["fraud_tx"] or 0)
            samt = float(r["sum_amount"] or 0.0)
            cluster_profile.append({
                "cluster": cid,
                "type": r["type"],
                "isDestMerchant": int(r["isDestMerchant"]),
                "total_tx": ttx,
                "fraud_tx": ftx,
                "fraud_rate_pct": round(100.0 * ftx / ttx, 4) if ttx > 0 else 0.0,
                "avg_amount": round(samt / ttx, 2) if ttx > 0 else None,
            })
            if cid not in agg_by_cluster:
                agg_by_cluster[cid] = {"total_tx": 0, "fraud_tx": 0, "sum_amount": 0.0}
            agg_by_cluster[cid]["total_tx"] += ttx
            agg_by_cluster[cid]["fraud_tx"] += ftx
            agg_by_cluster[cid]["sum_amount"] += samt

        for cid in sorted(agg_by_cluster.keys()):
            d = agg_by_cluster[cid]
            ttx, ftx, samt = d["total_tx"], d["fraud_tx"], d["sum_amount"]
            cluster_totals.append({
                "cluster": cid,
                "total_tx": ttx,
                "fraud_tx": ftx,
                "fraud_rate_pct": round(100.0 * ftx / ttx, 4) if ttx > 0 else 0.0,
                "avg_amount": round(samt / ttx, 2) if ttx > 0 else None,
            })

        sum_total_tx = sum(c["total_tx"] for c in cluster_totals)
        sum_fraud_tx = sum(c["fraud_tx"] for c in cluster_totals)
        integrity_checks = {
            "cluster_rows_sum": sum_total_tx,
            "matches_total_rows": (sum_total_tx == total_rows),
            "cluster_fraud_sum": sum_fraud_tx,
            "matches_fraud_total": (sum_fraud_tx == fraud_total),
        }

        print("\n=== ALL CLUSTERS TOTAL SUMMARY ===", flush=True)
        for ct in cluster_totals:
            avg_amt_str = f"{ct['avg_amount']:,.2f}" if ct["avg_amount"] is not None else "None"
            print(f"cluster={ct['cluster']} | total={ct['total_tx']:>9,} | fraud={ct['fraud_tx']:>5,} | rate={ct['fraud_rate_pct']:.4f}% | avg_amt={avg_amt_str}", flush=True)
        print(f"Integrity checks: {integrity_checks} | pca_matches_fresh={model_metadata.get('pca_matches_fresh_tol_1e5')}", flush=True)

        print("\n=== CLUSTER 1 PROFILE (type & isDestMerchant) ===", flush=True)
        for item in cluster_profile:
            if item["cluster"] == 1:
                avg_amt_str = f"{item['avg_amount']:,.2f}" if item["avg_amount"] is not None else "None"
                print(f"type={item['type']:<8} | merchant={item['isDestMerchant']} | total={item['total_tx']:>7,} | fraud={item['fraud_tx']:>4,} | avg_amt={avg_amt_str}", flush=True)

        # Ekspor sampel 2D PCA terstratifikasi TANPA .limit() agar bebas bias partisi
        fraud_target = 10000
        normal_target = 15000
        fraud_frac = 1.0 if fraud_total <= fraud_target else (float(fraud_target) / float(fraud_total))
        normal_frac = 1.0 if normal_total <= normal_target else (float(normal_target) / float(normal_total))

        df_2d = (
            clustered
            .withColumn("pca_arr", vector_to_array("pcaFeatures"))
            .select(
                F.round(F.col("pca_arr")[0], 4).alias("pc1"),
                F.round(F.col("pca_arr")[1], 4).alias("pc2"),
                F.col("cluster").cast("int"),
                F.col("isFraud").cast("int"),
                F.col("type"),
            )
        )
        df_sf = df_2d.filter(F.col("isFraud") == 1)
        if fraud_frac < 1.0:
            df_sf = df_sf.sample(False, fraud_frac, seed=42)
        df_sn = df_2d.filter(F.col("isFraud") == 0)
        if normal_frac < 1.0:
            df_sn = df_sn.sample(False, normal_frac, seed=42)

        sample_rows = df_sf.unionAll(df_sn).collect()
        fraud_sampled = sum(1 for r in sample_rows if int(r["isFraud"]) == 1)
        normal_sampled = len(sample_rows) - fraud_sampled
        sample_path = os.path.join(REPORT_DIR, "ml_pca_sample.csv")
        with open(sample_path, "w", encoding="utf-8", newline="\n") as f:
            f.write("pc1,pc2,cluster,isFraud,type\n")
            for r in sample_rows:
                f.write(f"{r['pc1']},{r['pc2']},{r['cluster']},{r['isFraud']},{r['type']}\n")
        sample_bytes = os.path.getsize(sample_path)
        sampling_metadata = {
            "path": sample_path,
            "bytes": sample_bytes,
            "seed": 42,
            "stratified": True,
            "limit_applied": False,
            "fraud_total": fraud_total,
            "fraud_fraction": round(fraud_frac, 6),
            "fraud_sampled": fraud_sampled,
            "normal_total": normal_total,
            "normal_fraction": round(normal_frac, 6),
            "normal_sampled": normal_sampled,
            "total_sampled": len(sample_rows),
        }
        print(f"\nSaved {len(sample_rows):,} PCA 2D sample rows ({sample_bytes:,} bytes) to {sample_path}", flush=True)
    else:
        print(f"\nWARNING: {MODEL_DIR} not found; skipping cluster profile & PCA 2D sample.", flush=True)
    t_cluster_audit = time.perf_counter() - t3

    total_runtime = time.perf_counter() - t0
    summary = {
        "data_path": DATA_PATH,
        "total_rows": total_rows,
        "fraud_total": fraud_total,
        "normal_total": normal_total,
        "null_or_nan_counts": null_or_nan_counts,
        "numeric_cols": numeric_cols,
        "feature_notes": {
            "dayOfMonth": "0-indexed simulation day = floor(step / 24), matching existing models/pca_kmeans_model schema; not calendar day-of-month 1..31."
        },
        "corr_cols": corr_cols,
        "pearson_matrix_13x13": corr_matrix_rounded,
        "pearson_with_label": [{"feature": f, "r": r} for f, r in pearson_with_label],
        "chi_square_type_vs_label": chi_summary,
        "type_contingency": type_contingency,
        "pca_explained_variance": explained_var,
        "pca_loadings": pca_loadings,
        "kmeans_config": {
            "k_candidates": [2, 3, 4, 5, 6],
            "seed": 42,
            "distance_measure": distance_measure,
            "feature_space": "PCA(k=5) on StandardScaler(withMean=True, withStd=True)",
        },
        "kmeans_selection": k_results,
        "saved_model_metadata": model_metadata,
        "cluster_totals": cluster_totals,
        "cluster_profile_breakdown": cluster_profile,
        "integrity_checks": integrity_checks,
        "sampling_metadata": sampling_metadata,
        "timings_sec": {
            "load_and_null_check": round(t_load, 2),
            "stat_analysis": round(t_stat, 2),
            "pca_fit_transform": round(t_pca, 2),
            "kmeans_selection_loop": round(t_kmeans_loop, 2),
            "cluster_audit_and_sample": round(t_cluster_audit, 2),
            "total_runtime": round(total_runtime, 2),
        },
    }
    out_json = os.path.join(REPORT_DIR, "ml_ekt02_analysis.json")
    with open(out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    print(f"\nSUCCESS: Saved {out_json} ({os.path.getsize(out_json):,} bytes) | Total runtime: {total_runtime:.2f}s", flush=True)
finally:
    if df_pca is not None:
        df_pca.unpersist()
    if df_feat is not None:
        df_feat.unpersist()
    spark.stop()
