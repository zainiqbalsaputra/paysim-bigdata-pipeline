import os
import re
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import VectorAssembler, StandardScaler, PCA
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

spark = (
    SparkSession.builder
    .appName("PaySim PCA and KMeans Clustering")
    .master("local[*]")
    .config("spark.hadoop.hadoop.native.lib", "false")
    .config("spark.hadoop.io.nativeio", "false")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

numeric_cols = [
    "amount", "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest",
    "errorBalanceOrig", "errorBalanceDest",
    "amountToOldBalOrigRatio", "isAccountDrained",
    "isDestMerchant", "hourOfDay", "dayOfMonth"
]

# ==========================================
# 1. Ekstrak Feature Importance dari Model Tersimpan
# ==========================================
best_model = PipelineModel.load("models/best_fraud_model")
indexer_model = best_model.stages[0]
rf_model = best_model.stages[-1]

imp_array = rf_model.featureImportances.toArray()
n_type_cols = len(imp_array) - len(numeric_cols)
type_names = [f"type_{lbl}" for lbl in indexer_model.labels[:n_type_cols]]
all_feature_names = type_names + numeric_cols

importances = sorted(zip(all_feature_names, imp_array), key=lambda x: x[1], reverse=True)
fi_lines = ["=== TOP 10 FEATURE IMPORTANCES (RANDOM FOREST) ==="]
for fname, score in importances[:10]:
    fi_lines.append(f"{fname:<28}: {score:.4f}")
fi_report = "\n".join(fi_lines)
print(fi_report)

class_report_path = "report/ml_classification_report.txt"
if os.path.exists(class_report_path):
    with open(class_report_path, "r", encoding="utf-8") as f:
        existing_rep = f.read()

    target_header = "=== TOP 10 FEATURE IMPORTANCES (RANDOM FOREST) ==="
    fi_block_pattern = re.compile(
        rf"^{re.escape(target_header)}(?:\n[^\n:]+:\s*\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[ \t]*(?=\n|\Z))*",
        re.MULTILINE,
    )
    if fi_block_pattern.search(existing_rep):
        updated_rep = fi_block_pattern.sub(lambda _: fi_report, existing_rep, count=1)
        if updated_rep != existing_rep:
            with open(class_report_path, "w", encoding="utf-8") as f:
                f.write(updated_rep)

# ==========================================
# 2. Load Parquet & Feature Engineering untuk PCA + K-Means
# ==========================================
df = spark.read.parquet("data/processed/paysim")

df_feat = (
    df
    .withColumn("errorBalanceOrig", F.col("oldbalanceOrg") - F.col("amount") - F.col("newbalanceOrig"))
    .withColumn("errorBalanceDest", F.col("oldbalanceDest") + F.col("amount") - F.col("newbalanceDest"))
    .withColumn("amountToOldBalOrigRatio", F.col("amount") / (F.col("oldbalanceOrg") + F.lit(1.0)))
    .withColumn("isAccountDrained", F.when((F.col("oldbalanceOrg") > 0) & (F.col("newbalanceOrig") == 0), 1.0).otherwise(0.0))
    .withColumn("isDestMerchant", F.when(F.col("nameDest").startswith("M"), 1.0).otherwise(0.0))
    .withColumn("hourOfDay", (F.col("step") % 24).cast("double"))
    .withColumn("dayOfMonth", (F.floor(F.col("step") / 24)).cast("double"))
)

assembler = VectorAssembler(inputCols=numeric_cols, outputCol="rawFeatures")
scaler = StandardScaler(inputCol="rawFeatures", outputCol="scaledFeatures", withStd=True, withMean=True)
pca = PCA(k=5, inputCol="scaledFeatures", outputCol="pcaFeatures")
kmeans = KMeans(k=4, seed=42, featuresCol="pcaFeatures", predictionCol="cluster")

unsupervised_pipeline = Pipeline(stages=[assembler, scaler, pca, kmeans])
unsup_model = unsupervised_pipeline.fit(df_feat)

pca_stage = unsup_model.stages[2]
explained_var = pca_stage.explainedVariance.toArray()
cum_var = explained_var.cumsum()

pca_lines = ["\n=== PCA EXPLAINED VARIANCE (TOP 5 COMPONENTS) ==="]
for i, (ev, cv) in enumerate(zip(explained_var, cum_var), start=1):
    pca_lines.append(f"PC{i}: {ev*100:6.2f}% (Cumulative: {cv*100:6.2f}%)")
pca_report = "\n".join(pca_lines)
print(pca_report)

clustered_df = unsup_model.transform(df_feat)

sil_eval = ClusteringEvaluator(featuresCol="pcaFeatures", predictionCol="cluster", metricName="silhouette")
silhouette_score = sil_eval.evaluate(clustered_df)
print(f"\nK-Means (k=4) Silhouette Score: {silhouette_score:.4f}")

cluster_stats = (
    clustered_df.groupBy("cluster")
    .agg(
        F.count("*").alias("total_tx"),
        F.sum("isFraud").alias("fraud_tx"),
        F.round(F.sum("isFraud") / F.count("*") * 100, 4).alias("fraud_rate_pct"),
        F.round(F.avg("amount"), 2).alias("avg_amount"),
        F.round(F.avg("errorBalanceOrig"), 2).alias("avg_err_bal_orig"),
        F.round(F.avg("isAccountDrained") * 100, 2).alias("drained_pct")
    )
    .orderBy("cluster")
    .collect()
)

clust_lines = [
    f"\n=== K-MEANS CLUSTERING SEGMENTATION (k=4, Silhouette={silhouette_score:.4f}) ===",
    f"{'Cluster':<8} | {'Total Tx':>10} | {'Fraud Tx':>9} | {'Fraud %':>8} | {'Avg Amount':>13} | {'Avg ErrOrig':>13} | {'Drained %':>9}",
    "-" * 88
]
for r in cluster_stats:
    clust_lines.append(
        f"{r['cluster']:<8} | {r['total_tx']:>10} | {r['fraud_tx']:>9} | {r['fraud_rate_pct']:>7.4f}% | "
        f"{r['avg_amount']:>13,.2f} | {r['avg_err_bal_orig']:>13,.2f} | {r['drained_pct']:>8.2f}%"
    )
clust_report = "\n".join(clust_lines)
print(clust_report)

os.makedirs("report", exist_ok=True)
unsup_model.write().overwrite().save("models/pca_kmeans_model")

report_file = "report/ml_clustering_pca_report.txt"
with open(report_file, "w", encoding="utf-8") as f:
    f.write("PAYSIM UNSUPERVISED ANALYSIS - PCA & K-MEANS REPORT\n")
    f.write("=" * 60 + "\n")
    f.write(pca_report + "\n")
    f.write(clust_report + "\n")

print(f"\nSUCCESS: Clustering & PCA report saved to '{report_file}'")
spark.stop()
