import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.storagelevel import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit

# ==========================================
# 1. Inisialisasi SparkSession
# ==========================================
spark = (
    SparkSession.builder
    .appName("PaySim Fraud Detection MLlib")
    .master("local[*]")
    .config("spark.hadoop.hadoop.native.lib", "false")
    .config("spark.hadoop.io.nativeio", "false")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

# ==========================================
# 2. Load Parquet & Feature Engineering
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
    .withColumn("label", F.col("isFraud").cast("double"))
)

# ==========================================
# 3. Penanganan Imbalanced Data (Class Weight)
# ==========================================
total_rows = df_feat.count()
fraud_rows = df_feat.filter(F.col("label") == 1.0).count()
normal_rows = total_rows - fraud_rows

weight_normal = total_rows / (2.0 * normal_rows)
weight_fraud = total_rows / (2.0 * fraud_rows)

print("=== DATASET & IMBALANCE SUMMARY ===")
print(f"Total Rows     : {total_rows}")
print(f"Normal (0)     : {normal_rows} (weight: {weight_normal:.4f})")
print(f"Fraud (1)      : {fraud_rows} (weight: {weight_fraud:.4f})")

df_weighted = df_feat.withColumn(
    "classWeight",
    F.when(F.col("label") == 1.0, F.lit(weight_fraud)).otherwise(F.lit(weight_normal))
)

train_df, test_df = df_weighted.randomSplit([0.8, 0.2], seed=42)
train_df = train_df.persist(StorageLevel.MEMORY_AND_DISK)
test_df = test_df.persist(StorageLevel.MEMORY_AND_DISK)

# ==========================================
# 4. Preprocessing Pipeline
# ==========================================
numeric_cols = [
    "amount", "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest",
    "errorBalanceOrig", "errorBalanceDest",
    "amountToOldBalOrigRatio", "isAccountDrained",
    "isDestMerchant", "hourOfDay", "dayOfMonth"
]

type_indexer = StringIndexer(inputCol="type", outputCol="typeIndex", handleInvalid="keep")
type_encoder = OneHotEncoder(inputCols=["typeIndex"], outputCols=["typeVec"])
assembler = VectorAssembler(inputCols=["typeVec"] + numeric_cols, outputCol="rawFeatures")
scaler = StandardScaler(inputCol="rawFeatures", outputCol="features", withStd=True, withMean=False)

# ==========================================
# 5. Evaluasi Helper
# ==========================================
roc_eval = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
pr_eval = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR")
f1_weighted_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")

def evaluate_predictions(preds, model_name):
    roc_auc = roc_eval.evaluate(preds)
    pr_auc = pr_eval.evaluate(preds)
    f1_w = f1_weighted_eval.evaluate(preds)

    cm = preds.groupBy("label", "prediction").count().collect()
    counts = {(int(r["label"]), int(r["prediction"])): r["count"] for r in cm}
    tp = counts.get((1, 1), 0)
    fp = counts.get((0, 1), 0)
    fn = counts.get((1, 0), 0)
    tn = counts.get((0, 0), 0)

    prec_fraud = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec_fraud = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_fraud = (2 * prec_fraud * rec_fraud / (prec_fraud + rec_fraud)) if (prec_fraud + rec_fraud) > 0 else 0.0

    summary = (
        f"\n=== EVALUATION: {model_name} ===\n"
        f"ROC-AUC             : {roc_auc:.4f}\n"
        f"PR-AUC              : {pr_auc:.4f}\n"
        f"Fraud Precision (1) : {prec_fraud:.4f}\n"
        f"Fraud Recall (1)    : {rec_fraud:.4f}\n"
        f"Fraud F1-Score (1)  : {f1_fraud:.4f}\n"
        f"Weighted F1-Score   : {f1_w:.4f}\n"
        f"Confusion Matrix    : TP={tp}, FP={fp}, FN={fn}, TN={tn}\n"
    )
    print(summary)
    return {"name": model_name, "roc_auc": roc_auc, "pr_auc": pr_auc, "f1_fraud": f1_fraud, "text": summary}

# ==========================================
# 6. Model 1: Logistic Regression + Tuning
# ==========================================
print("\nTraining Model 1: Logistic Regression (with Class Weight & Tuning)...")
lr = LogisticRegression(featuresCol="features", labelCol="label", weightCol="classWeight", maxIter=40)
lr_pipeline = Pipeline(stages=[type_indexer, type_encoder, assembler, scaler, lr])

lr_grid = (
    ParamGridBuilder()
    .addGrid(lr.regParam, [0.01, 0.1])
    .addGrid(lr.elasticNetParam, [0.0, 0.5])
    .build()
)

lr_tvs = TrainValidationSplit(
    estimator=lr_pipeline,
    estimatorParamMaps=lr_grid,
    evaluator=pr_eval,
    trainRatio=0.8,
    seed=42
)

lr_best_model = lr_tvs.fit(train_df).bestModel
lr_preds = lr_best_model.transform(test_df)
lr_metrics = evaluate_predictions(lr_preds, "Logistic Regression (Tuned)")

# ==========================================
# 7. Model 2: Random Forest + Tuning
# ==========================================
print("\nTraining Model 2: Random Forest Classifier (with Class Weight & Tuning)...")
rf = RandomForestClassifier(featuresCol="features", labelCol="label", weightCol="classWeight", seed=42)
rf_pipeline = Pipeline(stages=[type_indexer, type_encoder, assembler, scaler, rf])

rf_grid = (
    ParamGridBuilder()
    .addGrid(rf.numTrees, [30, 50])
    .addGrid(rf.maxDepth, [6, 10])
    .build()
)

rf_tvs = TrainValidationSplit(
    estimator=rf_pipeline,
    estimatorParamMaps=rf_grid,
    evaluator=pr_eval,
    trainRatio=0.8,
    seed=42
)

rf_best_model = rf_tvs.fit(train_df).bestModel
rf_preds = rf_best_model.transform(test_df)
rf_metrics = evaluate_predictions(rf_preds, "Random Forest (Tuned)")

# ==========================================
# 8. Feature Importance & Simpan Model Terbaik
# ==========================================
rf_stage = rf_best_model.stages[-1]
attrs = rf_preds.schema["features"].metadata.get("ml_attr", {}).get("attrs", {})
feat_names = []
for group in ["nominal", "binary", "numeric"]:
    for item in attrs.get(group, []):
        feat_names.append((item["idx"], item["name"]))
feat_names.sort(key=lambda x: x[0])

importances = list(zip([name for _, name in feat_names], rf_stage.featureImportances.toArray()))
importances.sort(key=lambda x: x[1], reverse=True)

fi_lines = ["\n=== TOP 10 FEATURE IMPORTANCES (RANDOM FOREST) ==="]
for fname, score in importances[:10]:
    fi_lines.append(f"{fname:<28}: {score:.4f}")
fi_text = "\n".join(fi_lines)
print(fi_text)

best_overall = rf_best_model if rf_metrics["pr_auc"] >= lr_metrics["pr_auc"] else lr_best_model
best_name = rf_metrics["name"] if rf_metrics["pr_auc"] >= lr_metrics["pr_auc"] else lr_metrics["name"]

os.makedirs("models", exist_ok=True)
os.makedirs("report", exist_ok=True)
model_path = "models/best_fraud_model"
best_overall.write().overwrite().save(model_path)

report_path = "report/ml_classification_report.txt"
with open(report_path, "w", encoding="utf-8") as f:
    f.write("PAYSIM FRAUD DETECTION - MLLIB CLASSIFICATION REPORT\n")
    f.write("=" * 55 + "\n")
    f.write(lr_metrics["text"])
    f.write(rf_metrics["text"])
    f.write(fi_text + "\n")
    f.write(f"\nBEST MODEL SAVED: {best_name} -> {model_path}\n")

print(f"\nSUCCESS: Best model ({best_name}) saved to '{model_path}'")
print(f"SUCCESS: Evaluation report saved to '{report_path}'")

train_df.unpersist()
test_df.unpersist()
spark.stop()
