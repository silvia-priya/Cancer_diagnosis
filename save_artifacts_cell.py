# Run this cell at the END of your notebook (after training)
import joblib

model.save("cancer_model.keras")
joblib.dump(scaler, "scaler.pkl")

stats = x.describe().T[["min", "max"]]
stats["median"] = x.median()
stats["benign_mean"] = x[y == 0].mean()
stats["malignant_mean"] = x[y == 1].mean()
stats.to_csv("feature_stats.csv")

# Note your versions to pin them in requirements.txt
import tensorflow as tf, sklearn
print("tensorflow", tf.__version__, "| scikit-learn", sklearn.__version__)
