import pandas as pd
import numpy as np
import tensorflow as tf
import keras  # Added for Keras 3 ops
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
import os
import joblib

# ================= DYNAMIC PATH RESOLUTION =================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODEL_DIR = os.path.join(PROJECT_ROOT, "app", "models")

os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "mentor_model.keras")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")
OHE_PATH = os.path.join(MODEL_DIR, "ohe.joblib")
TFIDF_PATH = os.path.join(MODEL_DIR, "tfidf.joblib")

print(f"--- Environment Initialized ---")
print(f"Project Root: {PROJECT_ROOT}")
print(f"Data Source:  {DATA_DIR}")
print(f"Model Target: {MODEL_DIR}\n")

# ================= LOAD FROM data/ =================
print("Starting training script...")

try:
    train_df = pd.read_excel(os.path.join(DATA_DIR, "train.xlsx"))
    targets  = pd.read_csv(os.path.join(DATA_DIR, "target.csv"))
    print("✅ Files loaded successfully from data/ folder")
except FileNotFoundError as e:
    print(f"❌ Error: Could not find data files in {DATA_DIR}.")
    exit()

# ================= PREPROCESS =================
num_cols = ["Age", "Company_Size_Employees"]
cat_cols = ["Gender", "Role", "Seniority_Level", "Industry", "Location_City"]
text_cols = ["Business_Interests", "Business_Objectives", "Constraints"]

train_df[num_cols] = train_df[num_cols].fillna(train_df[num_cols].mean())

scaler = StandardScaler()
train_num = scaler.fit_transform(train_df[num_cols])

ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
train_cat = ohe.fit_transform(train_df[cat_cols].fillna("missing"))

train_text = train_df[text_cols].fillna("").agg(" ".join, axis=1)
tfidf = TfidfVectorizer(max_features=500)
train_tfidf = tfidf.fit_transform(train_text).toarray()

X_train = np.hstack([train_num, train_cat, train_tfidf])

# ================= SAVE PREPROCESSORS =================
joblib.dump(scaler, SCALER_PATH)
joblib.dump(ohe, OHE_PATH)
joblib.dump(tfidf, TFIDF_PATH)
print(f"✅ Preprocessors saved to {MODEL_DIR}")

# ================= BUILD POSITIVE PAIRS =================
id_map = {pid: i for i, pid in enumerate(train_df["Profile_ID"])}
XA, XB, y = [], [], []

for _, r in targets.iterrows():
    if r.src_user_id in id_map and r.dst_user_id in id_map:
        XA.append(X_train[id_map[r.src_user_id]])
        XB.append(X_train[id_map[r.dst_user_id]])
        y.append(r.compatibility_score)

XA, XB, y = np.array(XA), np.array(XB), np.array(y)

# Symmetry
XA0, XB0, y0 = XA.copy(), XB.copy(), y.copy()
XA = np.concatenate([XA0, XB0])
XB = np.concatenate([XB0, XA0])
y = np.concatenate([y0, y0])

# ================= NEGATIVE SAMPLING =================
num_pos = len(y0)
idx = np.random.choice(len(X_train), (num_pos, 2), replace=True)
neg_XA = X_train[idx[:, 0]]
neg_XB = X_train[idx[:, 1]]
neg_y = np.zeros(num_pos)

XA = np.concatenate([XA, neg_XA])
XB = np.concatenate([XB, neg_XB])
y = np.concatenate([y, neg_y])

y = (y - y.min()) / (y.max() - y.min() + 1e-8)
p = np.random.permutation(len(y))
XA, XB, y = XA[p], XB[p], y[p]

print(f"📊 Training samples generated: {len(y)}")

# ================= MODEL DEFINITION (STABLE) =================
D = X_train.shape[1]

# Shared Encoder
userNN = tf.keras.Sequential([
    tf.keras.layers.Dense(256, activation="relu", input_shape=(D,)),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(64)
])

A_input = tf.keras.Input(shape=(D,))
B_input = tf.keras.Input(shape=(D,))

VA = tf.keras.layers.LayerNormalization()(userNN(A_input))
VB = tf.keras.layers.LayerNormalization()(userNN(B_input))

# --- INTERACTION FEATURES ---
# Use Subtract layer normally
diff = tf.keras.layers.Subtract()([VA, VB])

# SOLUTION 1: Use keras.ops.abs instead of tf.math.abs
# This is compatible with KerasTensors in Keras 3
diff = keras.ops.abs(diff) 

dot  = tf.keras.layers.Dot(axes=1)([VA, VB])

merged = tf.keras.layers.Concatenate()([VA, VB, diff, dot])

# Scoring
x = tf.keras.layers.Dense(128, activation="relu")(merged)
x = tf.keras.layers.Dropout(0.2)(x)
out = tf.keras.layers.Dense(1, activation="sigmoid")(x)

model = tf.keras.Model([A_input, B_input], out)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="binary_crossentropy")

# ================= TRAIN AND SAVE =================
print("🚀 Starting model training...")
# Set epochs to 15 for faster turnaround; increase back to 40 for final version
model.fit([XA, XB], y, batch_size=64, epochs=15, validation_split=0.2)
model.save(MODEL_PATH)
print(f"✅ Model saved successfully to {MODEL_PATH}")