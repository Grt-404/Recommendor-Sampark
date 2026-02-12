import os
import tensorflow as tf
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_recommender_assets():
    # Since we removed the Lambda layer, we can load it normally!
    model = tf.keras.models.load_model(
        os.path.join(BASE_DIR, "mentor_model.keras")
    )
    
    scaler = joblib.load(os.path.join(BASE_DIR, "scaler.joblib"))
    ohe = joblib.load(os.path.join(BASE_DIR, "ohe.joblib"))
    tfidf = joblib.load(os.path.join(BASE_DIR, "tfidf.joblib"))
    
    return model, scaler, ohe, tfidf