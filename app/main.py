from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import numpy as np
import pandas as pd
from app.models import load_recommender_assets

app = FastAPI()

# 1. Load everything once when the server starts
# This makes the API extremely fast because it doesn't reload the "brain" every time
try:
    model, scaler, ohe, tfidf = load_recommender_assets()
    print("✅ Siamese Recommender Assets Loaded Successfully")
except Exception as e:
    print(f"❌ Error loading assets: {e}")

# 2. Define the Data Schema (The "Contract" with Node.js)
class UserProfile(BaseModel):
    id: str
    Age: float
    Gender: str
    Role: str
    Seniority_Level: str
    Industry: str
    Location_City: str
    Business_Interests: str
    Business_Objectives: str
    Constraints: str
    Company_Size_Employees: float

class RecommendRequest(BaseModel):
    student: UserProfile
    alumni: List[UserProfile]

# 3. The Transformation Pipeline
def prepare_vectors(profiles: List[UserProfile]):
    # Convert incoming JSON objects to a DataFrame for processing
    df = pd.DataFrame([p.dict() for p in profiles])
    
    # Numerical Scaling (Age, Company Size)
    num_data = scaler.transform(df[["Age", "Company_Size_Employees"]])
    
    # Categorical Encoding
    cat_cols = ["Gender", "Role", "Seniority_Level", "Industry", "Location_City"]
    cat_data = ohe.transform(df[cat_cols].fillna("missing"))
    
    # Textual Feature Extraction (TF-IDF)
    text_cols = ["Business_Interests", "Business_Objectives", "Constraints"]
    text_combined = df[text_cols].fillna("").agg(" ".join, axis=1)
    text_data = tfidf.transform(text_combined).toarray()
    
    # Concatenate into a single feature vector
    return np.hstack([num_data, cat_data, text_data])

# 4. The Recommendation Endpoint
@app.post("/recommend")
async def recommend(request: RecommendRequest):
    if not model:
        raise HTTPException(status_code=500, detail="Model weights not found on server.")

    try:
        # Vectorize the student (1 profile)
        student_vec = prepare_vectors([request.student]) 
        
        # Vectorize all alumni (N profiles)
        alumni_vecs = prepare_vectors(request.alumni)
        
        N = len(alumni_vecs)
        
        # SIAMESE LOGIC: 
        # Repeat the student vector N times to create pairs for the model
        # [Student] vs [Alumnus 1]
        # [Student] vs [Alumnus 2] ...
        student_input = np.repeat(student_vec, N, axis=0)
        
        # Run inference using the trained weights
        # The model uses the Subtraction (diff) and Dot Product layers you defined
        predictions = model.predict([student_input, alumni_vecs]).flatten()
        
        # Format the output for Node.js
        results = []
        for i in range(N):
            results.append({
                "alumni_id": request.alumni[i].id,
                "compatibilityScore": round(float(predictions[i]) * 100, 2)
            })
        
        # Sort by best matches first
        results.sort(key=lambda x: x["compatibilityScore"], reverse=True)
        
        return {"recommendations": results}

    except Exception as e:
        print(f"Prediction Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))