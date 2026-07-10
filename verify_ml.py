import os
import sys
import numpy as np
import pandas as pd
import django

# Setup Django Environment to access setting paths if needed
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'waste_management.settings')
try:
    django.setup()
    print("Django environment configured successfully.")
except Exception as e:
    print(f"Django setup skipped/failed: {e}")

from clustering.ml_engine import (
    preprocess_csv, fit_transform_features, generate_partial_multiviews, 
    train_clustering_and_lda, predict_single_waste
)

# 1. Generate Sample CSV
def generate_sample_dataset():
    print("Generating sample CSV dataset...")
    np.random.seed(42)
    n_samples = 200
    
    waste_types = [
        "Plastic Soda Bottle", "Polystyrene Box", "PVC Pipe Fragment", 
        "Cardboard Shipping Box", "Office Paper Shreds", "Newsprint Sheet",
        "Banana Peelings", "Leftover Veggie Scrap", "Spent Coffee Grounds",
        "Clear Glass Jar", "Broken Window Piece", "Soda Can (Alum)", 
        "Iron Reinforcement Bar", "Copper Wiring Scraps", "Dead Lead-Acid Battery",
        "Defunct Smartphone Panel", "Fluorescent Light Tube", "Used Medical Syringe"
    ]
    
    material_categories = ["Plastic", "Organic", "Metal", "Glass", "Paper", "Hazardous", "E-Waste", "Other"]
    
    data = {
        'waste_type': np.random.choice(waste_types, n_samples),
        'weight': np.round(np.random.uniform(0.1, 50.0, n_samples), 2),
        'moisture_content': np.round(np.random.uniform(0.0, 95.0, n_samples), 1),
        'toxicity_level': np.round(np.random.uniform(0.0, 10.0, n_samples), 2),
        'recyclability_score': np.round(np.random.uniform(0.0, 10.0, n_samples), 2),
        'processing_cost': np.round(np.random.uniform(0.05, 5.00, n_samples), 2),
        'recovery_rate': np.round(np.random.uniform(10.0, 99.0, n_samples), 1),
        'material_category': np.random.choice(material_categories, n_samples)
    }
    
    # Introduce random missing values into 10% of records to test median/mode imputation
    df = pd.DataFrame(data)
    for col in ['weight', 'moisture_content', 'toxicity_level', 'recyclability_score', 'processing_cost', 'recovery_rate']:
        mask = np.random.rand(n_samples) < 0.1
        df.loc[mask, col] = np.nan
        
    for col in ['material_category', 'waste_type']:
        mask = np.random.rand(n_samples) < 0.05
        df.loc[mask, col] = np.nan
        
    csv_file = "waste_data_sample.csv"
    df.to_csv(csv_file, index=False)
    print(f"Sample dataset saved to current directory as '{csv_file}'.")
    return csv_file

# 2. Run Pipeline Test
def test_ml_pipeline(csv_path):
    print("\nReading generated CSV file...")
    df = pd.read_csv(csv_path)
    
    print("\nExecuting preprocessing parser...")
    df_clean = preprocess_csv(df)
    print(f"Preprocessing completed. Unique records count: {len(df_clean)}")
    assert df_clean.isna().sum().sum() == 0, "Error: NaNs left after preprocessing!"
    
    print("\nExecuting scale/encoding transforms...")
    scaled_df, scalers, encoders = fit_transform_features(df_clean)
    print("Features transform completed successfully.")
    
    print("\nGenerating Partial Multi-Views representation...")
    X_combined, V1, V2, V3 = generate_partial_multiviews(scaled_df, missing_rate=0.20)
    print(f"Combined representations matrix dimensions: {X_combined.shape}")
    print(f"View 1 Dimensions: {V1.shape}")
    print(f"View 2 Dimensions: {V2.shape}")
    print(f"View 3 Dimensions: {V3.shape}")
    
    print("\nTraining K-Means (k=4) and LDA Projection Classifiers...")
    kmeans, lda, labels, lda_coords, sil_score, db_score, ch_score = train_clustering_and_lda(X_combined, df_clean)
    print("-" * 50)
    print(f"Model trained successfully. Evaluation metrics:")
    print(f"- Silhouette Score: {sil_score:.4f}")
    print(f"- Davies-Bouldin Index: {db_score:.4f}")
    print(f"- Calinski-Harabasz Score: {ch_score:.4f}")
    print("-" * 50)
    
    assert 0.0 <= ch_score, "CH Score check failed."
    print("Metrics assertions passed.")
    
    print("\nTesting single-item prediction engine query...")
    cluster_label, recommendation = predict_single_waste(
        weight=2.5,
        moisture_content=15.0,
        toxicity_level=0.5,
        recyclability_score=9.0,
        processing_cost=0.15,
        recovery_rate=95.0,
        material_category="Plastic",
        waste_type="PET Bottle"
    )
    print(f"Query Result: {cluster_label}")
    print(f"Strategy: {recommendation}")
    print("\nAll ML components verified successfully!")

if __name__ == "__main__":
    csv_file = generate_sample_dataset()
    test_ml_pipeline(csv_file)
