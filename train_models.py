#!/usr/bin/env python3
"""
Script to train models for AI Career Predictor
"""
import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime

# Add project paths to system path
sys.path.append('src')
sys.path.append('model')
sys.path.append('utils')

from src.preprocess import JobDataPreprocessor
from model.train_model import CareerPredictor
from config import get_config

def main():
    """Train models with sample data"""
    print("Starting model training...")
    
    # Load configuration
    config = get_config()
    
    try:
        # Load and preprocess data
        print("Loading data...")
        data_path = os.path.join(config.DATA_DIR, 'linkedin_jobs.csv')
        
        if not os.path.exists(data_path):
            print(f"Data file not found: {data_path}")
            return
        
        df = pd.read_csv(data_path)
        print(f"Loaded {len(df)} job records")
        
        # Initialize preprocessor
        print("Initializing preprocessor...")
        preprocessor = JobDataPreprocessor()
        
        # Preprocess data
        print("Preprocessing data...")
        processed_data = preprocessor.prepare_features(df)
        
        # Save preprocessor
        print("Saving preprocessor...")
        os.makedirs(config.MODEL_DIR, exist_ok=True)
        preprocessor.save_preprocessor(config.PREPROCESSOR_FILE)
        
        # Initialize predictor
        print("Initializing predictor...")
        predictor = CareerPredictor()
        
        # Train models
        print("Training models...")
        X, df = processed_data
        predictor.train_all_models(X, df)
        
        # Save models
        print("Saving models...")
        predictor.save_models()
        
        print("Model training completed successfully!")
        print(f"Models saved in: {config.MODEL_DIR}")
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
