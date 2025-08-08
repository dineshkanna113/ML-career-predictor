import pandas as pd
import numpy as np
import json
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import pickle
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class JobDataPreprocessor:
    def __init__(self):
        """Initialize the job data preprocessor."""
        self.label_encoders = {}
        self.tfidf_vectorizer = None
        self.scaler = StandardScaler()
        self.skills_mapping = {}
        
    def load_data(self, filepath):
        """Load job data from CSV file."""
        try:
            df = pd.read_csv(filepath)
            logger.info(f"Loaded {len(df)} job records from {filepath}")
            return df
        except Exception as e:
            logger.error(f"Error loading data from {filepath}: {e}")
            return None
    
    def clean_text(self, text):
        """Clean and normalize text data."""
        if pd.isna(text):
            return ""
        
        # Convert to string and lowercase
        text = str(text).lower()
        
        # Remove special characters and extra whitespace
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def extract_salary_range(self, salary_info):
        """Extract and normalize salary information."""
        if pd.isna(salary_info) or salary_info == "None":
            return None, None
        
        try:
            # Handle tuple format from scraping
            if isinstance(salary_info, str) and salary_info.startswith('('):
                salary_info = eval(salary_info)
            
            if isinstance(salary_info, tuple) and len(salary_info) >= 2:
                min_salary = salary_info[0]
                max_salary = salary_info[1] if salary_info[1] else salary_info[0]
            else:
                return None, None
            
            # Convert to numeric values
            min_salary = float(str(min_salary).replace(',', ''))
            max_salary = float(str(max_salary).replace(',', ''))
            
            # Convert to annual salary if in thousands
            if min_salary < 1000:  # Assuming it's in thousands
                min_salary *= 1000
                max_salary *= 1000
            
            return min_salary, max_salary
            
        except Exception as e:
            logger.warning(f"Error extracting salary from {salary_info}: {e}")
            return None, None
    
    def normalize_skills(self, skills_list):
        """Normalize and standardize skills."""
        if pd.isna(skills_list) or skills_list == "[]":
            return []
        
        try:
            # Handle string representation of list
            if isinstance(skills_list, str):
                skills_list = eval(skills_list)
            
            if not isinstance(skills_list, list):
                return []
            
            # Normalize skill names
            normalized_skills = []
            for skill in skills_list:
                skill_lower = skill.lower().strip()
                
                # Map variations to standard names
                skill_mapping = {
                    'js': 'javascript',
                    'react.js': 'react',
                    'angular.js': 'angular',
                    'vue.js': 'vue',
                    'nodejs': 'node.js',
                    'postgres': 'postgresql',
                    'ml': 'machine learning',
                    'ai': 'artificial intelligence',
                    'ds': 'data science',
                    'sklearn': 'scikit-learn',
                    'tf': 'tensorflow',
                    'torch': 'pytorch',
                    'css3': 'css',
                    'html5': 'html',
                    'c++': 'cpp',
                    'c#': 'csharp',
                    'rest': 'rest api',
                    'api': 'rest api'
                }
                
                normalized_skill = skill_mapping.get(skill_lower, skill_lower)
                normalized_skills.append(normalized_skill)
            
            return list(set(normalized_skills))  # Remove duplicates
            
        except Exception as e:
            logger.warning(f"Error normalizing skills {skills_list}: {e}")
            return []
    
    def create_skills_features(self, df):
        """Create binary features for each skill."""
        # Collect all unique skills
        all_skills = set()
        for skills in df['skills_normalized']:
            all_skills.update(skills)
        
        # Create binary features for each skill
        for skill in all_skills:
            df[f'skill_{skill.replace(" ", "_")}'] = df['skills_normalized'].apply(
                lambda x: 1 if skill in x else 0
            )
        
        logger.info(f"Created {len(all_skills)} skill features")
        return df, list(all_skills)
    
    def create_text_features(self, df):
        """Create TF-IDF features from job descriptions."""
        # Clean job descriptions
        df['description_clean'] = df['description'].apply(self.clean_text)
        
        # Create TF-IDF features
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8
        )
        
        tfidf_features = self.tfidf_vectorizer.fit_transform(df['description_clean'])
        tfidf_df = pd.DataFrame(
            tfidf_features.toarray(),
            columns=[f'tfidf_{i}' for i in range(tfidf_features.shape[1])]
        )
        
        logger.info(f"Created {tfidf_features.shape[1]} TF-IDF features")
        return tfidf_df
    
    def encode_categorical_features(self, df):
        """Encode categorical features using LabelEncoder."""
        categorical_columns = ['job_category', 'experience_level', 'location']
        
        for col in categorical_columns:
            if col in df.columns:
                le = LabelEncoder()
                df[f'{col}_encoded'] = le.fit_transform(df[col].fillna('Unknown'))
                self.label_encoders[col] = le
                logger.info(f"Encoded {col} with {len(le.classes_)} categories")
        
        return df
    
    def create_derived_features(self, df):
        """Create derived features for better model performance."""
        # Job title length
        df['title_length'] = df['job_title'].str.len()
        
        # Description length
        df['description_length'] = df['description'].str.len()
        
        # Number of skills
        df['num_skills'] = df['skills_normalized'].apply(len)
        
        # Location features (extract state/country)
        df['location_state'] = df['location'].str.extract(r',\s*([A-Z]{2})')[0]
        df['location_country'] = df['location'].str.extract(r',\s*([A-Za-z\s]+)$')[0]
        
        # Company size indicator (based on company name patterns)
        df['is_startup'] = df['company'].str.contains(r'(startup|incubator|accelerator)', case=False).astype(int)
        df['is_faang'] = df['company'].str.contains(r'(google|facebook|amazon|apple|netflix|microsoft)', case=False).astype(int)
        
        # Remote work indicator
        df['is_remote'] = df['description'].str.contains(r'(remote|work from home|wfh)', case=False).astype(int)
        
        logger.info("Created derived features")
        return df
    
    def prepare_features(self, df):
        """Prepare all features for model training."""
        logger.info("Starting feature preparation...")
        
        # Clean and normalize data
        df['job_title'] = df['job_title'].apply(self.clean_text)
        df['description'] = df['description'].apply(self.clean_text)
        
        # Extract salary information
        salary_data = df['salary_info'].apply(self.extract_salary_range)
        df['min_salary'] = [x[0] if x else None for x in salary_data]
        df['max_salary'] = [x[1] if x else None for x in salary_data]
        df['avg_salary'] = df.apply(
            lambda row: (row['min_salary'] + row['max_salary']) / 2 
            if row['min_salary'] and row['max_salary'] else None, axis=1
        )
        
        # Normalize skills
        df['skills_normalized'] = df['skills'].apply(self.normalize_skills)
        
        # Create skills features
        df, all_skills = self.create_skills_features(df)
        
        # Create text features
        tfidf_df = self.create_text_features(df)
        
        # Encode categorical features
        df = self.encode_categorical_features(df)
        
        # Create derived features
        df = self.create_derived_features(df)
        
        # Combine all features
        feature_columns = [
            'title_length', 'description_length', 'num_skills',
            'min_salary', 'max_salary', 'avg_salary',
            'is_remote', 'is_startup', 'is_faang',
            'job_category_encoded', 'experience_level_encoded'
        ]
        
        # Add skill features
        skill_columns = [col for col in df.columns if col.startswith('skill_')]
        feature_columns.extend(skill_columns)
        
        # Create feature matrix
        X = df[feature_columns].fillna(0)
        
        # Add TF-IDF features
        tfidf_columns = [col for col in tfidf_df.columns if col.startswith('tfidf_')]
        X_tfidf = tfidf_df[tfidf_columns]
        
        # Combine numerical and TF-IDF features
        X_combined = pd.concat([X, X_tfidf], axis=1)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X_combined)
        X_final = pd.DataFrame(X_scaled, columns=X_combined.columns, index=X_combined.index)
        
        logger.info(f"Prepared {X_final.shape[1]} features for {X_final.shape[0]} samples")
        
        return X_final, df
    
    def save_preprocessor(self, filepath):
        """Save the preprocessor state for later use."""
        preprocessor_state = {
            'label_encoders': self.label_encoders,
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'scaler': self.scaler,
            'skills_mapping': self.skills_mapping
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(preprocessor_state, f)
        
        logger.info(f"Saved preprocessor state to {filepath}")
    
    def load_preprocessor(self, filepath):
        """Load the preprocessor state."""
        with open(filepath, 'rb') as f:
            preprocessor_state = pickle.load(f)
        
        self.label_encoders = preprocessor_state['label_encoders']
        self.tfidf_vectorizer = preprocessor_state['tfidf_vectorizer']
        self.scaler = preprocessor_state['scaler']
        self.skills_mapping = preprocessor_state['skills_mapping']
        
        logger.info(f"Loaded preprocessor state from {filepath}")

def main():
    """Main function to preprocess job data."""
    # Initialize preprocessor
    preprocessor = JobDataPreprocessor()
    
    # Load data
    df = preprocessor.load_data('data/linkedin_jobs.csv')
    
    if df is not None and len(df) > 0:
        # Prepare features
        X, processed_df = preprocessor.prepare_features(df)
        
        # Save processed data
        X.to_csv('data/processed_features.csv', index=False)
        processed_df.to_csv('data/processed_jobs.csv', index=False)
        
        # Save preprocessor state
        preprocessor.save_preprocessor('model/preprocessor.pkl')
        
        logger.info("Data preprocessing completed successfully")
    else:
        logger.error("No data to preprocess")

if __name__ == "__main__":
    main()
