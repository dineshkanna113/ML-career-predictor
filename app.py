from flask import Flask, render_template, request, jsonify, session
import pandas as pd
import numpy as np
import pickle
import json
import os
import logging
from datetime import datetime
import sys

# Add project paths to system path
sys.path.append('src')
sys.path.append('model')

from src.preprocess import JobDataPreprocessor
from model.train_model import CareerPredictor

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = 'ai_career_predictor_secret_key'

# Global variables for models and preprocessor
predictor = None
preprocessor = None

def load_models():
    """Load trained models and preprocessor."""
    global predictor, preprocessor
    
    try:
        # Load preprocessor
        preprocessor = JobDataPreprocessor()
        if os.path.exists('model/preprocessor.pkl'):
            preprocessor.load_preprocessor('model/preprocessor.pkl')
            logger.info("Loaded preprocessor")
        
        # Load predictor
        predictor = CareerPredictor()
        if os.path.exists('model/salary_model.pkl'):
            predictor.load_models()
            logger.info("Loaded trained models")
        else:
            logger.warning("No trained models found")
            
    except Exception as e:
        logger.error(f"Error loading models: {e}")

def create_sample_data():
    """Create sample job data for demonstration."""
    sample_jobs = [
        {
            'job_title': 'Software Engineer',
            'company': 'Tech Corp',
            'location': 'San Francisco, CA',
            'description': 'We are looking for a Python developer with experience in React and AWS.',
            'skills': ['python', 'react', 'aws', 'javascript'],
            'salary_info': (80000, 120000),
            'experience_level': 'Mid',
            'job_category': 'Software Development',
            'url': 'https://example.com/job1',
            'scraped_date': datetime.now().isoformat()
        },
        {
            'job_title': 'Data Scientist',
            'company': 'Data Inc',
            'location': 'New York, NY',
            'description': 'Join our team to work on machine learning projects using Python and TensorFlow.',
            'skills': ['python', 'machine learning', 'tensorflow', 'pandas'],
            'salary_info': (90000, 140000),
            'experience_level': 'Senior',
            'job_category': 'Data Science',
            'url': 'https://example.com/job2',
            'scraped_date': datetime.now().isoformat()
        },
        {
            'job_title': 'DevOps Engineer',
            'company': 'Cloud Solutions',
            'location': 'Austin, TX',
            'description': 'Manage cloud infrastructure using Docker, Kubernetes, and AWS.',
            'skills': ['docker', 'kubernetes', 'aws', 'git'],
            'salary_info': (85000, 130000),
            'experience_level': 'Mid',
            'job_category': 'DevOps',
            'url': 'https://example.com/job3',
            'scraped_date': datetime.now().isoformat()
        }
    ]
    
    # Save sample data
    df = pd.DataFrame(sample_jobs)
    df.to_csv('data/linkedin_jobs.csv', index=False)
    logger.info("Created sample job data")

def prepare_user_features(user_data):
    """Prepare user input features for prediction."""
    # Create a feature vector based on user input
    feature_vector = {}
    
    # Basic features
    feature_vector['title_length'] = len(user_data.get('job_title', ''))
    feature_vector['description_length'] = len(user_data.get('description', ''))
    feature_vector['num_skills'] = len(user_data.get('skills', []))
    
    # Salary features (if provided)
    feature_vector['min_salary'] = user_data.get('min_salary', 0)
    feature_vector['max_salary'] = user_data.get('max_salary', 0)
    feature_vector['avg_salary'] = (user_data.get('min_salary', 0) + user_data.get('max_salary', 0)) / 2
    
    # Binary features
    feature_vector['is_remote'] = 1 if user_data.get('remote_work', False) else 0
    feature_vector['is_startup'] = 1 if user_data.get('company_type') == 'startup' else 0
    feature_vector['is_faang'] = 1 if user_data.get('company_type') == 'faang' else 0
    
    # Categorical encodings
    feature_vector['job_category_encoded'] = 0  # Default to Software Development
    feature_vector['experience_level_encoded'] = 0  # Default to Entry
    
    # Skill features (binary)
    all_skills = [
        'python', 'java', 'javascript', 'react', 'angular', 'vue', 'node.js',
        'sql', 'mongodb', 'postgresql', 'mysql', 'aws', 'azure', 'gcp',
        'docker', 'kubernetes', 'git', 'jenkins', 'agile', 'scrum',
        'machine learning', 'ai', 'artificial intelligence', 'data science',
        'pandas', 'numpy', 'scikit-learn', 'tensorflow', 'pytorch',
        'html', 'css', 'bootstrap', 'jquery', 'php', 'c++', 'c#',
        'ruby', 'go', 'rust', 'swift', 'kotlin', 'scala', 'r',
        'tableau', 'power bi', 'excel', 'spark', 'hadoop', 'kafka',
        'redis', 'elasticsearch', 'graphql', 'rest api', 'microservices'
    ]
    
    user_skills = [skill.lower() for skill in user_data.get('skills', [])]
    
    for skill in all_skills:
        feature_vector[f'skill_{skill.replace(" ", "_")}'] = 1 if skill in user_skills else 0
    
    # TF-IDF features (simplified - would need proper vectorizer)
    tfidf_features = [0] * 1000  # Placeholder for TF-IDF features
    for i in range(1000):
        feature_vector[f'tfidf_{i}'] = tfidf_features[i]
    
    return pd.DataFrame([feature_vector])

@app.route('/')
def index():
    """Main page of the application."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests."""
    try:
        # Get user input
        user_data = request.json
        
        # Prepare features
        features = prepare_user_features(user_data)
        
        # Make predictions
        predictions = {}
        
        if predictor and 'salary' in predictor.models:
            salary_pred = predictor.predict_salary(features)[0]
            predictions['salary'] = {
                'predicted': int(salary_pred),
                'range': f"${int(salary_pred * 0.8):,} - ${int(salary_pred * 1.2):,}"
            }
        
        if predictor and 'job_category' in predictor.models:
            category_pred = predictor.predict_job_category(features)[0]
            predictions['job_category'] = category_pred
        
        if predictor and 'experience_level' in predictor.models:
            exp_pred = predictor.predict_experience_level(features)[0]
            predictions['experience_level'] = exp_pred
        
        if predictor and 'remote_work' in predictor.models:
            remote_prob = predictor.predict_remote_work(features)[0]
            predictions['remote_work'] = {
                'probability': round(remote_prob * 100, 1),
                'likely': remote_prob > 0.5
            }
        
        # Add recommendations
        recommendations = generate_recommendations(user_data, predictions)
        predictions['recommendations'] = recommendations
        
        return jsonify({
            'success': True,
            'predictions': predictions
        })
        
    except Exception as e:
        logger.error(f"Error in prediction: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

def generate_recommendations(user_data, predictions):
    """Generate career recommendations based on predictions."""
    recommendations = []
    
    # Salary recommendations
    if 'salary' in predictions:
        salary = predictions['salary']['predicted']
        if salary < 70000:
            recommendations.append("Consider upskilling in high-demand technologies like cloud computing or machine learning to increase your earning potential.")
        elif salary > 120000:
            recommendations.append("You're in a strong position. Consider focusing on leadership skills or specialized technologies to advance further.")
    
    # Skill recommendations
    user_skills = set(skill.lower() for skill in user_data.get('skills', []))
    
    high_demand_skills = ['python', 'aws', 'machine learning', 'docker', 'kubernetes']
    missing_skills = [skill for skill in high_demand_skills if skill not in user_skills]
    
    if missing_skills:
        recommendations.append(f"Consider learning: {', '.join(missing_skills[:3])} to increase your market value.")
    
    # Remote work recommendations
    if 'remote_work' in predictions:
        if predictions['remote_work']['likely']:
            recommendations.append("Your profile suggests good remote work opportunities. Focus on communication and self-management skills.")
        else:
            recommendations.append("Consider developing skills that are in high demand for remote positions.")
    
    # Career path recommendations
    if 'job_category' in predictions:
        category = predictions['job_category']
        if category == 'Software Development':
            recommendations.append("Consider specializing in full-stack development or cloud architecture for career growth.")
        elif category == 'Data Science':
            recommendations.append("Focus on machine learning and big data technologies to advance in this field.")
        elif category == 'DevOps':
            recommendations.append("Consider learning infrastructure as code and security practices.")
    
    return recommendations

@app.route('/api/skills')
def get_skills():
    """Get available skills for autocomplete."""
    skills = [
        'Python', 'Java', 'JavaScript', 'React', 'Angular', 'Vue.js', 'Node.js',
        'SQL', 'MongoDB', 'PostgreSQL', 'MySQL', 'AWS', 'Azure', 'GCP',
        'Docker', 'Kubernetes', 'Git', 'Jenkins', 'Agile', 'Scrum',
        'Machine Learning', 'AI', 'Data Science', 'Pandas', 'NumPy',
        'Scikit-learn', 'TensorFlow', 'PyTorch', 'HTML', 'CSS', 'Bootstrap',
        'jQuery', 'PHP', 'C++', 'C#', 'Ruby', 'Go', 'Rust', 'Swift',
        'Kotlin', 'Scala', 'R', 'Tableau', 'Power BI', 'Excel', 'Spark',
        'Hadoop', 'Kafka', 'Redis', 'Elasticsearch', 'GraphQL', 'REST API'
    ]
    return jsonify(skills)

@app.route('/api/sample-data')
def get_sample_data():
    """Get sample job data for demonstration."""
    try:
        df = pd.read_csv('data/linkedin_jobs.csv')
        return jsonify(df.to_dict('records'))
    except:
        return jsonify([])

@app.route('/train')
def train_models():
    """Train models endpoint (for development)."""
    try:
        # Create sample data if none exists
        if not os.path.exists('data/linkedin_jobs.csv'):
            create_sample_data()
        
        # Preprocess data
        from src.preprocess import main as preprocess_main
        preprocess_main()
        
        # Train models
        from model.train_model import main as train_main
        train_main()
        
        # Reload models
        load_models()
        
        return jsonify({'success': True, 'message': 'Models trained successfully'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    # Load models on startup
    load_models()
    
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000)
