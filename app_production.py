"""
Production-ready Flask application for AI Career Predictor
"""
from flask import Flask, render_template, request, jsonify, session, abort
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import pandas as pd
import numpy as np
import pickle
import json
import os
import sys
from datetime import datetime
import time
from functools import wraps
import threading
import subprocess
from werkzeug.utils import secure_filename

# Add project paths to system path
sys.path.append('src')
sys.path.append('model')
sys.path.append('utils')

from config import get_config
from utils.logger import setup_logger, log_prediction_request, log_error
from utils.validators import validate_prediction_request, ValidationError, log_validation_error, validate_api_key
from utils.cache import get_cached_prediction, cache_prediction, get_cached_skills, cache_skills_list
from src.preprocess import JobDataPreprocessor
from model.train_model import CareerPredictor

# Initialize configuration
config = get_config()

# Set up logging
logger = setup_logger('ai_career_predictor')

# Initialize Flask app
app = Flask(__name__)
app.config.from_object(config)

# Enable CORS
CORS(app, origins=config.CORS_ORIGINS)

# Set up rate limiting
limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=[config.API_RATE_LIMIT]
)

# Global variables for models and preprocessor
predictor = None
preprocessor = None
training_status = {
    'state': 'idle',  # idle | running | success | error
    'started_at': None,
    'ended_at': None,
    'error': None,
    'logs': ''
}

def require_api_key(f):
    """Decorator to require API key for certain endpoints"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        api_key = request.headers.get('X-API-Key')
        if not api_key or not validate_api_key(api_key):
            abort(401, description="Invalid or missing API key")
        return f(*args, **kwargs)
    return decorated_function

def handle_errors(f):
    """Decorator to handle errors gracefully"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        try:
            return f(*args, **kwargs)
        except ValidationError as e:
            log_validation_error(e, request.get_json() or {})
            return jsonify({
                'success': False,
                'error': 'Validation error',
                'details': str(e)
            }), 400
        except Exception as e:
            log_error(e, {
                'endpoint': request.endpoint,
                'method': request.method,
                'data': request.get_json() or {}
            })
            return jsonify({
                'success': False,
                'error': 'Internal server error',
                'message': 'An unexpected error occurred'
            }), 500
    return decorated_function

def load_models():
    """Load trained models and preprocessor with error handling"""
    global predictor, preprocessor
    
    try:
        logger.info("Loading models and preprocessor...")
        
        # Load preprocessor
        preprocessor = JobDataPreprocessor()
        if os.path.exists(config.PREPROCESSOR_FILE):
            preprocessor.load_preprocessor(config.PREPROCESSOR_FILE)
            logger.info("Preprocessor loaded successfully")
        else:
            logger.warning("Preprocessor file not found")
        
        # Load predictor
        predictor = CareerPredictor()
        if os.path.exists(f'{config.MODEL_DIR}salary_model.pkl'):
            predictor.load_models()
            logger.info("Models loaded successfully")
        else:
            logger.warning("Model files not found")
            
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        raise

def create_sample_data():
    """Create sample job data for demonstration"""
    try:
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
        os.makedirs(config.DATA_DIR, exist_ok=True)
        df.to_csv(f'{config.DATA_DIR}linkedin_jobs.csv', index=False)
        logger.info("Sample job data created successfully")
        
    except Exception as e:
        logger.error(f"Error creating sample data: {e}")
        raise

def _merge_and_save_dataset(new_df: pd.DataFrame, mode: str = 'append') -> dict:
    """Merge uploaded dataset into the main CSV with basic validation and deduplication.

    Args:
        new_df: DataFrame loaded from uploaded file
        mode: 'append' to merge, 'replace' to overwrite

    Returns:
        Dict with counts about merge result
    """
    os.makedirs(config.DATA_DIR, exist_ok=True)
    target_path = f"{config.DATA_DIR}linkedin_jobs.csv"

    required_cols = {
        'job_title', 'company', 'location', 'salary_info', 'experience_level',
        'remote_work', 'job_category', 'skills', 'description'
    }

    missing = sorted(list(required_cols - set(map(str, new_df.columns))))
    if missing:
        raise ValidationError(f"Missing required columns: {', '.join(missing)}")

    before_rows = 0
    if mode == 'append' and os.path.exists(target_path):
        try:
            existing = pd.read_csv(target_path)
            before_rows = len(existing)
            combined = pd.concat([existing, new_df], ignore_index=True)
        except Exception:
            combined = new_df.copy()
    else:
        combined = new_df.copy()

    # Normalize key string columns for dedupe
    for col in ['job_title', 'company', 'location', 'description']:
        if col in combined.columns:
            combined[col] = combined[col].astype(str).str.strip()

    # Deduplicate based on core fields
    combined_dedup = combined.drop_duplicates(
        subset=['job_title', 'company', 'location', 'description'], keep='last'
    )

    combined_dedup.to_csv(target_path, index=False)

    return {
        'mode': mode,
        'previous_rows': before_rows,
        'uploaded_rows': len(new_df),
        'final_rows': len(combined_dedup)
    }

def prepare_user_features(user_data):
    """Prepare user input features for prediction with validation"""
    try:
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
        
        # Skill features (binary) - Comprehensive list covering all career paths
        all_skills = [
            # Programming Languages
            'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'php', 'ruby', 'go', 'rust', 'swift', 'kotlin', 'scala', 'r', 'matlab', 'vhdl', 'verilog',
            
            # Web Technologies
            'html', 'css', 'react', 'angular', 'vue.js', 'node.js', 'express.js', 'django', 'flask', 'spring boot', 'asp.net', 'bootstrap', 'jquery',
            
            # Databases
            'sql', 'mongodb', 'postgresql', 'mysql', 'redis', 'cassandra', 'dynamodb', 'oracle', 'sql server', 'elasticsearch',
            
            # Cloud & DevOps
            'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'terraform', 'jenkins', 'gitlab ci', 'github actions', 'monitoring', 'logging',
            
            # Data Science & ML
            'machine learning', 'ai', 'artificial intelligence', 'data science', 'pandas', 'numpy', 'scikit-learn', 'tensorflow', 'pytorch', 'deep learning',
            
            # Data Analysis & Visualization
            'tableau', 'power bi', 'excel', 'spark', 'hadoop', 'kafka', 'statistics', 'data analysis', 'data visualization', 'jupyter',
            
            # Design & UX
            'figma', 'adobe creative suite', 'sketch', 'invision', 'adobe xd', 'prototyping', 'user research', 'ui design', 'ux design',
            
            # Project Management
            'agile', 'scrum', 'kanban', 'jira', 'confluence', 'product strategy', 'user research', 'analytics', 'stakeholder management',
            
            # Mobile Development
            'react native', 'flutter', 'mobile development', 'ios development', 'android development', 'cross-platform development',
            
            # Security
            'penetration testing', 'network security', 'cryptography', 'compliance', 'security', 'ethical hacking', 'threat modeling',
            
            # Testing & QA
            'selenium', 'cypress', 'junit', 'test automation', 'api testing', 'quality assurance', 'test-driven development',
            
            # Hardware Engineering
            'vlsi', 'fpga', 'pcb design', 'verilog', 'vhdl', 'cadence', 'asic design', 'digital design', 'analog design', 'computer architecture', 'embedded systems',
            
            # Electrical Engineering
            'circuit design', 'power systems', 'control systems', 'matlab', 'simulink', 'power electronics', 'electronics', 'signal processing', 'microcontrollers', 'arduino', 'raspberry pi',
            
            # Mechanical Engineering
            'cad', 'solidworks', 'finite element analysis', 'thermodynamics', 'manufacturing', '3d modeling', 'autocad', 'ansys', 'fluid dynamics', 'heat transfer', 'mechanics',
            
            # Chemical Engineering
            'process design', 'thermodynamics', 'unit operations', 'aspen plus', 'safety', 'reaction engineering', 'transport phenomena', 'separation processes', 'plant design',
            
            # Civil Engineering
            'structural analysis', 'autocad', 'construction management', 'environmental impact', 'concrete design', 'steel design', 'foundation engineering', 'transportation engineering', 'water resources',
            
            # Aerospace Engineering
            'aerodynamics', 'flight dynamics', 'cfd', 'aircraft design', 'propulsion', 'space systems', 'orbital mechanics', 'avionics', 'flight control systems',
            
            # Biomedical Engineering
            'medical devices', 'fda regulations', 'matlab', 'labview', 'clinical trials', 'biomechanics', 'biomaterials', 'medical imaging', 'prosthetics', 'tissue engineering',
            
            # Biotechnology
            'molecular biology', 'pcr', 'dna sequencing', 'cell culture', 'crispr', 'gene editing', 'protein expression', 'bioinformatics', 'fermentation', 'bioreactors',
            
            # Robotics Engineering
            'ros', 'computer vision', 'control systems', 'machine learning', 'sensors', 'actuators', 'path planning', 'slam', 'robot operating system', 'automation',
            
            # Materials Engineering
            'materials science', 'characterization', 'polymer chemistry', 'nanotechnology', 'metallurgy', 'ceramics', 'composites', 'x-ray diffraction', 'electron microscopy',
            
            # Nuclear Engineering
            'nuclear physics', 'reactor design', 'radiation safety', 'nuclear codes', 'neutron transport', 'thermal hydraulics', 'nuclear fuel cycle', 'radiation protection',
            
            # Environmental Engineering
            'environmental impact assessment', 'waste management', 'air quality', 'sustainability', 'water treatment', 'pollution control', 'environmental modeling', 'climate change',
            
            # Petroleum Engineering
            'reservoir engineering', 'drilling', 'production optimization', 'well logging', 'enhanced oil recovery', 'formation evaluation', 'well testing', 'reservoir simulation',
            
            # Telecommunications
            '5g networks', 'fiber optics', 'network planning', 'wireless communication', 'signal processing', 'antenna design', 'network security', 'protocols',
            
            # Industrial Engineering
            'process optimization', 'lean manufacturing', 'six sigma', 'supply chain', 'operations research', 'quality control', 'ergonomics', 'facility planning',
            
            # Computer Engineering
            'computer architecture', 'digital design', 'embedded systems', 'vlsi', 'microprocessors', 'computer networks', 'operating systems', 'digital logic',
            
            # Optical Engineering
            'optics', 'photonics', 'laser systems', 'fiber optics', 'optical design', 'interferometry', 'spectroscopy', 'optical coatings', 'lens design',
            
            # Acoustic Engineering
            'acoustics', 'audio engineering', 'signal processing', 'sound design', 'noise control', 'vibration analysis', 'audio systems', 'acoustic modeling',
            
            # Mechatronics Engineering
            'control systems', 'robotics', 'automation', 'plc programming', 'sensors', 'actuators', 'system integration', 'industrial automation', 'motion control',
            
            # Soft Skills
            'leadership', 'communication', 'problem solving', 'team collaboration', 'time management', 'critical thinking', 'mentoring',
            
            # Additional Technologies
            'graphql', 'rest api', 'microservices', 'serverless', 'blockchain', 'iot', 'ar', 'vr', 'game development'
        ]
        
        user_skills = [skill.lower() for skill in user_data.get('skills', [])]
        
        for skill in all_skills:
            feature_vector[f'skill_{skill.replace(" ", "_")}'] = 1 if skill in user_skills else 0
        
        # TF-IDF features (simplified - would need proper vectorizer)
        tfidf_features = [0] * 1000  # Placeholder for TF-IDF features
        for i in range(1000):
            feature_vector[f'tfidf_{i}'] = tfidf_features[i]
        
        return pd.DataFrame([feature_vector])
        
    except Exception as e:
        logger.error(f"Error preparing user features: {e}")
        raise

def generate_recommendations(user_data, predictions):
    """Generate career recommendations based on predictions and user profile"""
    try:
        recommendations = []
        user_skills = set(skill.lower() for skill in user_data.get('skills', []))
        job_title = user_data.get('job_title', '').lower()
        experience_level = user_data.get('experience_level', '')
        
        # Career-specific recommendations based on job title
        if any(word in job_title for word in ['hardware', 'vlsi', 'fpga', 'asic', 'pcb']):
            hardware_skills = ['vlsi', 'fpga', 'verilog', 'vhdl', 'cadence', 'pcb design', 'digital design']
            missing_hardware_skills = [skill for skill in hardware_skills if skill not in user_skills]
            if missing_hardware_skills:
                recommendations.append(f"Master hardware design: {', '.join(missing_hardware_skills[:3])}")
            recommendations.append("Focus on semiconductor design and verification methodologies.")
            
        elif any(word in job_title for word in ['electrical', 'circuit', 'power', 'electronics']):
            electrical_skills = ['circuit design', 'power systems', 'matlab', 'simulink', 'power electronics', 'signal processing']
            missing_electrical_skills = [skill for skill in electrical_skills if skill not in user_skills]
            if missing_electrical_skills:
                recommendations.append(f"Develop electrical engineering skills: {', '.join(missing_electrical_skills[:3])}")
            recommendations.append("Focus on power systems and industrial automation.")
            
        elif any(word in job_title for word in ['mechanical', 'cad', 'solidworks', 'thermodynamics']):
            mechanical_skills = ['cad', 'solidworks', 'finite element analysis', 'thermodynamics', 'manufacturing', '3d modeling']
            missing_mechanical_skills = [skill for skill in mechanical_skills if skill not in user_skills]
            if missing_mechanical_skills:
                recommendations.append(f"Master mechanical design: {', '.join(missing_mechanical_skills[:3])}")
            recommendations.append("Focus on 3D modeling and manufacturing processes.")
            
        elif any(word in job_title for word in ['chemical', 'process', 'aspen', 'reactor']):
            chemical_skills = ['process design', 'thermodynamics', 'aspen plus', 'safety', 'reaction engineering']
            missing_chemical_skills = [skill for skill in chemical_skills if skill not in user_skills]
            if missing_chemical_skills:
                recommendations.append(f"Develop chemical engineering skills: {', '.join(missing_chemical_skills[:3])}")
            recommendations.append("Focus on process optimization and safety protocols.")
            
        elif any(word in job_title for word in ['civil', 'structural', 'construction', 'infrastructure']):
            civil_skills = ['structural analysis', 'autocad', 'construction management', 'concrete design', 'steel design']
            missing_civil_skills = [skill for skill in civil_skills if skill not in user_skills]
            if missing_civil_skills:
                recommendations.append(f"Master civil engineering: {', '.join(missing_civil_skills[:3])}")
            recommendations.append("Focus on structural analysis and project management.")
            
        elif any(word in job_title for word in ['aerospace', 'aircraft', 'aviation', 'flight']):
            aerospace_skills = ['aerodynamics', 'flight dynamics', 'cfd', 'aircraft design', 'propulsion']
            missing_aerospace_skills = [skill for skill in aerospace_skills if skill not in user_skills]
            if missing_aerospace_skills:
                recommendations.append(f"Develop aerospace skills: {', '.join(missing_aerospace_skills[:3])}")
            recommendations.append("Focus on aerodynamics and propulsion systems.")
            
        elif any(word in job_title for word in ['biomedical', 'medical device', 'biomechanics', 'prosthetics']):
            biomedical_skills = ['medical devices', 'fda regulations', 'matlab', 'labview', 'clinical trials', 'biomechanics']
            missing_biomedical_skills = [skill for skill in biomedical_skills if skill not in user_skills]
            if missing_biomedical_skills:
                recommendations.append(f"Master biomedical engineering: {', '.join(missing_biomedical_skills[:3])}")
            recommendations.append("Focus on FDA compliance and clinical validation.")
            
        elif any(word in job_title for word in ['biotech', 'biotechnology', 'molecular', 'genetic', 'dna']):
            biotech_skills = ['molecular biology', 'pcr', 'dna sequencing', 'cell culture', 'crispr', 'gene editing']
            missing_biotech_skills = [skill for skill in biotech_skills if skill not in user_skills]
            if missing_biotech_skills:
                recommendations.append(f"Develop biotech skills: {', '.join(missing_biotech_skills[:3])}")
            recommendations.append("Focus on molecular biology techniques and genetic engineering.")
            
        elif any(word in job_title for word in ['robotics', 'robot', 'ros', 'automation']):
            robotics_skills = ['ros', 'computer vision', 'control systems', 'machine learning', 'sensors', 'actuators']
            missing_robotics_skills = [skill for skill in robotics_skills if skill not in user_skills]
            if missing_robotics_skills:
                recommendations.append(f"Master robotics: {', '.join(missing_robotics_skills[:3])}")
            recommendations.append("Focus on ROS and computer vision for autonomous systems.")
            
        elif any(word in job_title for word in ['nuclear', 'reactor', 'radiation']):
            nuclear_skills = ['nuclear physics', 'reactor design', 'radiation safety', 'nuclear codes']
            missing_nuclear_skills = [skill for skill in nuclear_skills if skill not in user_skills]
            if missing_nuclear_skills:
                recommendations.append(f"Develop nuclear engineering: {', '.join(missing_nuclear_skills[:3])}")
            recommendations.append("Focus on nuclear physics and regulatory compliance.")
            
        elif any(word in job_title for word in ['materials', 'metallurgy', 'polymer', 'nanotechnology']):
            materials_skills = ['materials science', 'characterization', 'polymer chemistry', 'nanotechnology', 'metallurgy']
            missing_materials_skills = [skill for skill in materials_skills if skill not in user_skills]
            if missing_materials_skills:
                recommendations.append(f"Master materials engineering: {', '.join(missing_materials_skills[:3])}")
            recommendations.append("Focus on materials characterization and testing.")
            
        elif any(word in job_title for word in ['environmental', 'waste', 'pollution', 'sustainability']):
            environmental_skills = ['environmental impact assessment', 'waste management', 'air quality', 'sustainability']
            missing_environmental_skills = [skill for skill in environmental_skills if skill not in user_skills]
            if missing_environmental_skills:
                recommendations.append(f"Develop environmental engineering: {', '.join(missing_environmental_skills[:3])}")
            recommendations.append("Focus on environmental regulations and sustainability.")
            
        elif any(word in job_title for word in ['petroleum', 'oil', 'gas', 'reservoir', 'drilling']):
            petroleum_skills = ['reservoir engineering', 'drilling', 'production optimization', 'well logging']
            missing_petroleum_skills = [skill for skill in petroleum_skills if skill not in user_skills]
            if missing_petroleum_skills:
                recommendations.append(f"Master petroleum engineering: {', '.join(missing_petroleum_skills[:3])}")
            recommendations.append("Focus on drilling operations and reservoir modeling.")
            
        elif any(word in job_title for word in ['telecommunications', 'telecom', '5g', 'fiber']):
            telecom_skills = ['5g networks', 'fiber optics', 'network planning', 'wireless communication']
            missing_telecom_skills = [skill for skill in telecom_skills if skill not in user_skills]
            if missing_telecom_skills:
                recommendations.append(f"Develop telecommunications: {', '.join(missing_telecom_skills[:3])}")
            recommendations.append("Focus on 5G networks and fiber optics.")
            
        elif any(word in job_title for word in ['industrial', 'manufacturing', 'lean', 'six sigma']):
            industrial_skills = ['process optimization', 'lean manufacturing', 'six sigma', 'supply chain']
            missing_industrial_skills = [skill for skill in industrial_skills if skill not in user_skills]
            if missing_industrial_skills:
                recommendations.append(f"Master industrial engineering: {', '.join(missing_industrial_skills[:3])}")
            recommendations.append("Focus on lean manufacturing and process improvement.")
            
        elif any(word in job_title for word in ['computer architecture', 'embedded', 'digital design']):
            computer_skills = ['computer architecture', 'digital design', 'embedded systems', 'vlsi', 'microprocessors']
            missing_computer_skills = [skill for skill in computer_skills if skill not in user_skills]
            if missing_computer_skills:
                recommendations.append(f"Master computer engineering: {', '.join(missing_computer_skills[:3])}")
            recommendations.append("Focus on computer architecture and digital design.")
            
        elif any(word in job_title for word in ['optical', 'photonics', 'laser', 'optics']):
            optical_skills = ['optics', 'photonics', 'laser systems', 'fiber optics', 'optical design']
            missing_optical_skills = [skill for skill in optical_skills if skill not in user_skills]
            if missing_optical_skills:
                recommendations.append(f"Develop optical engineering: {', '.join(missing_optical_skills[:3])}")
            recommendations.append("Focus on optical design and laser systems.")
            
        elif any(word in job_title for word in ['acoustic', 'audio', 'sound']):
            acoustic_skills = ['acoustics', 'audio engineering', 'signal processing', 'sound design']
            missing_acoustic_skills = [skill for skill in acoustic_skills if skill not in user_skills]
            if missing_acoustic_skills:
                recommendations.append(f"Master acoustic engineering: {', '.join(missing_acoustic_skills[:3])}")
            recommendations.append("Focus on audio engineering and signal processing.")
            
        elif any(word in job_title for word in ['mechatronics', 'plc', 'control systems']):
            mechatronics_skills = ['control systems', 'robotics', 'automation', 'plc programming', 'sensors']
            missing_mechatronics_skills = [skill for skill in mechatronics_skills if skill not in user_skills]
            if missing_mechatronics_skills:
                recommendations.append(f"Develop mechatronics: {', '.join(missing_mechatronics_skills[:3])}")
            recommendations.append("Focus on automation and control systems.")
            
        # Software and Technology Fields
        elif any(word in job_title for word in ['data', 'analyst', 'scientist', 'ml', 'ai']):
            data_skills = ['python', 'sql', 'machine learning', 'pandas', 'numpy', 'tableau', 'power bi']
            missing_data_skills = [skill for skill in data_skills if skill not in user_skills]
            if missing_data_skills:
                recommendations.append(f"Enhance your data skills: {', '.join(missing_data_skills[:3])}")
            recommendations.append("Consider learning advanced analytics and statistical modeling techniques.")
            
        elif any(word in job_title for word in ['design', 'ui', 'ux', 'creative', 'graphic']):
            design_skills = ['figma', 'adobe creative suite', 'sketch', 'prototyping', 'user research']
            missing_design_skills = [skill for skill in design_skills if skill not in user_skills]
            if missing_design_skills:
                recommendations.append(f"Develop design skills: {', '.join(missing_design_skills[:3])}")
            recommendations.append("Focus on user-centered design principles and accessibility standards.")
            
        elif any(word in job_title for word in ['devops', 'cloud', 'infrastructure', 'platform']):
            devops_skills = ['docker', 'kubernetes', 'aws', 'terraform', 'jenkins', 'monitoring']
            missing_devops_skills = [skill for skill in devops_skills if skill not in user_skills]
            if missing_devops_skills:
                recommendations.append(f"Master DevOps tools: {', '.join(missing_devops_skills[:3])}")
            recommendations.append("Learn infrastructure as code and security best practices.")
            
        elif any(word in job_title for word in ['product', 'manager', 'pm', 'business']):
            pm_skills = ['agile', 'scrum', 'jira', 'product strategy', 'user research', 'analytics']
            missing_pm_skills = [skill for skill in pm_skills if skill not in user_skills]
            if missing_pm_skills:
                recommendations.append(f"Develop product management skills: {', '.join(missing_pm_skills[:3])}")
            recommendations.append("Focus on stakeholder management and data-driven decision making.")
            
        elif any(word in job_title for word in ['frontend', 'web', 'react', 'angular', 'javascript']):
            frontend_skills = ['javascript', 'react', 'angular', 'vue.js', 'html', 'css', 'typescript']
            missing_frontend_skills = [skill for skill in frontend_skills if skill not in user_skills]
            if missing_frontend_skills:
                recommendations.append(f"Strengthen frontend skills: {', '.join(missing_frontend_skills[:3])}")
            recommendations.append("Learn modern frameworks and responsive design principles.")
            
        elif any(word in job_title for word in ['backend', 'api', 'server', 'java', 'python']):
            backend_skills = ['python', 'java', 'node.js', 'spring boot', 'django', 'flask', 'sql']
            missing_backend_skills = [skill for skill in backend_skills if skill not in user_skills]
            if missing_backend_skills:
                recommendations.append(f"Enhance backend development: {', '.join(missing_backend_skills[:3])}")
            recommendations.append("Master microservices architecture and database design.")
            
        elif any(word in job_title for word in ['fullstack', 'full-stack', 'full stack']):
            fullstack_skills = ['javascript', 'python', 'react', 'node.js', 'sql', 'aws']
            missing_fullstack_skills = [skill for skill in fullstack_skills if skill not in user_skills]
            if missing_fullstack_skills:
                recommendations.append(f"Build full-stack expertise: {', '.join(missing_fullstack_skills[:3])}")
            recommendations.append("Focus on end-to-end development and system architecture.")
            
        elif any(word in job_title for word in ['mobile', 'ios', 'android', 'react native', 'flutter']):
            mobile_skills = ['swift', 'kotlin', 'react native', 'flutter', 'mobile development']
            missing_mobile_skills = [skill for skill in mobile_skills if skill not in user_skills]
            if missing_mobile_skills:
                recommendations.append(f"Develop mobile skills: {', '.join(missing_mobile_skills[:3])}")
            recommendations.append("Learn cross-platform development and mobile UX best practices.")
            
        elif any(word in job_title for word in ['security', 'cyber', 'penetration', 'ethical']):
            security_skills = ['penetration testing', 'network security', 'cryptography', 'compliance']
            missing_security_skills = [skill for skill in security_skills if skill not in user_skills]
            if missing_security_skills:
                recommendations.append(f"Build security expertise: {', '.join(missing_security_skills[:3])}")
            recommendations.append("Focus on threat modeling and security best practices.")
            
        elif any(word in job_title for word in ['qa', 'test', 'quality', 'automation']):
            qa_skills = ['selenium', 'cypress', 'junit', 'test automation', 'api testing']
            missing_qa_skills = [skill for skill in qa_skills if skill not in user_skills]
            if missing_qa_skills:
                recommendations.append(f"Develop testing skills: {', '.join(missing_qa_skills[:3])}")
            recommendations.append("Learn test-driven development and quality assurance methodologies.")
            
        else:
            # Generic recommendations for other roles
            general_skills = ['python', 'communication', 'problem solving', 'leadership']
            missing_general_skills = [skill for skill in general_skills if skill not in user_skills]
            if missing_general_skills:
                recommendations.append(f"Consider learning: {', '.join(missing_general_skills[:3])} to increase your market value.")
        
        # Experience level specific recommendations
        if experience_level == 'entry':
            recommendations.append("Focus on building a strong foundation and gaining hands-on experience.")
            recommendations.append("Consider certifications in your field to boost credibility.")
        elif experience_level == 'mid':
            recommendations.append("Develop leadership skills and consider mentoring junior team members.")
            recommendations.append("Focus on specialized skills that differentiate you in the market.")
        elif experience_level == 'senior':
            recommendations.append("Consider transitioning to leadership roles or technical specialization.")
            recommendations.append("Focus on strategic thinking and cross-functional collaboration.")
        
        # Salary-based recommendations
        if 'salary' in predictions:
            salary = predictions['salary']['predicted']
            if salary < 70000:
                recommendations.append("Consider upskilling in high-demand technologies to increase your earning potential.")
            elif salary > 120000:
                recommendations.append("You're in a strong position. Consider focusing on leadership or specialized technologies.")
        
        # Remote work recommendations
        if 'remote_work' in predictions:
            if predictions['remote_work']['likely']:
                recommendations.append("Your profile suggests good remote work opportunities. Focus on communication and self-management skills.")
            else:
                recommendations.append("Consider developing skills that are in high demand for remote positions.")
        
        # Ensure we have at least one recommendation
        if not recommendations:
            recommendations.append("Focus on continuous learning and skill development in your chosen field.")
        
        return recommendations[:5]  # Limit to 5 recommendations
        
    except Exception as e:
        logger.error(f"Error generating recommendations: {e}")
        return ["Focus on continuous learning and skill development."]

@app.route('/')
def index():
    """Main page of the application"""
    try:
        return render_template('index.html')
    except Exception as e:
        logger.error(f"Error rendering index page: {e}")
        return "Error loading page", 500

@app.route('/predict', methods=['POST'])
@limiter.limit("10 per minute")
@handle_errors
def predict():
    """Handle prediction requests with comprehensive error handling"""
    start_time = time.time()
    
    try:
        # Get and validate user input
        user_data = request.get_json()
        if not user_data:
            return jsonify({
                'success': False,
                'error': 'No data provided'
            }), 400
        
        # Validate input data
        validated_data = validate_prediction_request(user_data)
        
        # Check cache first
        cached_result = get_cached_prediction(validated_data)
        if cached_result:
            logger.info("Returning cached prediction")
            return jsonify({
                'success': True,
                'predictions': cached_result,
                'cached': True
            })
        
        # Prepare features
        features = prepare_user_features(validated_data)
        
        # Make predictions
        predictions = {}
        
        # Salary prediction (if model exists)
        if predictor and 'salary' in predictor.models:
            try:
                salary_pred = predictor.predict_salary(features)[0]
                predictions['salary'] = {
                    'predicted': int(salary_pred),
                    'range': f"${int(salary_pred * 0.8):,} - ${int(salary_pred * 1.2):,}"
                }
            except Exception as e:
                logger.warning(f"Salary prediction failed: {e}")
                # Fallback salary prediction based on job title and experience
                base_salary = 80000
                if 'senior' in validated_data.get('experience_level', ''):
                    base_salary = 120000
                elif 'mid' in validated_data.get('experience_level', ''):
                    base_salary = 95000
                predictions['salary'] = {
                    'predicted': base_salary,
                    'range': f"${int(base_salary * 0.8):,} - ${int(base_salary * 1.2):,}"
                }
        
        # Job category prediction (fallback to rule-based)
        job_title = validated_data.get('job_title', '').lower()
        
        # Engineering and Technical Fields
        if 'hardware' in job_title or 'vlsi' in job_title or 'fpga' in job_title or 'asic' in job_title or 'pcb' in job_title:
            predictions['job_category'] = 'Hardware Engineering'
        elif 'electrical' in job_title or 'circuit' in job_title or 'power' in job_title or 'electronics' in job_title:
            predictions['job_category'] = 'Electrical Engineering'
        elif 'mechanical' in job_title or 'cad' in job_title or 'solidworks' in job_title or 'thermodynamics' in job_title:
            predictions['job_category'] = 'Mechanical Engineering'
        elif 'chemical' in job_title or 'process' in job_title or 'aspen' in job_title or 'reactor' in job_title:
            predictions['job_category'] = 'Chemical Engineering'
        elif 'civil' in job_title or 'structural' in job_title or 'construction' in job_title or 'infrastructure' in job_title:
            predictions['job_category'] = 'Civil Engineering'
        elif 'aerospace' in job_title or 'aircraft' in job_title or 'aviation' in job_title or 'flight' in job_title:
            predictions['job_category'] = 'Aerospace Engineering'
        elif 'biomedical' in job_title or 'medical device' in job_title or 'biomechanics' in job_title or 'prosthetics' in job_title:
            predictions['job_category'] = 'Biomedical Engineering'
        elif 'biotech' in job_title or 'biotechnology' in job_title or 'molecular' in job_title or 'genetic' in job_title or 'dna' in job_title:
            predictions['job_category'] = 'Biotechnology'
        elif 'robotics' in job_title or 'robot' in job_title or 'ros' in job_title or 'automation' in job_title:
            predictions['job_category'] = 'Robotics Engineering'
        elif 'nuclear' in job_title or 'reactor' in job_title or 'radiation' in job_title:
            predictions['job_category'] = 'Nuclear Engineering'
        elif 'materials' in job_title or 'metallurgy' in job_title or 'polymer' in job_title or 'nanotechnology' in job_title:
            predictions['job_category'] = 'Materials Engineering'
        elif 'environmental' in job_title or 'waste' in job_title or 'pollution' in job_title or 'sustainability' in job_title:
            predictions['job_category'] = 'Environmental Engineering'
        elif 'petroleum' in job_title or 'oil' in job_title or 'gas' in job_title or 'reservoir' in job_title or 'drilling' in job_title:
            predictions['job_category'] = 'Petroleum Engineering'
        elif 'telecommunications' in job_title or 'telecom' in job_title or '5g' in job_title or 'fiber' in job_title:
            predictions['job_category'] = 'Telecommunications'
        elif 'industrial' in job_title or 'manufacturing' in job_title or 'lean' in job_title or 'six sigma' in job_title:
            predictions['job_category'] = 'Industrial Engineering'
        elif 'computer' in job_title and 'engineer' in job_title or 'computer architecture' in job_title or 'embedded' in job_title:
            predictions['job_category'] = 'Computer Engineering'
        elif 'optical' in job_title or 'photonics' in job_title or 'laser' in job_title or 'optics' in job_title:
            predictions['job_category'] = 'Optical Engineering'
        elif 'acoustic' in job_title or 'audio' in job_title or 'sound' in job_title:
            predictions['job_category'] = 'Acoustic Engineering'
        elif 'mechatronics' in job_title or 'plc' in job_title or 'control systems' in job_title:
            predictions['job_category'] = 'Mechatronics Engineering'
        
        # Software and Technology Fields
        elif 'data' in job_title or 'analyst' in job_title or 'scientist' in job_title or 'ml' in job_title or 'ai' in job_title or 'machine learning' in job_title:
            predictions['job_category'] = 'Data Science'
        elif 'design' in job_title or 'ui' in job_title or 'ux' in job_title or 'creative' in job_title:
            predictions['job_category'] = 'Design'
        elif 'devops' in job_title or 'cloud' in job_title or 'infrastructure' in job_title:
            predictions['job_category'] = 'DevOps'
        elif 'product' in job_title or 'manager' in job_title or 'pm' in job_title:
            predictions['job_category'] = 'Product Management'
        elif 'frontend' in job_title or 'web' in job_title or 'react' in job_title or 'angular' in job_title:
            predictions['job_category'] = 'Frontend Development'
        elif 'backend' in job_title or 'api' in job_title or 'server' in job_title:
            predictions['job_category'] = 'Backend Development'
        elif 'fullstack' in job_title or 'full-stack' in job_title or 'full stack' in job_title:
            predictions['job_category'] = 'Full-Stack Development'
        elif 'mobile' in job_title or 'ios' in job_title or 'android' in job_title:
            predictions['job_category'] = 'Mobile Development'
        elif 'security' in job_title or 'cyber' in job_title or 'penetration' in job_title:
            predictions['job_category'] = 'Security'
        elif 'qa' in job_title or 'test' in job_title or 'quality' in job_title:
            predictions['job_category'] = 'Testing & QA'
        else:
            predictions['job_category'] = 'Software Development'
        
        # Experience level prediction (fallback to input)
        predictions['experience_level'] = validated_data.get('experience_level', 'mid').title()
        
        # Remote work prediction (fallback to input)
        remote_work = validated_data.get('remote_work', False)
        predictions['remote_work'] = {
            'probability': 75.0 if remote_work else 25.0,
            'likely': remote_work
        }
        
        # Add recommendations
        recommendations = generate_recommendations(validated_data, predictions)
        predictions['recommendations'] = recommendations
        
        # Cache the result
        cache_prediction(validated_data, predictions)
        
        # Log the prediction request
        execution_time = time.time() - start_time
        log_prediction_request(validated_data, predictions, execution_time)
        
        return jsonify({
            'success': True,
            'predictions': predictions,
            'execution_time': round(execution_time, 3)
        })
        
    except Exception as e:
        logger.error(f"Error in prediction: {e}")
        raise

@app.route('/api/skills')
@limiter.limit("100 per minute")
@handle_errors
def get_skills():
    """Get available skills for autocomplete with caching"""
    try:
        # Check cache first
        cached_skills = get_cached_skills()
        if cached_skills:
            return jsonify(cached_skills)
        
        # Define comprehensive skills list covering all career paths
        skills = [
            # Programming Languages
            'Python', 'Java', 'JavaScript', 'TypeScript', 'C++', 'C#', 'PHP', 'Ruby', 'Go', 'Rust', 'Swift', 'Kotlin', 'Scala', 'R', 'MATLAB', 'VHDL', 'Verilog',
            
            # Web Technologies
            'HTML', 'CSS', 'React', 'Angular', 'Vue.js', 'Node.js', 'Express.js', 'Django', 'Flask', 'Spring Boot', 'ASP.NET', 'Bootstrap', 'jQuery',
            
            # Databases
            'SQL', 'MongoDB', 'PostgreSQL', 'MySQL', 'Redis', 'Cassandra', 'DynamoDB', 'Oracle', 'SQL Server', 'Elasticsearch',
            
            # Cloud & DevOps
            'AWS', 'Azure', 'GCP', 'Docker', 'Kubernetes', 'Terraform', 'Jenkins', 'GitLab CI', 'GitHub Actions', 'Monitoring', 'Logging',
            
            # Data Science & ML
            'Machine Learning', 'AI', 'Artificial Intelligence', 'Data Science', 'Pandas', 'NumPy', 'Scikit-learn', 'TensorFlow', 'PyTorch', 'Deep Learning',
            
            # Data Analysis & Visualization
            'Tableau', 'Power BI', 'Excel', 'Spark', 'Hadoop', 'Kafka', 'Statistics', 'Data Analysis', 'Data Visualization', 'Jupyter',
            
            # Design & UX
            'Figma', 'Adobe Creative Suite', 'Sketch', 'InVision', 'Adobe XD', 'Prototyping', 'User Research', 'UI Design', 'UX Design',
            
            # Project Management
            'Agile', 'Scrum', 'Kanban', 'JIRA', 'Confluence', 'Product Strategy', 'User Research', 'Analytics', 'Stakeholder Management',
            
            # Mobile Development
            'React Native', 'Flutter', 'Mobile Development', 'iOS Development', 'Android Development', 'Cross-platform Development',
            
            # Security
            'Penetration Testing', 'Network Security', 'Cryptography', 'Compliance', 'Security', 'Ethical Hacking', 'Threat Modeling',
            
            # Testing & QA
            'Selenium', 'Cypress', 'JUnit', 'Test Automation', 'API Testing', 'Quality Assurance', 'Test-driven Development',
            
            # Hardware Engineering
            'VLSI', 'FPGA', 'PCB Design', 'Verilog', 'VHDL', 'Cadence', 'ASIC Design', 'Digital Design', 'Analog Design', 'Computer Architecture', 'Embedded Systems',
            
            # Electrical Engineering
            'Circuit Design', 'Power Systems', 'Control Systems', 'MATLAB', 'Simulink', 'Power Electronics', 'Electronics', 'Signal Processing', 'Microcontrollers', 'Arduino', 'Raspberry Pi',
            
            # Mechanical Engineering
            'CAD', 'SolidWorks', 'Finite Element Analysis', 'Thermodynamics', 'Manufacturing', '3D Modeling', 'AutoCAD', 'ANSYS', 'Fluid Dynamics', 'Heat Transfer', 'Mechanics',
            
            # Chemical Engineering
            'Process Design', 'Thermodynamics', 'Unit Operations', 'Aspen Plus', 'Safety', 'Reaction Engineering', 'Transport Phenomena', 'Separation Processes', 'Plant Design',
            
            # Civil Engineering
            'Structural Analysis', 'AutoCAD', 'Construction Management', 'Environmental Impact', 'Concrete Design', 'Steel Design', 'Foundation Engineering', 'Transportation Engineering', 'Water Resources',
            
            # Aerospace Engineering
            'Aerodynamics', 'Flight Dynamics', 'CFD', 'Aircraft Design', 'Propulsion', 'Space Systems', 'Orbital Mechanics', 'Avionics', 'Flight Control Systems',
            
            # Biomedical Engineering
            'Medical Devices', 'FDA Regulations', 'MATLAB', 'LabVIEW', 'Clinical Trials', 'Biomechanics', 'Biomaterials', 'Medical Imaging', 'Prosthetics', 'Tissue Engineering',
            
            # Biotechnology
            'Molecular Biology', 'PCR', 'DNA Sequencing', 'Cell Culture', 'CRISPR', 'Gene Editing', 'Protein Expression', 'Bioinformatics', 'Fermentation', 'Bioreactors',
            
            # Robotics Engineering
            'ROS', 'Computer Vision', 'Control Systems', 'Machine Learning', 'Sensors', 'Actuators', 'Path Planning', 'SLAM', 'Robot Operating System', 'Automation',
            
            # Materials Engineering
            'Materials Science', 'Characterization', 'Polymer Chemistry', 'Nanotechnology', 'Metallurgy', 'Ceramics', 'Composites', 'X-ray Diffraction', 'Electron Microscopy',
            
            # Nuclear Engineering
            'Nuclear Physics', 'Reactor Design', 'Radiation Safety', 'Nuclear Codes', 'Neutron Transport', 'Thermal Hydraulics', 'Nuclear Fuel Cycle', 'Radiation Protection',
            
            # Environmental Engineering
            'Environmental Impact Assessment', 'Waste Management', 'Air Quality', 'Sustainability', 'Water Treatment', 'Pollution Control', 'Environmental Modeling', 'Climate Change',
            
            # Petroleum Engineering
            'Reservoir Engineering', 'Drilling', 'Production Optimization', 'Well Logging', 'Enhanced Oil Recovery', 'Formation Evaluation', 'Well Testing', 'Reservoir Simulation',
            
            # Telecommunications
            '5G Networks', 'Fiber Optics', 'Network Planning', 'Wireless Communication', 'Signal Processing', 'Antenna Design', 'Network Security', 'Protocols',
            
            # Industrial Engineering
            'Process Optimization', 'Lean Manufacturing', 'Six Sigma', 'Supply Chain', 'Operations Research', 'Quality Control', 'Ergonomics', 'Facility Planning',
            
            # Computer Engineering
            'Computer Architecture', 'Digital Design', 'Embedded Systems', 'VLSI', 'Microprocessors', 'Computer Networks', 'Operating Systems', 'Digital Logic',
            
            # Optical Engineering
            'Optics', 'Photonics', 'Laser Systems', 'Fiber Optics', 'Optical Design', 'Interferometry', 'Spectroscopy', 'Optical Coatings', 'Lens Design',
            
            # Acoustic Engineering
            'Acoustics', 'Audio Engineering', 'Signal Processing', 'Sound Design', 'Noise Control', 'Vibration Analysis', 'Audio Systems', 'Acoustic Modeling',
            
            # Mechatronics Engineering
            'Control Systems', 'Robotics', 'Automation', 'PLC Programming', 'Sensors', 'Actuators', 'System Integration', 'Industrial Automation', 'Motion Control',
            
            # Soft Skills
            'Leadership', 'Communication', 'Problem Solving', 'Team Collaboration', 'Time Management', 'Critical Thinking', 'Mentoring',
            
            # Additional Technologies
            'GraphQL', 'REST API', 'Microservices', 'Serverless', 'Blockchain', 'IoT', 'AR', 'VR', 'Game Development'
        ]
        
        # Cache the skills list
        cache_skills_list(skills)
        
        return jsonify(skills)
        
    except Exception as e:
        logger.error(f"Error getting skills: {e}")
        raise

@app.route('/api/sample-data')
@limiter.limit("50 per minute")
@handle_errors
def get_sample_data():
    """Get sample job data for demonstration"""
    try:
        file_path = f'{config.DATA_DIR}linkedin_jobs.csv'
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            return jsonify(df.to_dict('records'))
        else:
            return jsonify([])
    except Exception as e:
        logger.error(f"Error getting sample data: {e}")
        return jsonify([])

@app.route('/api/health')
def health_check():
    """Health check endpoint for monitoring"""
    try:
        health_status = {
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'version': config.APP_VERSION,
            'models_loaded': predictor is not None and preprocessor is not None
        }
        return jsonify(health_status)
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return jsonify({
            'status': 'unhealthy',
            'error': str(e)
        }), 500

@app.route('/api/upload-data', methods=['POST'])
@require_api_key
@handle_errors
def upload_data():
    """Upload a CSV file and merge into the dataset (API key required)."""
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file part in request'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No selected file'}), 400

    filename = secure_filename(file.filename)
    ext = os.path.splitext(filename)[1].lower()
    if ext not in {'.csv'}:
        return jsonify({'success': False, 'error': 'Only CSV uploads are supported'}), 400

    # Save temp upload
    os.makedirs(config.UPLOAD_FOLDER, exist_ok=True)
    temp_path = os.path.join(config.UPLOAD_FOLDER, f"upload_{int(time.time())}_{filename}")
    file.save(temp_path)

    try:
        df_new = pd.read_csv(temp_path)
        merge_info = _merge_and_save_dataset(df_new, mode='append')
        return jsonify({'success': True, 'message': 'Data uploaded', 'stats': merge_info})
    except ValidationError as e:
        raise e
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        return jsonify({'success': False, 'error': 'Failed to process file'}), 400
    finally:
        try:
            os.remove(temp_path)
        except Exception:
            pass

def _run_training_background():
    """Run preprocessing and training in a background thread and update status."""
    global training_status
    training_status.update({'state': 'running', 'started_at': datetime.now().isoformat(), 'ended_at': None, 'error': None, 'logs': ''})
    try:
        # Call the standalone scripts to ensure a clean environment
        proc = subprocess.run([sys.executable, 'train_models.py'], capture_output=True, text=True, timeout=300)
        training_status['logs'] = (proc.stdout or '') + '\n' + (proc.stderr or '')
        if proc.returncode != 0:
            training_status.update({'state': 'error', 'ended_at': datetime.now().isoformat(), 'error': 'Training script failed'})
            return

        # Reload models into the app
        load_models()
        training_status.update({'state': 'success', 'ended_at': datetime.now().isoformat()})
    except subprocess.TimeoutExpired:
        training_status.update({'state': 'error', 'ended_at': datetime.now().isoformat(), 'error': 'Training timed out'})
    except Exception as e:
        training_status.update({'state': 'error', 'ended_at': datetime.now().isoformat(), 'error': str(e)})

@app.route('/api/train', methods=['POST'])
@require_api_key
def api_train():
    """Trigger background training (API key required)."""
    if training_status['state'] == 'running':
        return jsonify({'success': False, 'message': 'Training already running'}), 409

    thread = threading.Thread(target=_run_training_background, daemon=True)
    thread.start()
    return jsonify({'success': True, 'message': 'Training started'})

@app.route('/api/train/status')
@require_api_key
def api_train_status():
    """Get current training status (API key required)."""
    return jsonify({'success': True, 'status': training_status})

@app.route('/api/stats')
@require_api_key
def get_stats():
    """Get application statistics (requires API key)"""
    try:
        from utils.cache import get_cache_stats
        
        stats = {
            'cache_stats': get_cache_stats(),
            'models_loaded': predictor is not None and preprocessor is not None,
            'app_version': config.APP_VERSION
        }
        return jsonify(stats)
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise

@app.route('/train')
@require_api_key
def train_models():
    """Train models endpoint (requires API key)"""
    try:
        # Create sample data if none exists
        if not os.path.exists(f'{config.DATA_DIR}linkedin_jobs.csv'):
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
        logger.error(f"Error training models: {e}")
        raise

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'success': False,
        'error': 'Endpoint not found'
    }), 404

@app.errorhandler(429)
def too_many_requests(error):
    """Handle rate limiting errors"""
    return jsonify({
        'success': False,
        'error': 'Too many requests',
        'message': 'Please try again later'
    }), 429

@app.errorhandler(500)
def internal_error(error):
    """Handle internal server errors"""
    logger.error(f"Internal server error: {error}")
    return jsonify({
        'success': False,
        'error': 'Internal server error',
        'message': 'An unexpected error occurred'
    }), 500

def create_app():
    """Application factory for production deployment"""
    # Load models on startup
    load_models()
    
    # Create necessary directories
    os.makedirs('templates', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    os.makedirs('uploads', exist_ok=True)
    
    return app

if __name__ == '__main__':
    # Create and run the app
    app = create_app()
    
    # Run the app
    app.run(
        debug=config.DEBUG,
        host='0.0.0.0',
        port=int(os.environ.get('PORT', 5000))
    )
