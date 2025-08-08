"""
Input validation utilities for AI Career Predictor
"""
import re
from typing import List, Dict, Any, Optional
from utils.logger import log_error

class ValidationError(Exception):
    """Custom exception for validation errors"""
    pass

def validate_job_title(job_title: str) -> bool:
    """
    Validate job title input
    
    Args:
        job_title (str): Job title to validate
        
    Returns:
        bool: True if valid, False otherwise
    """
    if not job_title or not isinstance(job_title, str):
        return False
    
    # Check length
    if len(job_title.strip()) < 2 or len(job_title) > 100:
        return False
    
    # Check for valid characters
    if not re.match(r'^[a-zA-Z\s\-\.\,\&\+\#]+$', job_title.strip()):
        return False
    
    return True

def validate_skills(skills: List[str]) -> bool:
    """
    Validate skills list
    
    Args:
        skills (List[str]): List of skills to validate
        
    Returns:
        bool: True if valid, False otherwise
    """
    if not isinstance(skills, list):
        return False
    
    # Check number of skills
    if len(skills) > 50:  # Reasonable limit
        return False
    
    # Validate each skill
    for skill in skills:
        if not isinstance(skill, str):
            return False
        
        if len(skill.strip()) < 2 or len(skill) > 50:
            return False
        
        # Check for valid characters
        if not re.match(r'^[a-zA-Z\s\-\.\+\#]+$', skill.strip()):
            return False
    
    return True

def validate_experience_level(level: str) -> bool:
    """
    Validate experience level
    
    Args:
        level (str): Experience level to validate
        
    Returns:
        bool: True if valid, False otherwise
    """
    valid_levels = ['entry', 'mid', 'senior']
    return level in valid_levels

def validate_company_type(company_type: str) -> bool:
    """
    Validate company type
    
    Args:
        company_type (str): Company type to validate
        
    Returns:
        bool: True if valid, False otherwise
    """
    valid_types = ['startup', 'faang', 'enterprise', 'consulting']
    return company_type in valid_types

def validate_remote_work(remote_work: Any) -> bool:
    """
    Validate remote work preference
    
    Args:
        remote_work (Any): Remote work preference to validate
        
    Returns:
        bool: True if valid, False otherwise
    """
    return isinstance(remote_work, bool)

def validate_prediction_request(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate complete prediction request
    
    Args:
        data (Dict[str, Any]): Request data to validate
        
    Returns:
        Dict[str, Any]: Cleaned and validated data
        
    Raises:
        ValidationError: If validation fails
    """
    errors = []
    cleaned_data = {}
    
    # Validate job title
    job_title = data.get('job_title', '').strip()
    if not validate_job_title(job_title):
        errors.append("Invalid job title")
    else:
        cleaned_data['job_title'] = job_title
    
    # Validate skills
    skills = data.get('skills', [])
    if not validate_skills(skills):
        errors.append("Invalid skills list")
    else:
        cleaned_data['skills'] = [skill.strip() for skill in skills if skill.strip()]
    
    # Validate experience level
    experience_level = data.get('experience_level', '').strip()
    if experience_level and not validate_experience_level(experience_level):
        errors.append("Invalid experience level")
    else:
        cleaned_data['experience_level'] = experience_level
    
    # Validate company type
    company_type = data.get('company_type', '').strip()
    if company_type and not validate_company_type(company_type):
        errors.append("Invalid company type")
    else:
        cleaned_data['company_type'] = company_type
    
    # Validate remote work
    remote_work = data.get('remote_work')
    if not validate_remote_work(remote_work):
        errors.append("Invalid remote work preference")
    else:
        cleaned_data['remote_work'] = remote_work
    
    # Check for required fields
    if not cleaned_data.get('job_title'):
        errors.append("Job title is required")
    
    if not cleaned_data.get('skills'):
        errors.append("At least one skill is required")
    
    if errors:
        raise ValidationError(f"Validation errors: {'; '.join(errors)}")
    
    return cleaned_data

def sanitize_input(text: str) -> str:
    """
    Sanitize user input to prevent XSS and other attacks
    
    Args:
        text (str): Text to sanitize
        
    Returns:
        str: Sanitized text
    """
    if not text:
        return ""
    
    # Remove potentially dangerous characters
    text = re.sub(r'[<>"\']', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text.strip()

def validate_file_upload(filename: str, allowed_extensions: set) -> bool:
    """
    Validate file upload
    
    Args:
        filename (str): Name of uploaded file
        allowed_extensions (set): Set of allowed file extensions
        
    Returns:
        bool: True if valid, False otherwise
    """
    if not filename or '.' not in filename:
        return False
    
    extension = filename.rsplit('.', 1)[1].lower()
    return extension in allowed_extensions

def validate_api_key(api_key: str) -> bool:
    """
    Validate API key format
    
    Args:
        api_key (str): API key to validate
        
    Returns:
        bool: True if valid, False otherwise
    """
    if not api_key or not isinstance(api_key, str):
        return False
    
    # Check length and format
    if len(api_key) < 32 or len(api_key) > 128:
        return False
    
    # Check for valid characters
    if not re.match(r'^[a-zA-Z0-9\-_]+$', api_key):
        return False
    
    return True

def log_validation_error(error: ValidationError, user_data: Dict[str, Any]):
    """
    Log validation errors for monitoring
    
    Args:
        error (ValidationError): The validation error
        user_data (Dict[str, Any]): The user data that failed validation
    """
    log_error(error, {
        'validation_error': str(error),
        'user_data': user_data
    })
