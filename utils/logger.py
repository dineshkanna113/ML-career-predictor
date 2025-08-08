"""
Logging utilities for AI Career Predictor
"""
import logging
import logging.handlers
import os
from datetime import datetime
from config import get_config

def setup_logger(name='ai_career_predictor'):
    """
    Set up a production-ready logger with file rotation and proper formatting
    
    Args:
        name (str): Logger name
        
    Returns:
        logging.Logger: Configured logger instance
    """
    config = get_config()
    
    # Create logs directory if it doesn't exist
    os.makedirs('logs', exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, config.LOG_LEVEL))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
    )
    simple_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(simple_formatter)
    logger.addHandler(console_handler)
    
    # File handler with rotation
    file_handler = logging.handlers.RotatingFileHandler(
        config.LOG_FILE,
        maxBytes=10*1024*1024,  # 10MB
        backupCount=5
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(detailed_formatter)
    logger.addHandler(file_handler)
    
    # Error file handler
    error_handler = logging.handlers.RotatingFileHandler(
        'logs/error.log',
        maxBytes=10*1024*1024,  # 10MB
        backupCount=5
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(detailed_formatter)
    logger.addHandler(error_handler)
    
    return logger

def log_function_call(func):
    """
    Decorator to log function calls with parameters and execution time
    
    Args:
        func: Function to decorate
        
    Returns:
        Decorated function
    """
    def wrapper(*args, **kwargs):
        logger = logging.getLogger('ai_career_predictor')
        
        # Log function call
        logger.info(f"Calling {func.__name__} with args: {args}, kwargs: {kwargs}")
        
        try:
            start_time = datetime.now()
            result = func(*args, **kwargs)
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds()
            
            logger.info(f"Function {func.__name__} completed successfully in {execution_time:.2f}s")
            return result
            
        except Exception as e:
            logger.error(f"Function {func.__name__} failed with error: {str(e)}")
            raise
    
    return wrapper

def log_prediction_request(user_data, predictions, execution_time):
    """
    Log prediction requests for analytics and monitoring
    
    Args:
        user_data (dict): User input data
        predictions (dict): Model predictions
        execution_time (float): Time taken for prediction
    """
    logger = logging.getLogger('ai_career_predictor.predictions')
    
    log_data = {
        'timestamp': datetime.now().isoformat(),
        'user_input': {
            'job_title': user_data.get('job_title', ''),
            'skills_count': len(user_data.get('skills', [])),
            'experience_level': user_data.get('experience_level', ''),
            'company_type': user_data.get('company_type', ''),
            'remote_work': user_data.get('remote_work', False)
        },
        'predictions': predictions,
        'execution_time': execution_time
    }
    
    logger.info(f"Prediction request: {log_data}")

def log_model_performance(model_name, metrics):
    """
    Log model performance metrics
    
    Args:
        model_name (str): Name of the model
        metrics (dict): Performance metrics
    """
    logger = logging.getLogger('ai_career_predictor.models')
    
    log_data = {
        'timestamp': datetime.now().isoformat(),
        'model_name': model_name,
        'metrics': metrics
    }
    
    logger.info(f"Model performance: {log_data}")

def log_error(error, context=None):
    """
    Log errors with context information
    
    Args:
        error (Exception): The error that occurred
        context (dict, optional): Additional context information
    """
    logger = logging.getLogger('ai_career_predictor.errors')
    
    error_data = {
        'timestamp': datetime.now().isoformat(),
        'error_type': type(error).__name__,
        'error_message': str(error),
        'context': context or {}
    }
    
    logger.error(f"Application error: {error_data}")
