"""
Caching utilities for AI Career Predictor
"""
import time
import json
import hashlib
from typing import Any, Optional, Dict
from functools import wraps
from config import get_config

class SimpleCache:
    """Simple in-memory cache with TTL"""
    
    def __init__(self, default_ttl=300):
        self.cache = {}
        self.default_ttl = default_ttl
    
    def get(self, key: str) -> Optional[Any]:
        """
        Get value from cache
        
        Args:
            key (str): Cache key
            
        Returns:
            Any: Cached value or None if not found/expired
        """
        if key not in self.cache:
            return None
        
        value, timestamp = self.cache[key]
        
        # Check if expired
        if time.time() - timestamp > self.default_ttl:
            del self.cache[key]
            return None
        
        return value
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        """
        Set value in cache
        
        Args:
            key (str): Cache key
            value (Any): Value to cache
            ttl (int, optional): Time to live in seconds
        """
        ttl = ttl or self.default_ttl
        self.cache[key] = (value, time.time())
    
    def delete(self, key: str) -> None:
        """
        Delete key from cache
        
        Args:
            key (str): Cache key to delete
        """
        if key in self.cache:
            del self.cache[key]
    
    def clear(self) -> None:
        """Clear all cached items"""
        self.cache.clear()
    
    def size(self) -> int:
        """
        Get cache size
        
        Returns:
            int: Number of cached items
        """
        return len(self.cache)

# Global cache instance
cache = SimpleCache()

def cache_result(ttl: int = 300):
    """
    Decorator to cache function results
    
    Args:
        ttl (int): Time to live in seconds
        
    Returns:
        Decorated function
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Create cache key from function name and arguments
            key_parts = [func.__name__]
            key_parts.extend([str(arg) for arg in args])
            key_parts.extend([f"{k}:{v}" for k, v in sorted(kwargs.items())])
            
            cache_key = hashlib.md5(
                json.dumps(key_parts, sort_keys=True).encode()
            ).hexdigest()
            
            # Try to get from cache
            cached_result = cache.get(cache_key)
            if cached_result is not None:
                return cached_result
            
            # Execute function and cache result
            result = func(*args, **kwargs)
            cache.set(cache_key, result, ttl)
            
            return result
        return wrapper
    return decorator

def cache_prediction(user_data: Dict[str, Any], prediction_result: Dict[str, Any], ttl: int = 600) -> None:
    """
    Cache prediction results
    
    Args:
        user_data (Dict[str, Any]): User input data
        prediction_result (Dict[str, Any]): Prediction results
        ttl (int): Time to live in seconds
    """
    # Create cache key from user data
    key_data = {
        'job_title': user_data.get('job_title', ''),
        'skills': sorted(user_data.get('skills', [])),
        'experience_level': user_data.get('experience_level', ''),
        'company_type': user_data.get('company_type', ''),
        'remote_work': user_data.get('remote_work', False)
    }
    
    cache_key = hashlib.md5(
        json.dumps(key_data, sort_keys=True).encode()
    ).hexdigest()
    
    cache.set(f"prediction_{cache_key}", prediction_result, ttl)

def get_cached_prediction(user_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Get cached prediction if available
    
    Args:
        user_data (Dict[str, Any]): User input data
        
    Returns:
        Optional[Dict[str, Any]]: Cached prediction or None
    """
    # Create cache key from user data
    key_data = {
        'job_title': user_data.get('job_title', ''),
        'skills': sorted(user_data.get('skills', [])),
        'experience_level': user_data.get('experience_level', ''),
        'company_type': user_data.get('company_type', ''),
        'remote_work': user_data.get('remote_work', False)
    }
    
    cache_key = hashlib.md5(
        json.dumps(key_data, sort_keys=True).encode()
    ).hexdigest()
    
    return cache.get(f"prediction_{cache_key}")

def cache_skills_list(skills: list, ttl: int = 3600) -> None:
    """
    Cache skills list
    
    Args:
        skills (list): List of skills
        ttl (int): Time to live in seconds
    """
    cache.set("skills_list", skills, ttl)

def get_cached_skills() -> Optional[list]:
    """
    Get cached skills list
    
    Returns:
        Optional[list]: Cached skills list or None
    """
    return cache.get("skills_list")

def cache_model_metadata(metadata: Dict[str, Any], ttl: int = 86400) -> None:
    """
    Cache model metadata
    
    Args:
        metadata (Dict[str, Any]): Model metadata
        ttl (int): Time to live in seconds (24 hours default)
    """
    cache.set("model_metadata", metadata, ttl)

def get_cached_model_metadata() -> Optional[Dict[str, Any]]:
    """
    Get cached model metadata
    
    Returns:
        Optional[Dict[str, Any]]: Cached model metadata or None
    """
    return cache.get("model_metadata")

def clear_prediction_cache() -> None:
    """Clear all prediction-related cache entries"""
    keys_to_delete = [key for key in cache.cache.keys() if key.startswith("prediction_")]
    for key in keys_to_delete:
        cache.delete(key)

def get_cache_stats() -> Dict[str, Any]:
    """
    Get cache statistics
    
    Returns:
        Dict[str, Any]: Cache statistics
    """
    return {
        'size': cache.size(),
        'default_ttl': cache.default_ttl,
        'keys': list(cache.cache.keys())
    }
