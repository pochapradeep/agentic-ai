"""Custom exceptions for the Deep RAG API."""
from typing import Optional


class DeepRAGException(Exception):
    """Base exception for Deep RAG API errors."""
    
    def __init__(self, message: str, status_code: int = 500, details: Optional[dict] = None):
        """
        Initialize the exception.
        
        Args:
            message: Error message
            status_code: HTTP status code
            details: Additional error details
        """
        self.message = message
        self.status_code = status_code
        self.details = details or {}
        super().__init__(self.message)


class ServiceNotReadyException(DeepRAGException):
    """Exception raised when the service is not ready."""
    
    def __init__(self, message: str = "Service is not ready"):
        super().__init__(message, status_code=503)


class InvalidRequestException(DeepRAGException):
    """Exception raised for invalid requests."""
    
    def __init__(self, message: str, details: Optional[dict] = None):
        super().__init__(message, status_code=400, details=details)


class ProcessingException(DeepRAGException):
    """Exception raised during processing."""
    
    def __init__(self, message: str, details: Optional[dict] = None):
        super().__init__(message, status_code=500, details=details)


class TimeoutException(DeepRAGException):
    """Exception raised when a timeout occurs."""
    
    def __init__(self, message: str = "Request timeout", details: Optional[dict] = None):
        super().__init__(message, status_code=504, details=details)


