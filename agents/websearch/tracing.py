"""
Request Tracing Utilities

Provides request ID tracking and logging helpers for the websearch service.
This module is designed to be imported by both api.py and provider modules
without causing circular imports.
"""

import contextvars
import uuid


# Context variable to store request ID throughout the request lifecycle
_request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar('request_id', default='no-request')


def get_request_id() -> str:
    """Get the current request ID from context."""
    return _request_id_ctx.get()


def set_request_id(request_id: str = None) -> contextvars.Token:
    """
    Set the request ID in context. Returns a token for reset.
    
    Args:
        request_id: The request ID to set, or None to generate a new UUID
        
    Returns:
        Token to use with reset_request_id()
    """
    if request_id is None:
        request_id = str(uuid.uuid4())
    return _request_id_ctx.set(request_id)


def reset_request_id(token: contextvars.Token):
    """Reset the request ID context to its previous value."""
    _request_id_ctx.reset(token)


def log(message: str, component: str = None):
    """
    Log a message with the current request ID prefix.
    
    Args:
        message: The message to log
        component: Optional component name (e.g., "ContentFetcher", "Brightdata")
    
    Usage:
        log("Processing search query")
        log("Fetching content", component="ContentFetcher")
    """
    req_id = get_request_id()
    # Only show first 8 chars of request ID for readability
    short_id = req_id[:8] if req_id != 'no-request' else '-'
    
    if component:
        print(f"[{short_id}][{component}] {message}", flush=True)
    else:
        print(f"[{short_id}] {message}", flush=True)


def trace_log(message: str, component: str = None):
    """
    Log only if there's an active request ID (not during startup).
    Useful for avoiding clutter during initialization.
    """
    if get_request_id() != 'no-request':
        log(message, component)







