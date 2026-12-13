"""Safe error messages: never read exception text or response bodies."""
def error_status(exc):
    for field in ("status_code", "code"):
        value = getattr(exc, field, None)
        if type(value) is int:
            return value
    value = getattr(getattr(exc, "response", None), "status_code", None)
    return value if type(value) is int else None


def safe_error(exc):
    name = type(exc).__name__
    status = error_status(exc)
    if status == 401 or name == "AuthenticationError":
        message = "Authentication failed (401)."
    elif status == 429 or name == "RateLimitError":
        message = "Rate limit reached (429)."
    elif isinstance(exc, (ConnectionError, TimeoutError)) or any(
        word in name.lower() for word in ("connection", "timeout", "connecterror")
    ):
        message = "Connection failed or timed out."
    else:
        message = "Operation failed."
    return f"{name}: {message}"
