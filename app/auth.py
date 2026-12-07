"""Admin authorization for destructive actions on the shared knowledge base."""

from __future__ import annotations

import hmac

from app.config import settings


def admin_configured() -> bool:
    """Return True if an admin password is set, i.e. deletion can be unlocked."""
    return bool(settings.admin_password)


def is_admin(candidate: str | None) -> bool:
    """Return True if `candidate` matches the configured admin password."""
    if not settings.admin_password or not candidate:
        return False
    # Constant-time compare so the password can't be recovered through timing.
    return hmac.compare_digest(candidate.encode(), settings.admin_password.encode())
