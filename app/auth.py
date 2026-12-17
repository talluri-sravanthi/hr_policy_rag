"""Authentication: bcrypt password hashes, TOTP second factor, lockout after failed attempts, expiring sessions
and roles. Users are kept in memory for the demo; swap UserStore for a database in production."""
import logging
import secrets
import time
from dataclasses import dataclass, field

import bcrypt
import pyotp

from .config import settings

log = logging.getLogger("hr_assistant.auth")
MAX_FAILED = 5
LOCK_SECONDS = 15 * 60


@dataclass
class User:
    username: str
    password_hash: bytes
    totp_secret: str
    role: str = "employee"
    failed: int = 0
    locked_until: float = 0.0


@dataclass
class UserStore:
    users: dict[str, User] = field(default_factory=dict)
    sessions: dict[str, tuple[str, float]] = field(default_factory=dict)
    pending_mfa: dict[str, str] = field(default_factory=dict)

    def register(self, username: str, password: str, role: str = "employee") -> str:
        secret = pyotp.random_base32()
        self.users[username] = User(username, bcrypt.hashpw(password.encode(), bcrypt.gensalt()), secret, role)
        return pyotp.TOTP(secret).provisioning_uri(name=username, issuer_name="HR Assistant")

    def login(self, username: str, password: str) -> str:
        """Step 1: password. Returns a short-lived MFA ticket."""
        user = self.users.get(username)
        if user is None:
            raise PermissionError("Invalid username or password.")
        if user.locked_until > time.time():
            raise PermissionError("Account locked after too many failed attempts. Try again later.")
        if not bcrypt.checkpw(password.encode(), user.password_hash):
            self._failed(user)
            raise PermissionError("Invalid username or password.")
        ticket = secrets.token_urlsafe(16)
        self.pending_mfa[ticket] = username
        return ticket

    def verify_mfa(self, ticket: str, code: str) -> str:
        """Step 2: TOTP code. Returns a session token."""
        username = self.pending_mfa.pop(ticket, None)
        if username is None:
            raise PermissionError("Login expired. Start again.")
        user = self.users[username]
        if not pyotp.TOTP(user.totp_secret).verify(code, valid_window=1):
            self._failed(user)
            raise PermissionError("Invalid authentication code.")
        user.failed = 0
        token = secrets.token_urlsafe(32)
        self.sessions[token] = (username, time.time() + settings.session_minutes * 60)
        log.info("sign-in user=%s", username)
        return token

    def current_user(self, token: str, role: str | None = None) -> User:
        username, expires = self.sessions.get(token, ("", 0.0))
        if not username or expires < time.time():
            self.sessions.pop(token, None)
            raise PermissionError("Session expired. Please sign in again.")
        user = self.users[username]
        if role and user.role != role:
            raise PermissionError("You do not have permission for this action.")
        return user

    def _failed(self, user: User) -> None:
        user.failed += 1
        log.warning("failed sign-in user=%s attempts=%d", user.username, user.failed)
        if user.failed >= MAX_FAILED:
            user.locked_until = time.time() + LOCK_SECONDS


store = UserStore()
