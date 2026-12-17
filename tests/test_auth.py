import pyotp
import pytest

from app.auth import MAX_FAILED, UserStore


def _user():
    s = UserStore()
    uri = s.register("asha", "S3cure-pass!")
    return s, pyotp.parse_uri(uri)


def test_password_and_totp_login():
    s, totp = _user()
    ticket = s.login("asha", "S3cure-pass!")
    token = s.verify_mfa(ticket, totp.now())
    assert s.current_user(token).username == "asha"


def test_password_is_hashed():
    s, _ = _user()
    assert s.users["asha"].password_hash != b"S3cure-pass!"


def test_wrong_code_rejected():
    s, _ = _user()
    with pytest.raises(PermissionError):
        s.verify_mfa(s.login("asha", "S3cure-pass!"), "000000")


def test_lockout():
    s, _ = _user()
    for _ in range(MAX_FAILED):
        with pytest.raises(PermissionError):
            s.login("asha", "wrong-pass")
    with pytest.raises(PermissionError, match="locked"):
        s.login("asha", "S3cure-pass!")
