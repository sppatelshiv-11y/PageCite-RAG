from datetime import datetime, timezone, timedelta
from uuid import uuid4

import jwt
import pytest

from app.core.config import get_settings
from app.core.security import create_access_token, decode_access_token, hash_password, signing_key, verify_password


def test_password_hash_and_unicode_limit():
    value = "secret-pass123!"
    digest = hash_password(value)
    assert digest != value
    assert verify_password(value, digest)
    assert not verify_password("badpassword", digest)
    with pytest.raises(ValueError):
        hash_password("अ" * 25)


def test_token_roundtrip_and_tamper():
    owner = uuid4()
    token = create_access_token(owner)
    assert decode_access_token(token) == owner
    parts = token.split(".")
    parts[-1] = ("a" if parts[-1][0] != "a" else "b") + parts[-1][1:]
    with pytest.raises(jwt.InvalidTokenError):
        decode_access_token(".".join(parts))


def test_expired_token_and_wrong_audience():
    now = datetime.now(timezone.utc)
    settings = get_settings()
    base = {"sub": str(uuid4()), "type": "access", "jti": str(uuid4()),
            "iss": settings.jwt_issuer, "aud": settings.jwt_audience, "iat": now - timedelta(minutes=5),
            "nbf": now - timedelta(minutes=5), "exp": now - timedelta(seconds=1)}
    with pytest.raises(jwt.ExpiredSignatureError):
        decode_access_token(jwt.encode(base, signing_key(), algorithm="HS256"))
    base["exp"], base["aud"] = now + timedelta(minutes=5), "wrong"
    with pytest.raises(jwt.InvalidAudienceError):
        decode_access_token(jwt.encode(base, signing_key(), algorithm="HS256"))
