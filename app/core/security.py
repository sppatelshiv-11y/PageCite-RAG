"""Bcrypt credentials, expiring HS256 JWTs and authenticated user dependency."""
import os
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Annotated

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.database import get_db
from app.db.models import User

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")


@lru_cache
def signing_key() -> str:
    settings = get_settings()
    if settings.jwt_secret:
        return settings.jwt_secret.get_secret_value()
    path = settings.jwt_secret_file
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Link a fully-written secret atomically, even if multiple workers start.
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    if not path.exists():
        try:
            fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as stream:
                stream.write(secrets.token_urlsafe(48))
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temp, path)
            except FileExistsError:
                pass
        finally:
            temp.unlink(missing_ok=True)
    key = path.read_text().strip()
    if len(key.encode()) < 32:
        raise RuntimeError("JWT secret file is invalid")
    return key


def password_bytes(password: str) -> bytes:
    raw = password.encode("utf-8")
    if not 1 <= len(raw) <= 72:
        raise ValueError("Password must be 1–72 UTF-8 bytes (bcrypt limit)")
    return raw


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password_bytes(password), bcrypt.gensalt(rounds=get_settings().bcrypt_rounds)).decode()


def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password_bytes(password), hashed.encode())
    except (ValueError, TypeError):
        return False


@lru_cache
def dummy_hash() -> str:
    return hash_password(secrets.token_urlsafe(32))


def create_access_token(user_id: uuid.UUID) -> str:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    return jwt.encode(
        {"sub": str(user_id), "iat": now, "nbf": now,
         "exp": now + timedelta(minutes=settings.access_token_minutes),
         "iss": settings.jwt_issuer, "aud": settings.jwt_audience,
         "jti": str(uuid.uuid4()), "type": "access"},
        signing_key(), algorithm="HS256",
    )


def decode_access_token(token: str) -> uuid.UUID:
    settings = get_settings()
    payload = jwt.decode(
        token, signing_key(), algorithms=["HS256"],
        issuer=settings.jwt_issuer, audience=settings.jwt_audience,
        options={"require": ["sub", "exp", "iat", "nbf", "iss", "aud", "jti", "type"]},
    )
    if payload["type"] != "access":
        raise jwt.InvalidTokenError("Wrong token type")
    return uuid.UUID(payload["sub"])


def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)], db: Annotated[Session, Depends(get_db)]
) -> User:
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired access token",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        user_id = decode_access_token(token)
    except (jwt.InvalidTokenError, ValueError, TypeError, AttributeError):
        raise unauthorized from None
    user = db.get(User, user_id)
    if user is None:
        raise unauthorized
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
DB = Annotated[Session, Depends(get_db)]
