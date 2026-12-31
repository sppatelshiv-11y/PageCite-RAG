from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.core.config import get_settings
from app.core.security import DB, CurrentUser, create_access_token, dummy_hash, hash_password, verify_password
from app.db.models import User
from app.schemas import LoginRequest, RegisterRequest, RegisterResponse, TokenResponse, UserResponse

router = APIRouter(prefix="/auth", tags=["Authentication"])


def issue_token(user: User) -> TokenResponse:
    return TokenResponse(access_token=create_access_token(user.id),
                         expires_in=get_settings().access_token_minutes * 60)


@router.post("/register", response_model=RegisterResponse, status_code=201)
def register(payload: RegisterRequest, db: DB):
    """Create an account and return its first access token."""
    email = payload.email.strip().lower()
    user = User(email=email, password_hash=hash_password(payload.password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "An account with this email already exists") from None
    db.refresh(user)
    return RegisterResponse(**UserResponse.model_validate(user).model_dump(), **issue_token(user).model_dump())


def authenticate(db: DB, email: str, password: str) -> TokenResponse:
    user = db.scalar(select(User).where(User.email == email.strip().lower()))
    valid = verify_password(password, user.password_hash if user else dummy_hash())
    if not user or not valid:
        raise HTTPException(401, "Invalid email or password", headers={"WWW-Authenticate": "Bearer"})
    return issue_token(user)


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: DB):
    """Exchange JSON email/password for a bearer JWT."""
    return authenticate(db, payload.email, payload.password)


@router.post("/token", response_model=TokenResponse, include_in_schema=False)
def oauth_token(form: Annotated[OAuth2PasswordRequestForm, Depends()], db: DB):
    """OAuth2 form endpoint used by Swagger's Authorize dialog."""
    return authenticate(db, form.username, form.password)


@router.get("/me", response_model=UserResponse)
def me(user: CurrentUser):
    return user
