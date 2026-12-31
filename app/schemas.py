from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class RegisterRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"email": "demo@example.com", "password": "StrongPass123!"}]})
    email: EmailStr
    password: str = Field(min_length=8, max_length=72)

    @field_validator("password")
    @classmethod
    def password_limit(cls, value: str):
        if len(value.encode()) > 72:
            raise ValueError("Password exceeds bcrypt's 72-byte limit")
        return value


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=72)


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    email: EmailStr
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class RegisterResponse(UserResponse, TokenResponse):
    pass


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    doc_id: UUID = Field(validation_alias="id")
    filename: str
    total_pages: int
    chunk_count: int
    status: Literal["processing", "ready", "failed", "deleting"]
    error: str | None = None
    created_at: datetime


class AskRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"question": "What is the refund policy?", "top_k": 5},
        {"question": "वापसी नीति क्या है?", "top_k": 5},
    ]})
    doc_id: UUID | None = None
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    mode: Literal["auto", "question", "overview"] = "auto"

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str):
        if not value.strip():
            raise ValueError("Question cannot be blank")
        return value.strip()


class Citation(BaseModel):
    doc_id: UUID
    filename: str
    page_number: int = Field(ge=1)
    snippet: str
    score: float | None = Field(default=None, ge=-1, le=1, description="Cosine similarity for Q&A; null for unranked overview excerpts")


class AskResponse(BaseModel):
    answer: str
    language: Literal["hi", "en"]
    found_evidence: bool
    citations: list[Citation]
    answer_mode: Literal["qa", "overview"] = "qa"
