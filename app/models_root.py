import uuid
from datetime import datetime
from typing import List

from pydantic import EmailStr
from sqlmodel import Field, Relationship, SQLModel, Column, DateTime, func
from sqlalchemy import ARRAY, Float


# Shared properties
class UserBase(SQLModel):
    # email: EmailStr = Field(unique=True, index=True, max_length=255)
    # is_active: bool = True
    # is_superuser: bool = False
    # full_name: str | None = Field(default=None, max_length=255)
    full_name: str = Field(default="", max_length=255)
    email: str = Field(default="", max_length=255, index=True)
    is_active: bool = True
    role: str = Field(default="employee", max_length=50)
    department: str | None = Field(default=None, max_length=100)
    


# Properties to receive via API on creation
class UserCreate(UserBase):
    password: str = Field(min_length=8, max_length=40)


class UserRegister(SQLModel):
    email: str = Field(max_length=255)
    password: str = Field(min_length=8, max_length=40)
    full_name: str | None = Field(default=None, max_length=255)


# Properties to receive via API on update, all are optional
class UserUpdate(UserBase):
    email: EmailStr | None = Field(default=None, max_length=255)  # type: ignore
    password: str | None = Field(default=None, min_length=8, max_length=40)


class UserUpdateMe(SQLModel):
    full_name: str | None = Field(default=None, max_length=255)
    email: EmailStr | None = Field(default=None, max_length=255)


class UpdatePassword(SQLModel):
    current_password: str = Field(min_length=8, max_length=40)
    new_password: str = Field(min_length=8, max_length=40)


# Database model, database table inferred from class name
class User(UserBase, table=True):
    __tablename__ = "users"
    
    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    hashed_password: str
    role: str
    department: str | None = Field(default=None, max_length=100)
    created_at: datetime = Field(default_factory=datetime.utcnow, sa_column=Column(DateTime(timezone=True), server_default=func.now()))
    updated_at: datetime = Field(default_factory=datetime.utcnow, sa_column=Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now()))
    
    # Relationships
    face_embeddings: List["FaceEmbedding"] = Relationship(back_populates="user", cascade_delete=True)
    attendance_records: List["AttendanceRecord"] = Relationship(back_populates="user", cascade_delete=True)


# Properties to return via API, id is always required
class UserPublic(UserBase):
    id: uuid.UUID
    created_at: datetime
    updated_at: datetime


class UsersPublic(SQLModel):
    data: List[UserPublic]
    count: int


# Face Embedding Models
class FaceEmbeddingBase(SQLModel):
    image_path: str | None = Field(default=None, max_length=255)


class FaceEmbeddingCreate(FaceEmbeddingBase):
    embedding: List[float] = Field(description="Face embedding vector with 512 dimensions")


class FaceEmbeddingUpdate(SQLModel):
    image_path: str | None = Field(default=None, max_length=255)


class FaceEmbedding(FaceEmbeddingBase, table=True):
    __tablename__ = "face_embeddings"
    
    id: int = Field(primary_key=True)
    user_id: uuid.UUID = Field(foreign_key="users.id", nullable=False, ondelete="CASCADE")
    embedding: List[float] = Field(
        description="Face embedding vector with 512 dimensions",
        sa_column=Column(ARRAY(Float), nullable=False)
    )
    created_at: datetime = Field(default_factory=datetime.utcnow, sa_column=Column(DateTime(timezone=True), server_default=func.now()))
    
    # Relationships
    user: User | None = Relationship(back_populates="face_embeddings")


class FaceEmbeddingPublic(FaceEmbeddingBase):
    id: int
    user_id: uuid.UUID
    created_at: datetime


class FaceEmbeddingsPublic(SQLModel):
    data: List[FaceEmbeddingPublic]
    count: int


# Attendance Record Models
class AttendanceRecordBase(SQLModel):
    status: str = Field(default="present", max_length=50)
    location: str | None = Field(default=None, max_length=100)
    confidence_score: float | None = Field(default=None, ge=0.0, le=1.0)
    notes: str | None = Field(default=None)


class AttendanceRecordCreate(AttendanceRecordBase):
    pass


class AttendanceRecordUpdate(SQLModel):
    status: str | None = Field(default=None, max_length=50)
    location: str | None = Field(default=None, max_length=100)
    confidence_score: float | None = Field(default=None, ge=0.0, le=1.0)
    notes: str | None = Field(default=None)


class AttendanceRecord(AttendanceRecordBase, table=True):
    __tablename__ = "attendance_records"
    
    id: int = Field(primary_key=True)
    user_id: uuid.UUID = Field(foreign_key="users.id", nullable=False, ondelete="CASCADE")
    timestamp: datetime = Field(default_factory=datetime.utcnow, sa_column=Column(DateTime(timezone=True), server_default=func.now()))
    
    # Relationships
    user: User | None = Relationship(back_populates="attendance_records")


class AttendanceRecordPublic(AttendanceRecordBase):
    id: int
    user_id: uuid.UUID
    timestamp: datetime


class AttendanceRecordsPublic(SQLModel):
    data: List[AttendanceRecordPublic]
    count: int


# Face Recognition Models
class FaceRecognitionRequest(SQLModel):
    image_path: str = Field(description="Path to the image file for face recognition")
    threshold: float = Field(default=0.6, ge=0.0, le=1.0, description="Similarity threshold for face matching")


class FaceRecognitionResponse(SQLModel):
    user_id: uuid.UUID | None = Field(default=None, description="Matched user ID if found")
    confidence: float | None = Field(default=None, ge=0.0, le=1.0, description="Confidence score of the match")
    is_recognized: bool = Field(description="Whether a face was recognized")
    message: str = Field(description="Response message")


class FaceEnrollmentRequest(SQLModel):
    image_path: str = Field(description="Path to the image file for face enrollment")
    user_id: uuid.UUID = Field(description="User ID to enroll the face for")


class FaceEnrollmentResponse(SQLModel):
    success: bool = Field(description="Whether enrollment was successful")
    message: str = Field(description="Response message")
    embedding_id: int | None = Field(default=None, description="ID of the created face embedding")


# Generic message
class Message(SQLModel):
    message: str


# JSON payload containing access token
class Token(SQLModel):
    access_token: str
    token_type: str = "bearer"


# Contents of JWT token
class TokenPayload(SQLModel):
    sub: str | None = None


class NewPassword(SQLModel):
    token: str
    new_password: str = Field(min_length=8, max_length=40)
