import uuid
from datetime import datetime
from typing import List, Optional

from pydantic import EmailStr
from sqlmodel import Field, Relationship, SQLModel, Column, DateTime, func
from sqlalchemy import ARRAY, Float, String

from pgvector.sqlalchemy import Vector
from sqlalchemy import Column
from typing import Optional
from enum import Enum

# ==============================================================
# USER MODELS
# ==============================================================

class UserBase(SQLModel):
    full_name: str = Field(default="", max_length=255)
    email: str = Field(default="", max_length=255, index=True)
    is_active: bool = True
    role: str = Field(default="employee", max_length=50)
    department: Optional[str] = Field(default=None, max_length=100)


class UserCreate(UserBase):
    password: str = Field(min_length=8, max_length=40)


class UserRegister(SQLModel):
    email: str = Field(max_length=255)
    password: str = Field(min_length=8, max_length=40)
    full_name: Optional[str] = Field(default=None, max_length=255)


class UserUpdate(UserBase):
    email: Optional[EmailStr] = Field(default=None, max_length=255)
    password: Optional[str] = Field(default=None, min_length=8, max_length=40)


class UserUpdateMe(SQLModel):
    full_name: Optional[str] = Field(default=None, max_length=255)
    email: Optional[EmailStr] = Field(default=None, max_length=255)


class UpdatePassword(SQLModel):
    current_password: str = Field(min_length=8, max_length=40)
    new_password: str = Field(min_length=8, max_length=40)

class ChangePassword(SQLModel):
    current_password: str = Field(min_length=8, max_length=40)
    new_password: str = Field(min_length=8, max_length=40)

class User(UserBase, table=True):
    __tablename__ = "users"

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    hashed_password: str
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        sa_column=Column(DateTime(timezone=True), server_default=func.now())
    )
    updated_at: datetime = Field(
        default_factory=datetime.utcnow,
        sa_column=Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    )

    # Relationships
    # face_embeddings: List["FaceEmbedding"] = Relationship(back_populates="user", cascade_delete=True)
    # attendance_records: List["AttendanceRecord"] = Relationship(back_populates="user", cascade_delete=True)

    # QUAN HỆ 1: Người check-in
    attendance_records: List["AttendanceRecord"] = Relationship(
        back_populates="user",
        sa_relationship_kwargs=dict(
            foreign_keys="[AttendanceRecord.user_id]"  # DÒNG NÀY!
        )
    )

    # QUAN HỆ 2: Người xác nhận (checked_by)
    checked_attendances: List["AttendanceRecord"] = Relationship(
        back_populates="checked_by_user",
        sa_relationship_kwargs=dict(
            foreign_keys="[AttendanceRecord.checked_by]"  # DÒNG NÀY!
        )
    )

    face_embeddings: List["FaceEmbedding"] = Relationship(
        back_populates="user",
        cascade_delete=True
    )
    
    # 1. Quan hệ tới Event (do user này TẠO)
    created_events: List["Event"] = Relationship(
        back_populates="creator",
        sa_relationship_kwargs=dict(foreign_keys="[Event.created_by]")
    )
    
    # 2. Quan hệ tới ManualLog (log *CHO* user này)
    manual_logs_for: List["ManualLog"] = Relationship(
        back_populates="user",
        sa_relationship_kwargs=dict(foreign_keys="[ManualLog.user_id]")
    )
    
    # 3. Quan hệ tới ManualLog (log *DO* user này tạo)
    manual_logs_created: List["ManualLog"] = Relationship(
        back_populates="creator",
        sa_relationship_kwargs=dict(foreign_keys="[ManualLog.created_by]")
    )


class UserPublic(UserBase):
    id: uuid.UUID
    created_at: datetime
    updated_at: datetime
    avatar: Optional[str] = None
    


class UsersPublic(SQLModel):
    data: List[UserPublic]
    count: int


# ==============================================================
# FACE EMBEDDING MODELS
# ==============================================================

class FaceEmbeddingBase(SQLModel):
    image_url: Optional[str] = Field(default=None, max_length=255)


class FaceEmbeddingCreate(FaceEmbeddingBase):
    # ✅ Đảm bảo embedding là list[float] và không bị lỗi khi insert
    # embedding: List[float] = Field(..., description="512-dimensional face embedding vector")
    embedding: List[float] = Field(
        sa_column=Column(Vector(512), nullable=False),
        description="512-dimensional face embedding vector"
    )


class FaceEmbeddingUpdate(SQLModel):
    image_url: Optional[str] = Field(default=None, max_length=255)


class FaceEmbedding(FaceEmbeddingBase, table=True):
    __tablename__ = "face_embeddings"

    id: Optional[uuid.UUID] = Field(default_factory=uuid.uuid4, primary_key=True)
    user_id: uuid.UUID = Field(foreign_key="users.id", nullable=False)
    # embedding: List[float] = Field(
    #     sa_column=Column(ARRAY(Float), nullable=False),
    #     description="512-dimensional face embedding vector"
    # )
    embedding: List[float] = Field(
        sa_column=Column(Vector(512), nullable=False),  # 512 là số chiều embedding
        description="512-dimensional face embedding vector"
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        sa_column=Column(DateTime(timezone=True), server_default=func.now())
    )

    user: Optional[User] = Relationship(back_populates="face_embeddings")


class FaceEmbeddingPublic(FaceEmbeddingBase):
    id: uuid.UUID
    user_id: uuid.UUID
    created_at: datetime
    # embedding: List[float]
    image_url: Optional[str]


class FaceEmbeddingsPublic(SQLModel):
    data: List[FaceEmbeddingPublic]
    count: int


# ==============================================================
# ATTENDANCE RECORD MODELS
# ==============================================================

class AttendanceRecordBase(SQLModel):
    status: str = Field(
        default="present",
        max_length=20,
        description="present | late | unknown | manual"
    )
    # location: Optional[str] = Field(default=None, max_length=100)
    confidence_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        decimal_places=4,
        description="Match confidence (0.0 → 1.0)"
    )
    # notes: Optional[str] = Field(default=None, max_length=500)


class AttendanceRecordCreate(AttendanceRecordBase):
    captured_image_url: str = Field(..., max_length=500)
    embedding: List[float] = Field(..., sa_column=Column(Vector(512)))


class AttendanceRecordUpdate(SQLModel):
    status: Optional[str] = Field(default=None, max_length=50)
    # location: Optional[str] = Field(default=None, max_length=100)
    confidence_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    # notes: Optional[str] = Field(default=None)


class AttendanceRecord(AttendanceRecordBase, table=True):
    __tablename__ = "attendance_records"

    id: Optional[uuid.UUID] = Field(
        default_factory=uuid.uuid4,
        primary_key=True,
        nullable=False
    )
    # user_id: uuid.UUID = Field(foreign_key="users.id", nullable=False)
    # timestamp: datetime = Field(
    #     default_factory=datetime.utcnow,
    #     sa_column=Column(DateTime(timezone=True), server_default=func.now())
    # )
    event_id: Optional[uuid.UUID] = Field(default=None, foreign_key="events.id")
    user_id: uuid.UUID = Field(foreign_key="users.id", nullable=False, ondelete="CASCADE")
    captured_image_url: str = Field(..., max_length=500)
    embedding: List[float] = Field(..., sa_column=Column(Vector(512)))
    
    checkin_time: datetime = Field(
        default_factory=datetime.utcnow,
        sa_column=Column(
            DateTime(timezone=True),
            server_default=func.now(),
            nullable=False
        )
    )
    checked_by: Optional[uuid.UUID] = Field(default=None, foreign_key="users.id")
    user: Optional[User] = Relationship(back_populates="attendance_records")
    
    event: Optional["Event"] = Relationship(
        back_populates="attendance_records",
        sa_relationship_kwargs=dict(foreign_keys="[AttendanceRecord.event_id]")
    )
    
    # Người check-in
    user: Optional["User"] = Relationship(
        back_populates="attendance_records",
        sa_relationship_kwargs=dict(foreign_keys="[AttendanceRecord.user_id]")
    )

    # Người xác nhận
    checked_by_user: Optional["User"] = Relationship(
        back_populates="checked_attendances",
        sa_relationship_kwargs=dict(foreign_keys="[AttendanceRecord.checked_by]")
    )


class AttendanceRecordPublic(AttendanceRecordBase):
    id: uuid.UUID
    user_id: uuid.UUID
    # timestamp: datetime
    checkin_time: datetime
    captured_image_url: str
    confidence_score: float


class AttendanceRecordsPublic(SQLModel):
    data: List[AttendanceRecordPublic]
    count: int


# ==============================================================
# FACE RECOGNITION MODELS
# ==============================================================

class FaceRecognitionRequest(SQLModel):
    image_url: str
    threshold: float = Field(default=0.6, ge=0.0, le=1.0)


class FaceRecognitionResponse(SQLModel):
    user_id: Optional[uuid.UUID] = None
    confidence: Optional[float] = None
    is_recognized: bool
    message: str
    accuracy: Optional[float] = None
    bbox: Optional[List[int]] = None


class FaceEnrollmentRequest(SQLModel):
    image_url: str
    user_id: uuid.UUID


class FaceEnrollmentResponse(SQLModel):
    success: bool
    message: str
    embedding_id: uuid.UUID | None = Field(default=None, description="ID of the created face embedding")



# ==============================================================
# TOKEN & AUTH MODELS
# ==============================================================

class Message(SQLModel):
    message: str


class Token(SQLModel):
    access_token: str
    token_type: str = "bearer"


class TokenPayload(SQLModel):
    sub: Optional[str] = None


class NewPassword(SQLModel):
    token: str
    new_password: str = Field(min_length=8, max_length=40)


# ==============================================================
# EVENT MODELS (Sự kiện)
# ==============================================================

class EventType(str, Enum):
    CLASS = "class"
    EVENT = "event"
    SHIFT = "shift"

class EventBase(SQLModel):
    """
    Base model cho Event, chứa các trường dữ liệu cốt lõi.
    """
    title: str = Field(..., max_length=100)
    description: Optional[str] = Field(default=None)
    start_time: datetime
    end_time: datetime
    event_type: EventType = Field(..., sa_column=Column(String), description="Loại sự kiện: class, event, hoặc shift")
    # Mặc định là None (tương ứng với NULL trong DB - dành cho toàn công ty)
    department: Optional[str] = Field(default=None, max_length=100)
    
class EventCreate(EventBase):
    """
    Model dùng khi tạo Event mới.
    'created_by' sẽ được truyền vào hàm crud từ current_user.
    """
    pass

class EventUpdate(SQLModel):
    """
    Model dùng khi cập nhật Event (cho PATCH), tất cả đều là Optional.
    """
    title: Optional[str] = Field(default=None, max_length=100)
    description: Optional[str] = Field(default=None)
    start_time: Optional[datetime] = Field(default=None)
    end_time: Optional[datetime] = Field(default=None)
    event_type: Optional[EventType] = Field(default=None)
    department: Optional[str] = Field(default=None, max_length=100)
    
class Event(EventBase, table=True):
    """
    Model chính cho bảng 'events', đại diện cho CSDL.
    """
    __tablename__ = "events"

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        sa_column=Column(DateTime(timezone=True), server_default=func.now())
    )
    
    # Foreign Key: Người tạo sự kiện
    created_by: Optional[uuid.UUID] = Field(default=None, foreign_key="users.id")

    # --- Relationships ---
    
    # 1. Quan hệ tới User (Người tạo)
    creator: Optional["User"] = Relationship(
        back_populates="created_events",
        sa_relationship_kwargs=dict(foreign_keys="[Event.created_by]")
    )

    # 2. Quan hệ tới AttendanceRecord (Các lượt điểm danh cho sự kiện này)
    attendance_records: List["AttendanceRecord"] = Relationship(
        back_populates="event",
        sa_relationship_kwargs=dict(foreign_keys="[AttendanceRecord.event_id]")
    )
    
    # 3. Quan hệ tới ManualLog (Các lượt log thủ công cho sự kiện này)
    manual_logs: List["ManualLog"] = Relationship(
        back_populates="event",
        sa_relationship_kwargs=dict(foreign_keys="[ManualLog.event_id]")
    )


class EventPublic(EventBase):
    """
    Model public, an toàn để trả về cho client.
    """
    id: uuid.UUID
    created_at: datetime
    created_by: Optional[uuid.UUID]


class EventsPublic(SQLModel):
    """
    Model chứa danh sách các Event public.
    """
    data: List[EventPublic]
    count: int
    

# ==============================================================
# MANUAL LOG MODELS
# ==============================================================

class ManualLogBase(SQLModel):
    """
    Base model cho ManualLog.
    """
    reason: Optional[str] = Field(default=None, description="Lý do ghi danh thủ công")


class ManualLogCreate(ManualLogBase):
    """
    Model dùng khi tạo ManualLog mới.
    'created_by' sẽ được truyền vào hàm crud từ current_user.
    """
    user_id: uuid.UUID = Field(..., description="User được ghi danh")
    event_id: uuid.UUID = Field(..., description="Sự kiện được ghi danh")


class ManualLogUpdate(SQLModel):
    """
    Model dùng khi cập nhật ManualLog (chỉ cho phép sửa lý do).
    """
    reason: Optional[str] = Field(default=None)


class ManualLog(ManualLogBase, table=True):
    """
    Model chính cho bảng 'manual_logs', đại diện cho CSDL.
    """
    __tablename__ = "manual_logs"

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        sa_column=Column(DateTime(timezone=True), server_default=func.now())
    )
    
    # Foreign Keys
    user_id: Optional[uuid.UUID] = Field(default=None, foreign_key="users.id")
    event_id: Optional[uuid.UUID] = Field(default=None, foreign_key="events.id")
    created_by: Optional[uuid.UUID] = Field(default=None, foreign_key="users.id") # Admin/Supervisor

    # --- Relationships ---

    # 1. Quan hệ tới User (Người được ghi danh)
    user: Optional["User"] = Relationship(
        back_populates="manual_logs_for",
        sa_relationship_kwargs=dict(foreign_keys="[ManualLog.user_id]")
    )
    
    # 2. Quan hệ tới Event (Sự kiện được ghi danh)
    event: Optional["Event"] = Relationship(
        back_populates="manual_logs",
        sa_relationship_kwargs=dict(foreign_keys="[ManualLog.event_id]")
    )

    # 3. Quan hệ tới User (Người tạo log thủ công)
    creator: Optional["User"] = Relationship(
        back_populates="manual_logs_created",
        sa_relationship_kwargs=dict(foreign_keys="[ManualLog.created_by]")
    )


class ManualLogPublic(ManualLogBase):
    """
    Model public, an toàn để trả về cho client.
    """
    id: uuid.UUID
    created_at: datetime
    user_id: Optional[uuid.UUID]
    event_id: Optional[uuid.UUID]
    created_by: Optional[uuid.UUID]


class ManualLogsPublic(SQLModel):
    """
    Model chứa danh sách các ManualLog public.
    """
    data: List[ManualLogPublic]
    count: int

