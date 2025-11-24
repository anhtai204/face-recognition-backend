import uuid
from typing import Any, List, Optional

from sqlmodel import Session, select, func, and_

from app.core.security import get_password_hash, verify_password
from app.models import (
    User, UserCreate, UserUpdate,
    FaceEmbedding, FaceEmbeddingCreate, FaceEmbeddingUpdate,
    AttendanceRecord, AttendanceRecordCreate, AttendanceRecordUpdate,
    Event, EventCreate, EventUpdate
)

from sqlalchemy.orm import Session
# from sqlalchemy import select
import numpy as np

def create_user(*, session: Session, user_create: UserCreate) -> User:
    db_obj = User.model_validate(
        user_create, update={"hashed_password": get_password_hash(user_create.password)}
    )
    session.add(db_obj)
    session.commit()
    session.refresh(db_obj)
    return db_obj


def update_user(*, session: Session, db_user: User, user_in: UserUpdate) -> Any:
    user_data = user_in.model_dump(exclude_unset=True)
    extra_data = {}
    if "password" in user_data:
        password = user_data["password"]
        hashed_password = get_password_hash(password)
        extra_data["hashed_password"] = hashed_password
    db_user.sqlmodel_update(user_data, update=extra_data)
    session.add(db_user)
    session.commit()
    session.refresh(db_user)
    return db_user


def get_user_by_email(*, session: Session, email: str) -> User | None:
    # statement = select(User).where(User.email == email)
    # session_user = session.exec(statement).first()
    # print(">>>get user by email:", session_user)
    # return session_user
    statement = select(User).where(User.email == email)
    user = session.exec(statement).first()
    print(">>>get user by email:", user)
    return user

def get_user_by_id(*, session: Session, user_id: uuid.UUID) -> User | None:
    return session.get(User, user_id)

def authenticate(*, session: Session, email: str, password: str) -> User | None:
    db_user = get_user_by_email(session=session, email=email)
    if not db_user:
        return None
    if not verify_password(password, db_user.hashed_password):
        return None
    return db_user


# Item functions removed - using face recognition system instead


# Face Embedding CRUD operations
def create_face_embedding(*, session: Session, face_embedding_in: FaceEmbeddingCreate, user_id: uuid.UUID) -> FaceEmbedding:
    """Create a new face embedding for a user."""
    db_face_embedding = FaceEmbedding.model_validate(
        face_embedding_in, update={"user_id": user_id}
    )
    session.add(db_face_embedding)
    session.commit()
    session.refresh(db_face_embedding)
    return db_face_embedding


# def get_face_embeddings_by_user(*, session: Session, user_id: uuid.UUID, skip: int = 0, limit: int = 100) -> List[FaceEmbedding]:
#     """Get all face embeddings for a specific user."""
#     statement = (
#         select(FaceEmbedding)
#         .where(FaceEmbedding.user_id == user_id)
#         .offset(skip)
#         .limit(limit)
#         .order_by(FaceEmbedding.created_at.desc())
#     )
#     return session.exec(statement).all()

def get_face_embeddings_by_user(
    session: Session, user_id: uuid.UUID, skip: int = 0, limit: int = 100
) -> List[FaceEmbedding]:
    statement = (
        select(FaceEmbedding)
        .where(FaceEmbedding.user_id == user_id)
        .order_by(FaceEmbedding.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    try:
        return session.exec(statement).all()
    except Exception as e:
        session.rollback()   # DÒNG QUAN TRỌNG
        raise e

def get_face_embedding(*, session: Session, embedding_id: int) -> Optional[FaceEmbedding]:
    """Get a specific face embedding by ID."""
    return session.get(FaceEmbedding, embedding_id)


def update_face_embedding(*, session: Session, db_face_embedding: FaceEmbedding, face_embedding_in: FaceEmbeddingUpdate) -> FaceEmbedding:
    """Update a face embedding."""
    face_embedding_data = face_embedding_in.model_dump(exclude_unset=True)
    db_face_embedding.sqlmodel_update(face_embedding_data)
    session.add(db_face_embedding)
    session.commit()
    session.refresh(db_face_embedding)
    return db_face_embedding


def delete_face_embedding(*, session: Session, embedding_id: int) -> bool:
    """Delete a face embedding."""
    db_face_embedding = session.get(FaceEmbedding, embedding_id)
    if not db_face_embedding:
        return False
    session.delete(db_face_embedding)
    session.commit()
    return True


# def find_similar_faces(*, session: Session, query_embedding: List[float], threshold: float = 0.6, limit: int = 10) -> List[FaceEmbedding]:
#     """Find similar faces using vector similarity search."""
#     # Note: This is a placeholder implementation
#     # In a real implementation, you would use pgvector's similarity search
#     # For now, we'll return all embeddings and let the application layer handle similarity
#     statement = select(FaceEmbedding).limit(limit)
#     return session.exec(statement).all()

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# def find_similar_faces(session: Session, query_embedding: list, threshold: float = 0.6, limit: int = 1):
#     """
#     Tìm các khuôn mặt có embedding tương tự trong database.
#     Trả về danh sách các bản ghi có độ tương đồng cao nhất.
#     """
#     query_emb = np.array(query_embedding)
#     results = session.scalars(select(FaceEmbedding)).all()

#     similarities = []
#     for face in results:
#         db_emb = np.array(face.embedding)
#         similarity = cosine_similarity(query_emb, db_emb)
#         similarities.append((face, similarity))

#     # Sắp xếp theo độ giống giảm dần
#     similarities.sort(key=lambda x: x[1], reverse=True)

#     # Lọc theo threshold
#     filtered = [(f, s) for f, s in similarities if s >= threshold]

#     # Giới hạn kết quả
#     top_matches = filtered[:limit]

#     # Gắn thêm thuộc tính similarity để đọc lại ở router
#     for face, sim in top_matches:
#         setattr(face, "similarity", sim)

#     return [f for f, _ in top_matches]

def find_similar_faces(session: Session, query_embedding: list, threshold: float = 0.6, limit: int = 1):
    """
    Tìm các khuôn mặt tương tự trong database và trả về danh sách (face, similarity).
    """
    query_emb = np.array(query_embedding)
    results = session.scalars(select(FaceEmbedding)).all()

    similarities = []
    for face in results:
        db_emb = np.array(face.embedding)
        similarity = cosine_similarity(query_emb, db_emb)
        similarities.append({"face": face, "similarity": similarity})

    # Sắp xếp giảm dần theo similarity
    similarities.sort(key=lambda x: x["similarity"], reverse=True)

    # Lọc theo threshold
    filtered = [item for item in similarities if item["similarity"] >= threshold]

    # Giới hạn kết quả
    return filtered[:limit]

# Attendance Record CRUD operations
def create_attendance_record(*, session: Session, attendance_record_in: AttendanceRecordCreate, user_id: uuid.UUID) -> AttendanceRecord:
    """Create a new attendance record for a user."""
    db_attendance_record = AttendanceRecord.model_validate(
        attendance_record_in, update={"user_id": user_id}
    )
    session.add(db_attendance_record)
    session.commit()
    session.refresh(db_attendance_record)
    return db_attendance_record


def get_attendance_records_by_user(*, session: Session, user_id: uuid.UUID, skip: int = 0, limit: int = 100) -> List[AttendanceRecord]:
    """Get all attendance records for a specific user."""
    statement = (
        select(AttendanceRecord)
        .where(AttendanceRecord.user_id == user_id)
        .offset(skip)
        .limit(limit)
        .order_by(AttendanceRecord.timestamp.desc())
    )
    return session.exec(statement).all()


def get_attendance_records_by_date_range(*, session: Session, start_date: str, end_date: str, skip: int = 0, limit: int = 100) -> List[AttendanceRecord]:
    """Get attendance records within a date range."""
    statement = (
        select(AttendanceRecord)
        .where(
            and_(
                AttendanceRecord.timestamp >= start_date,
                AttendanceRecord.timestamp <= end_date
            )
        )
        .offset(skip)
        .limit(limit)
        .order_by(AttendanceRecord.timestamp.desc())
    )
    return session.exec(statement).all()


def get_attendance_record(*, session: Session, record_id: int) -> Optional[AttendanceRecord]:
    """Get a specific attendance record by ID."""
    return session.get(AttendanceRecord, record_id)


def update_attendance_record(*, session: Session, db_attendance_record: AttendanceRecord, attendance_record_in: AttendanceRecordUpdate) -> AttendanceRecord:
    """Update an attendance record."""
    attendance_record_data = attendance_record_in.model_dump(exclude_unset=True)
    db_attendance_record.sqlmodel_update(attendance_record_data)
    session.add(db_attendance_record)
    session.commit()
    session.refresh(db_attendance_record)
    return db_attendance_record


def delete_attendance_record(*, session: Session, record_id: int) -> bool:
    """Delete an attendance record."""
    db_attendance_record = session.get(AttendanceRecord, record_id)
    if not db_attendance_record:
        return False
    session.delete(db_attendance_record)
    session.commit()
    return True


def get_attendance_stats(*, session: Session, user_id: uuid.UUID, start_date: str, end_date: str) -> dict:
    """Get attendance statistics for a user within a date range."""
    statement = (
        select(
            func.count(AttendanceRecord.id).label("total_records"),
            func.count(func.case((AttendanceRecord.status == "present", 1))).label("present_count"),
            func.count(func.case((AttendanceRecord.status == "absent", 1))).label("absent_count"),
            func.count(func.case((AttendanceRecord.status == "late", 1))).label("late_count")
        )
        .where(
            and_(
                AttendanceRecord.user_id == user_id,
                AttendanceRecord.timestamp >= start_date,
                AttendanceRecord.timestamp <= end_date
            )
        )
    )
    result = session.exec(statement).first()
    
    if result:
        return {
            "total_records": result.total_records or 0,
            "present_count": result.present_count or 0,
            "absent_count": result.absent_count or 0,
            "late_count": result.late_count or 0,
            "attendance_rate": (result.present_count or 0) / max(result.total_records or 1, 1) * 100
        }
    return {
        "total_records": 0,
        "present_count": 0,
        "absent_count": 0,
        "late_count": 0,
        "attendance_rate": 0
    }


def create_event(
    *, 
    session: Session, 
    event_in: EventCreate, 
    created_by_id: uuid.UUID
) -> Event:
    # 1. Chuyển Pydantic model (EventCreate) thành một dict
    #    (dict này chỉ chứa title, description, start_time, end_time)
    event_data = event_in.model_dump()
    
    # 2. Thêm 'created_by_id' (lấy từ current_user) vào dict
    #    Key "created_by" phải khớp với tên trường trong model Event
    event_data["created_by"] = created_by_id
    
    if "department" in event_data and event_data["department"] == "":
        event_data["department"] = None
    
    # 3. Validate toàn bộ dữ liệu và tạo đối tượng model Event (CSDL)
    #    Hàm .model_validate() sẽ kiểm tra tất cả các trường.
    #    (SQLModel sẽ tự xử lý các trường 'id', 'created_at' (default))
    db_event = Event.model_validate(event_data)
    
    
    # 4. Thêm, commit, và refresh (chuẩn CRUD)
    session.add(db_event)
    session.commit()
    session.refresh(db_event)
    
    return db_event


def get_event_by_id(*, session: Session, event_id: uuid.UUID) -> Event | None:
    return session.get(Event, event_id)

def update_event(*, session: Session, db_event: Event, event_in: EventUpdate) -> Any:
    event_data = event_in.model_dump(exclude_unset=True)
    if "department" in event_data and event_data["department"] == "":
        event_data["department"] = None
    db_event.sqlmodel_update(event_data)
    session.add(db_event)   
    session.commit()
    session.refresh(db_event)
    return db_event

def delete_event(*, session: Session, event_id: uuid.UUID) -> bool:
    db_event = session.get(Event, event_id)
    if not db_event:
        return False
    session.delete(db_event)
    session.commit()
    return True