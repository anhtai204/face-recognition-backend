import uuid
from datetime import datetime, date
from typing import Any, List

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlmodel import Session, select, func, and_

from app import crud
from app.api.deps import CurrentUser, SessionDep, get_current_active_superuser
from app.models import (
    AttendanceRecord,
    AttendanceRecordCreate,
    AttendanceRecordPublic,
    AttendanceRecordsPublic,
    AttendanceRecordUpdate,
    Message,
    User,
)

router = APIRouter(prefix="/attendance", tags=["attendance"])


@router.post("/check-in", response_model=AttendanceRecordPublic)
def check_in(
    *,
    session: SessionDep,
    location: str = None,
    notes: str = None,
    current_user: CurrentUser,
) -> Any:
    """
    Check in for attendance.
    """
    # Check if user already checked in today
    today = datetime.now().date()
    today_start = datetime.combine(today, datetime.min.time())
    today_end = datetime.combine(today, datetime.max.time())
    
    existing_record = session.exec(
        select(AttendanceRecord)
        .where(
            and_(
                AttendanceRecord.user_id == current_user.id,
                AttendanceRecord.timestamp >= today_start,
                AttendanceRecord.timestamp <= today_end,
                AttendanceRecord.status == "present"
            )
        )
    ).first()
    
    if existing_record:
        raise HTTPException(status_code=400, detail="Already checked in today")
    
    # Create attendance record
    attendance_data = AttendanceRecordCreate(
        status="present",
        location=location,
        confidence_score=1.0,  # Placeholder confidence score
        notes=notes
    )
    
    attendance_record = crud.create_attendance_record(
        session=session,
        attendance_record_in=attendance_data,
        user_id=current_user.id
    )
    
    return attendance_record


@router.post("/check-out", response_model=AttendanceRecordPublic)
def check_out(
    *,
    session: SessionDep,
    location: str = None,
    notes: str = None,
    current_user: CurrentUser,
) -> Any:
    """
    Check out for attendance.
    """
    # Check if user already checked out today
    today = datetime.now().date()
    today_start = datetime.combine(today, datetime.min.time())
    today_end = datetime.combine(today, datetime.max.time())
    
    existing_record = session.exec(
        select(AttendanceRecord)
        .where(
            and_(
                AttendanceRecord.user_id == current_user.id,
                AttendanceRecord.timestamp >= today_start,
                AttendanceRecord.timestamp <= today_end,
                AttendanceRecord.status == "checked_out"
            )
        )
    ).first()
    
    if existing_record:
        raise HTTPException(status_code=400, detail="Already checked out today")
    
    # Create attendance record
    attendance_data = AttendanceRecordCreate(
        status="checked_out",
        location=location,
        confidence_score=1.0,  # Placeholder confidence score
        notes=notes
    )
    
    attendance_record = crud.create_attendance_record(
        session=session,
        attendance_record_in=attendance_data,
        user_id=current_user.id
    )
    
    return attendance_record


@router.get("/my-records", response_model=AttendanceRecordsPublic)
def get_my_attendance_records(
    *,
    session: SessionDep,
    skip: int = 0,
    limit: int = 100,
    current_user: CurrentUser,
) -> Any:
    """
    Get current user's attendance records.
    """
    attendance_records = crud.get_attendance_records_by_user(
        session=session, user_id=current_user.id, skip=skip, limit=limit
    )
    
    # Count total records
    count_statement = select(func.count()).select_from(AttendanceRecord).where(AttendanceRecord.user_id == current_user.id)
    count = session.exec(count_statement).one()
    
    return AttendanceRecordsPublic(data=attendance_records, count=count)


@router.get("/records/{user_id}", response_model=AttendanceRecordsPublic, dependencies=[Depends(get_current_active_superuser)])
def get_user_attendance_records(
    *,
    session: SessionDep,
    user_id: uuid.UUID,
    skip: int = 0,
    limit: int = 100,
    current_user: CurrentUser,
) -> Any:
    """
    Get attendance records for a specific user (superuser only).
    """
    # Check if user exists
    user = session.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    
    attendance_records = crud.get_attendance_records_by_user(
        session=session, user_id=user_id, skip=skip, limit=limit
    )
    
    # Count total records
    count_statement = select(func.count()).select_from(AttendanceRecord).where(AttendanceRecord.user_id == user_id)
    count = session.exec(count_statement).one()
    
    return AttendanceRecordsPublic(data=attendance_records, count=count)


@router.get("/records", response_model=AttendanceRecordsPublic, dependencies=[Depends(get_current_active_superuser)])
def get_attendance_records_by_date_range(
    *,
    session: SessionDep,
    start_date: date = Query(..., description="Start date (YYYY-MM-DD)"),
    end_date: date = Query(..., description="End date (YYYY-MM-DD)"),
    skip: int = 0,
    limit: int = 100,
    current_user: CurrentUser,
) -> Any:
    """
    Get attendance records within a date range (superuser only).
    """
    start_datetime = datetime.combine(start_date, datetime.min.time())
    end_datetime = datetime.combine(end_date, datetime.max.time())
    
    attendance_records = crud.get_attendance_records_by_date_range(
        session=session,
        start_date=start_datetime.isoformat(),
        end_date=end_datetime.isoformat(),
        skip=skip,
        limit=limit
    )
    
    # Count total records
    count_statement = select(func.count()).select_from(AttendanceRecord).where(
        and_(
            AttendanceRecord.timestamp >= start_datetime,
            AttendanceRecord.timestamp <= end_datetime
        )
    )
    count = session.exec(count_statement).one()
    
    return AttendanceRecordsPublic(data=attendance_records, count=count)


@router.get("/stats/{user_id}", dependencies=[Depends(get_current_active_superuser)])
def get_user_attendance_stats(
    *,
    session: SessionDep,
    user_id: uuid.UUID,
    start_date: date = Query(..., description="Start date (YYYY-MM-DD)"),
    end_date: date = Query(..., description="End date (YYYY-MM-DD)"),
    current_user: CurrentUser,
) -> Any:
    """
    Get attendance statistics for a specific user (superuser only).
    """
    # Check if user exists
    user = session.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    
    start_datetime = datetime.combine(start_date, datetime.min.time())
    end_datetime = datetime.combine(end_date, datetime.max.time())
    
    stats = crud.get_attendance_stats(
        session=session,
        user_id=user_id,
        start_date=start_datetime.isoformat(),
        end_date=end_datetime.isoformat()
    )
    
    return stats


@router.get("/my-stats")
def get_my_attendance_stats(
    *,
    session: SessionDep,
    start_date: date = Query(..., description="Start date (YYYY-MM-DD)"),
    end_date: date = Query(..., description="End date (YYYY-MM-DD)"),
    current_user: CurrentUser,
) -> Any:
    """
    Get current user's attendance statistics.
    """
    start_datetime = datetime.combine(start_date, datetime.min.time())
    end_datetime = datetime.combine(end_date, datetime.max.time())
    
    stats = crud.get_attendance_stats(
        session=session,
        user_id=current_user.id,
        start_date=start_datetime.isoformat(),
        end_date=end_datetime.isoformat()
    )
    
    return stats


@router.get("/records/{user_id}/{record_id}", response_model=AttendanceRecordPublic, dependencies=[Depends(get_current_active_superuser)])
def get_attendance_record(
    *,
    session: SessionDep,
    user_id: uuid.UUID,
    record_id: int,
    current_user: CurrentUser,
) -> Any:
    """
    Get a specific attendance record (superuser only).
    """
    attendance_record = crud.get_attendance_record(session=session, record_id=record_id)
    if not attendance_record:
        raise HTTPException(status_code=404, detail="Attendance record not found")
    
    if attendance_record.user_id != user_id:
        raise HTTPException(status_code=403, detail="Attendance record does not belong to this user")
    
    return attendance_record


@router.patch("/records/{user_id}/{record_id}", response_model=AttendanceRecordPublic, dependencies=[Depends(get_current_active_superuser)])
def update_attendance_record(
    *,
    session: SessionDep,
    user_id: uuid.UUID,
    record_id: int,
    attendance_record_in: AttendanceRecordUpdate,
    current_user: CurrentUser,
) -> Any:
    """
    Update an attendance record (superuser only).
    """
    attendance_record = crud.get_attendance_record(session=session, record_id=record_id)
    if not attendance_record:
        raise HTTPException(status_code=404, detail="Attendance record not found")
    
    if attendance_record.user_id != user_id:
        raise HTTPException(status_code=403, detail="Attendance record does not belong to this user")
    
    attendance_record = crud.update_attendance_record(
        session=session, db_attendance_record=attendance_record, attendance_record_in=attendance_record_in
    )
    return attendance_record


@router.delete("/records/{user_id}/{record_id}", response_model=Message, dependencies=[Depends(get_current_active_superuser)])
def delete_attendance_record(
    *,
    session: SessionDep,
    user_id: uuid.UUID,
    record_id: int,
    current_user: CurrentUser,
) -> Any:
    """
    Delete an attendance record (superuser only).
    """
    attendance_record = crud.get_attendance_record(session=session, record_id=record_id)
    if not attendance_record:
        raise HTTPException(status_code=404, detail="Attendance record not found")
    
    if attendance_record.user_id != user_id:
        raise HTTPException(status_code=403, detail="Attendance record does not belong to this user")
    
    success = crud.delete_attendance_record(session=session, record_id=record_id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to delete attendance record")
    
    return Message(message="Attendance record deleted successfully")
