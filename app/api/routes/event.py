import uuid
from datetime import datetime, date
from typing import Any, List

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlmodel import Session, select, func, and_

from app import crud
from app.api.deps import CurrentUser, SessionDep, get_current_active_superuser
from app.models import (
    EventPublic,
    EventCreate,
    EventsPublic,
    Event,
    EventUpdate,
    Message
)

router = APIRouter(prefix="/events", tags=["events"])


@router.post("/", response_model=EventPublic, dependencies=[Depends(get_current_active_superuser)])
def create_event(
    *,
    session: SessionDep,
    event_in: EventCreate,
    current_user: CurrentUser,
) -> Any:
    """
    Tạo một sự kiện mới (chỉ superuser).
    """
    event = crud.create_event(
        session=session, 
        event_in=event_in, 
        created_by_id=current_user.id
    )
    return event

@router.get("/", response_model=EventsPublic)
def get_events(
    *,
    session: SessionDep,
    skip: int = 0,
    limit: int = 100,
    # current_user: CurrentUser,
) -> Any:
    # Đếm tổng số events
    count_statement = select(func.count()).select_from(Event)
    count = session.exec(count_statement).one()
    
    # Lấy danh sách events
    statement = select(Event).offset(skip).limit(limit)
    events = session.exec(statement).all()
    
    return EventsPublic(count=count, data=events)


@router.get("/{event_id}", response_model=EventPublic)
def get_event(
    *,
    session: SessionDep,
    event_id: uuid.UUID,
    current_user: CurrentUser, # Bất kỳ user nào cũng có thể xem chi tiết sự kiện
) -> Any:
    """
    Lấy chi tiết một sự kiện cụ thể.
    """
    event = crud.get_event(session=session, event_id=event_id)
    if not event:
        raise HTTPException(status_code=404, detail="Event not found")
    return event


@router.patch(
    "/{event_id}", 
    response_model=EventPublic, 
    dependencies=[Depends(get_current_active_superuser)]
)
def update_event(
    *,
    session: SessionDep,
    event_id: uuid.UUID,
    event_in: EventUpdate,
) -> Any:
    """
    Cập nhật một sự kiện (chỉ superuser).
    """
    db_event = crud.get_event_by_id(session=session, event_id=event_id)
    if not db_event:
        raise HTTPException(status_code=404, detail="Event not found")
    
    event = crud.update_event(
        session=session, db_event=db_event, event_in=event_in
    )
    return event


@router.delete(
    "/{event_id}", 
    response_model=Message, 
    dependencies=[Depends(get_current_active_superuser)]
)
def delete_event(
    *,
    session: SessionDep,
    event_id: uuid.UUID,
) -> Any:
    """
    Xóa một sự kiện (chỉ superuser).
    """
    event = crud.get_event_by_id(session=session, event_id=event_id)
    if not event:
        raise HTTPException(status_code=404, detail="Event not found")
    
    crud.delete_event(session=session, event_id=event_id)
    return Message(message="Event deleted successfully")
