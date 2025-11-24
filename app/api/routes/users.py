import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import col, delete, func, select

from app import crud
from app.api.deps import (
    CurrentUser,
    SessionDep,
    get_current_active_superuser,
)
from app.core.config import settings
from app.core.security import get_password_hash, verify_password
from app.models import (
    Message,
    UpdatePassword,
    User,
    UserCreate,
    UserPublic,
    UserRegister,
    UsersPublic,
    UserUpdate,
    UserUpdateMe,
    FaceEmbedding,
    FaceEmbeddingCreate
)
from app.utils import generate_new_account_email, send_email

from typing import Any, List, Optional

router = APIRouter(prefix="/users", tags=["users"])


# @router.get(
#     "/",
#     dependencies=[Depends(get_current_active_superuser)],
#     response_model=UsersPublic,
# )
# def read_users(session: SessionDep, skip: int = 0, limit: int = 100) -> Any:
#     """
#     Retrieve users.
#     """
    

#     count_statement = select(func.count()).select_from(User)
#     count = session.exec(count_statement).one()

#     statement = select(User).offset(skip).limit(limit)
#     users = session.exec(statement).all()

#     return UsersPublic(data=users, count=count)


@router.get(
    "/",
    dependencies=[Depends(get_current_active_superuser)],
    response_model=UsersPublic,
)
def read_users(session: SessionDep, skip: int = 0, limit: int = 100) -> Any:
    """
    Retrieve users with avatar (image_url of first embedding).
    """
    # Đếm tổng số user
    count_statement = select(func.count()).select_from(User)
    count = session.exec(count_statement).one()

    # Lấy danh sách user
    statement = select(User).offset(skip).limit(limit)
    users = session.exec(statement).all()

    # Bổ sung trường avatar
    user_list = []
    for user in users:
        avatar_url = session.exec(
            select(FaceEmbedding.image_url)
            .where(FaceEmbedding.user_id == user.id)
            .limit(1)
        ).first()

        # Gộp dữ liệu
        user_data = user.dict()
        user_data["avatar"] = avatar_url
        user_list.append(user_data)

    return UsersPublic(data=user_list, count=count)


@router.post(
    # "/", dependencies=[Depends(get_current_active_superuser)], response_model=UserPublic
    "/", response_model=UserPublic, dependencies=[Depends(get_current_active_superuser)]
    
)
def create_user(*, session: SessionDep, user_in: UserCreate) -> Any:
    """
    Create new user.
    """
    user = crud.get_user_by_email(session=session, email=user_in.email)
    if user:
        raise HTTPException(
            status_code=400,
            detail="The user with this email already exists in the system.",
        )

    user = crud.create_user(session=session, user_create=user_in)
    if settings.emails_enabled and user_in.email:
        email_data = generate_new_account_email(
            email_to=user_in.email, username=user_in.email, password=user_in.password
        )
        send_email(
            email_to=user_in.email,
            subject=email_data.subject,
            html_content=email_data.html_content,
        )
    return user


@router.patch("/me", response_model=UserPublic)
def update_user_me(
    *, session: SessionDep, user_in: UserUpdateMe, current_user: CurrentUser
) -> Any:
    """
    Update own user.
    """

    if user_in.email:
        existing_user = crud.get_user_by_email(session=session, email=user_in.email)
        if existing_user and existing_user.id != current_user.id:
            raise HTTPException(
                status_code=409, detail="User with this email already exists"
            )
    user_data = user_in.model_dump(exclude_unset=True)
    current_user.sqlmodel_update(user_data)
    session.add(current_user)
    session.commit()
    session.refresh(current_user)
    return current_user


@router.patch("/me/password", response_model=Message)
def update_password_me(
    *, session: SessionDep, body: UpdatePassword, current_user: CurrentUser
) -> Any:
    """
    Update own password.
    """
    if not verify_password(body.current_password, current_user.hashed_password):
        raise HTTPException(status_code=400, detail="Incorrect password")
    if body.current_password == body.new_password:
        raise HTTPException(
            status_code=400, detail="New password cannot be the same as the current one"
        )
    hashed_password = get_password_hash(body.new_password)
    current_user.hashed_password = hashed_password
    session.add(current_user)
    session.commit()
    return Message(message="Password updated successfully")


@router.get("/me", response_model=UserPublic)
def read_user_me(current_user: CurrentUser) -> Any:
    """
    Get current user.
    """
    return current_user


@router.delete("/me", response_model=Message)
def delete_user_me(session: SessionDep, current_user: CurrentUser) -> Any:
    """
    Delete own user.
    """
    if current_user.is_superuser:
        raise HTTPException(
            status_code=403, detail="Super users are not allowed to delete themselves"
        )
    session.delete(current_user)
    session.commit()
    return Message(message="User deleted successfully")


@router.post("/signup", response_model=UserPublic)
def register_user(session: SessionDep, user_in: UserRegister) -> Any:
    """
    Create new user without the need to be logged in.
    """
    user = crud.get_user_by_email(session=session, email=user_in.email)
    if user:
        raise HTTPException(
            status_code=400,
            detail="The user with this email already exists in the system",
        )
    user_create = UserCreate.model_validate(user_in)
    user = crud.create_user(session=session, user_create=user_create)
    return user


@router.get("/{user_id}", response_model=UserPublic)
def read_user_by_id(
    user_id: uuid.UUID, session: SessionDep, current_user: CurrentUser
) -> Any:
    """
    Get a specific user by id.
    """
    user = session.get(User, user_id)
    if user == current_user:
        return user
    if not current_user.is_superuser:
        raise HTTPException(
            status_code=403,
            detail="The user doesn't have enough privileges",
        )
    return user


@router.patch(
    "/{user_id}",
    dependencies=[Depends(get_current_active_superuser)],
    response_model=UserPublic,
)
def update_user(
    *,
    session: SessionDep,
    user_id: uuid.UUID,
    user_in: UserUpdate,
) -> Any:
    """
    Update a user.
    """

    db_user = session.get(User, user_id)
    if not db_user:
        raise HTTPException(
            status_code=404,
            detail="The user with this id does not exist in the system",
        )
    if user_in.email:
        existing_user = crud.get_user_by_email(session=session, email=user_in.email)
        if existing_user and existing_user.id != user_id:
            raise HTTPException(
                status_code=409, detail="User with this email already exists"
            )

    db_user = crud.update_user(session=session, db_user=db_user, user_in=user_in)
    return db_user


@router.delete("/{user_id}", dependencies=[Depends(get_current_active_superuser)])
def delete_user(
    session: SessionDep, current_user: CurrentUser, user_id: uuid.UUID
) -> Message:
    """
    Delete a user.
    """
    user = session.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    if user == current_user:
        raise HTTPException(
            status_code=403, detail="Super users are not allowed to delete themselves"
        )
    # Delete related face embeddings and attendance records will be handled by CASCADE
    session.delete(user)
    session.commit()
    return Message(message="User deleted successfully")


class UserCreateWithEmbeddings(UserCreate): # Kế thừa từ UserCreate
    embeddings: Optional[List[List[float]]] = []
    image_urls: Optional[List[str]] = []
    


@router.post("/create-user-with-embeddings", response_model=UserPublic)
def create_user_with_embeddings(
    *, 
    session: SessionDep, 
    user_in: UserCreateWithEmbeddings, # <--- Dùng model mới
) -> Any:
    user = crud.get_user_by_email(session=session, email=user_in.email)
    if user:
        raise HTTPException(status_code=400, detail="Email already exists")

    try:
        # 1. Tạo user
        db_user = crud.create_user(session=session, user_create=user_in)
        session.flush() # Lấy user.id mà chưa commit

        # 2. Thêm embeddings nếu có (SỬA LẠI KHÚC NÀY)
        if user_in.embeddings:
            # Dùng enumerate để lấy cả index (i) và vector (emb_vector)
            for i, emb_vector in enumerate(user_in.embeddings):
                
                # Lấy image_url tương ứng bằng index
                # (Thêm kiểm tra để tránh lỗi nếu số lượng không khớp)
                image_url = None
                if user_in.image_urls and i < len(user_in.image_urls):
                    image_url = user_in.image_urls[i]
                
                print(f"Creating embedding for user {db_user.id} with image_url: {image_url}")

                face_emb_data = FaceEmbeddingCreate(
                    embedding=emb_vector,
                    image_url=image_url # <--- Dùng image_url từ payload
                )
                crud.create_face_embedding(
                    session=session, 
                    face_embedding_in=face_emb_data,
                    user_id=db_user.id # Gán user_id mới
                )
        
        session.commit() # Lưu cả user và embeddings
        session.refresh(db_user)
        return db_user
    
    except Exception as e:
        session.rollback() # Hoàn tác nếu lỗi
        raise HTTPException(status_code=500, detail=f"Failed to create: {e}")