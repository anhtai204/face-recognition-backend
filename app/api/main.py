from fastapi import APIRouter

from app.api.routes import login, private, users, utils, face_recognition, attendance, event
from app.core.config import settings

api_router = APIRouter()
api_router.include_router(login.router)
api_router.include_router(users.router)
api_router.include_router(utils.router)
api_router.include_router(face_recognition.router)
api_router.include_router(attendance.router)
api_router.include_router(event.router)


if settings.ENVIRONMENT == "local":
    api_router.include_router(private.router)
