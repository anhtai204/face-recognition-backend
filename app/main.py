import sentry_sdk
from fastapi import FastAPI
from fastapi.routing import APIRoute
from starlette.middleware.cors import CORSMiddleware

from app.api.main import api_router
from app.core.config import settings

from app.core.config import settings
print("SQLALCHEMY_DATABASE_URI:", settings.SQLALCHEMY_DATABASE_URI)

from fastapi.staticfiles import StaticFiles

##
from app.core.db import engine
from app.models import SQLModel
SQLModel.metadata.create_all(engine)
##


# def custom_generate_unique_id(route: APIRoute) -> str:
#     return f"{route.tags[0]}-{route.name}"

def custom_generate_unique_id(route: APIRoute) -> str:
    return f"{route.tags[0] if route.tags else 'misc'}-{route.name}"

if settings.SENTRY_DSN and settings.ENVIRONMENT != "local":
    sentry_sdk.init(dsn=str(settings.SENTRY_DSN), enable_tracing=True)

app = FastAPI(
    title=settings.PROJECT_NAME,
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    generate_unique_id_function=custom_generate_unique_id,
)

# Set all CORS enabled origins
if settings.all_cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.all_cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
# PHỤC VỤ ẢNH QUA URL
app.mount("/app/images_input", StaticFiles(directory="app/images_input"), name="images_input")
app.mount("/app/images_cropped", StaticFiles(directory="app/images_cropped"), name="images_cropped")

# Sentry
if settings.SENTRY_DSN and settings.ENVIRONMENT != "local":
    sentry_sdk.init(dsn=str(settings.SENTRY_DSN), enable_tracing=True)

app.include_router(api_router, prefix=settings.API_V1_STR)

# Trang chủ test
@app.get("/")
async def root():
    return {"message": "Face API chạy ngon! Truy cập /docs để test"}