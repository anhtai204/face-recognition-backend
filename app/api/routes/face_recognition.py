import uuid
from typing import Any, List

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlmodel import Session, select, func

from app import crud
from app.api.deps import CurrentUser, SessionDep, get_current_active_superuser
from app.models import (
    FaceEmbedding,
    FaceEmbeddingCreate,
    FaceEmbeddingPublic,
    FaceEmbeddingsPublic,
    FaceEmbeddingUpdate,
    FaceRecognitionRequest,
    FaceRecognitionResponse,
    FaceEnrollmentRequest,
    FaceEnrollmentResponse,
    Message,
    User,
)
import os
from app.core.config import settings

from app.services.face_pipeline import detect_and_extract_embeddings

from datetime import datetime

from fastapi.responses import JSONResponse

import numpy as np

router = APIRouter(prefix="/face-recognition", tags=["face-recognition"])


# @router.post("/enroll", response_model=FaceEnrollmentResponse)
# def enroll_face(
#     *,
#     session: SessionDep,
#     user_id: uuid.UUID,
#     image_file: UploadFile = File(...),
#     current_user: CurrentUser,
# ) -> Any:
#     """
#     Enroll a face for a user by uploading an image.
#     """
#     print('>>>current_user:', current_user)
#     # Check if user exists
#     user = session.get(User, user_id)
#     if not user:
#         raise HTTPException(status_code=404, detail="User not found")
    
#     # Check permissions - users can only enroll their own face or superusers can enroll any face
#     # if not current_user.is_superuser and current_user.id != user_id:
#     if current_user.role.strip().lower() != "admin" and current_user.id != user_id:
#         raise HTTPException(status_code=403, detail="Not enough permissions")
    
#     # TODO: Implement face detection and embedding extraction
#     # For now, we'll create a placeholder embedding
#     placeholder_embedding = [0.0] * 512  # 512-dimensional vector
    
#     # Create face embedding
#     face_embedding_data = FaceEmbeddingCreate(
#         embedding=placeholder_embedding,
#         image_path=image_file.filename
#     )
    
#     try:
#         face_embedding = crud.create_face_embedding(
#             session=session,
#             face_embedding_in=face_embedding_data,
#             user_id=user_id
#         )
#         return FaceEnrollmentResponse(
#             success=True,
#             message="Face enrolled successfully",
#             embedding_id=face_embedding.id
#         )
#     except Exception as e:
#         raise HTTPException(status_code=400, detail=f"Failed to enroll face: {str(e)}")




# @router.post("/enroll", response_model=FaceEnrollmentResponse)
# def enroll_face(
#     *,
#     session: SessionDep,
#     user_id: uuid.UUID,
#     image_files: List[UploadFile] = File(...),
#     current_user: CurrentUser,
# ) -> Any:
#     """
#     Enroll multiple face images for a user by uploading several images.
#     """

#     print(f">>> current_user: {current_user.email}, role={current_user.role}")

#     # 1️⃣ Kiểm tra user
#     user = session.get(User, user_id)
#     if not user:
#         raise HTTPException(status_code=404, detail="User not found")

#     # 2️⃣ Kiểm tra quyền
#     if current_user.role.strip().lower() != "admin" and current_user.id != user_id:
#         raise HTTPException(status_code=403, detail="Not enough permissions")

#     # 3️⃣ Duyệt từng ảnh, xử lý và lưu embedding
#     saved_embeddings = []
#     failed_files = []

#     for img_file in image_files:
#         print(f"[INFO] Processing file: {img_file.filename}")
#         try:
#             # Đọc toàn bộ bytes ảnh
#             image_bytes = img_file.file.read()

#             # 4️⃣ Phát hiện & trích xuất embedding
#             embedding, num_faces = detect_and_extract_embeddings(image_bytes)
#             if embedding is None or num_faces == 0:
#                 print(f"[WARN] No face detected in {img_file.filename}")
#                 failed_files.append(img_file.filename)
#                 continue

#             # 5️⃣ Lưu vào database
#             face_embedding_data = FaceEmbeddingCreate(
#                 embedding=embedding,
#                 image_url=img_file.filename,
#             )

#             face_embedding = crud.create_face_embedding(
#                 session=session,
#                 face_embedding_in=face_embedding_data,
#                 user_id=user_id,
#             )

#             saved_embeddings.append(face_embedding.id)

#         except Exception as e:
#             print(f"[ERROR] Failed to process {img_file.filename}: {e}")
#             failed_files.append(img_file.filename)
#             continue

#     # 6️⃣ Trả kết quả
#     if not saved_embeddings:
#         raise HTTPException(status_code=400, detail="No valid face embeddings were saved")

#     msg = f"Successfully enrolled {len(saved_embeddings)} image(s)"
#     if failed_files:
#         msg += f", skipped {len(failed_files)} file(s): {', '.join(failed_files)}"

#     return FaceEnrollmentResponse(
#         success=True,
#         message=msg,
#         embedding_id=saved_embeddings[-1],
#     )

@router.post("/enroll", response_model=FaceEnrollmentResponse)
def enroll_face(
    *,
    session: SessionDep,
    user_id: uuid.UUID,
    image_files: List[UploadFile] = File(...),
    current_user: CurrentUser,
) -> Any:
    """
    📸 Enroll multiple face images for a user.
    - Mỗi ảnh sẽ được detect khuôn mặt → trích xuất embedding (ArcFace)
    - Lưu embedding vào DB
    - Trả về kết quả cho từng ảnh
    """

    print(f">>> current_user: {current_user.email}, role={current_user.role}")

    # 1️⃣ Kiểm tra user hợp lệ
    user = session.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # 2️⃣ Kiểm tra quyền: chỉ admin hoặc chính chủ user_id mới được enroll
    if current_user.role.strip().lower() != "admin" and current_user.id != user_id:
        raise HTTPException(status_code=403, detail="Not enough permissions")

    # 3️⃣ Biến tạm lưu kết quả
    saved_embeddings = []
    failed_files = []

    # 4️⃣ Duyệt qua từng ảnh
    for img_file in image_files:
        filename = img_file.filename
        print(f"[INFO] Processing file: {filename}")
        try:
            image_bytes = img_file.file.read()
            if not image_bytes:
                raise ValueError("Empty image file")
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            input_filename = f"{user.full_name}_{timestamp}.jpg"

            # 5️⃣ Phát hiện & trích xuất embedding
            # embeddings, num_faces = detect_and_extract_embeddings(image_bytes, username=user.full_name)
            embeddings, num_faces, _, _ = detect_and_extract_embeddings(
                image_bytes,
                username=user.full_name,
                timestamp=timestamp,
                input_filename=input_filename
            )

            # Trường hợp không phát hiện khuôn mặt
            if embeddings is None or num_faces == 0:
                print(f"[WARN] No face detected in {filename}")
                failed_files.append(filename)
                continue

            # Nếu có nhiều khuôn mặt, chỉ lấy khuôn mặt đầu tiên (để tránh nhầm lẫn)
            embedding = embeddings[0]

            # 6️⃣ Chuẩn bị dữ liệu để lưu
            face_embedding_data = FaceEmbeddingCreate(
                embedding=embedding,
                # image_url=filename,
                # image_url=os.path.join(settings.BACKEND_HOST, "app", "images_input", user.full_name, filename)
                image_url = os.path.join(
                    settings.BACKEND_HOST,
                    "app", "images_input",
                    user.full_name,
                    input_filename
                ).replace("\\", "/")
            )

            # 7️⃣ Ghi DB
            face_embedding = crud.create_face_embedding(
                session=session,
                face_embedding_in=face_embedding_data,
                user_id=user_id,
            )

            saved_embeddings.append(face_embedding.id)

        except Exception as e:
            print(f"[ERROR] Failed to process {filename}: {e}")
            failed_files.append(filename)
            continue

    # 8️⃣ Xử lý kết quả trả về
    if not saved_embeddings:
        raise HTTPException(status_code=400, detail="No valid face embeddings were saved")

    msg = f"✅ Successfully enrolled {len(saved_embeddings)} image(s)"
    if failed_files:
        msg += f", ⚠️ skipped {len(failed_files)} file(s): {', '.join(failed_files)}"

    return FaceEnrollmentResponse(
        success=True,
        message=msg,
        embedding_id=saved_embeddings[-1],
    )


    
# @router.post("/recognize", response_model=FaceRecognitionResponse)
# def recognize_face(
#     *,
#     session: SessionDep,
#     image_file: UploadFile = File(...),
#     threshold: float = 0.6,
# ) -> Any:
#     """
#     Nhận diện khuôn mặt từ ảnh tải lên.
#     """
#     try:
#         # 1️⃣ Đọc ảnh
#         image_bytes = image_file.file.read()

#         # 2️⃣ Phát hiện & trích xuất embedding
#         embeddings, num_faces = detect_and_extract_embeddings(image_bytes)
#         if embeddings is None or num_faces == 0:
#             raise HTTPException(status_code=400, detail="Không phát hiện khuôn mặt nào trong ảnh")

#         # ⚠️ Nếu có nhiều khuôn mặt → chỉ dùng khuôn mặt đầu tiên
#         embedding = embeddings[0]

#         # 3️⃣ Tìm khuôn mặt tương tự trong database
#         similar_faces = crud.find_similar_faces(
#             session=session,
#             query_embedding=embedding,
#             threshold=threshold,
#             limit=1
#         )

#         # 4️⃣ Xử lý kết quả
#         if similar_faces and len(similar_faces) > 0:
#             top_match = similar_faces[0]
#             matched_face = top_match["face"]         # ✅ truy cập object FaceEmbedding
#             confidence = float(top_match["similarity"])  # ✅ truy cập similarity đúng cách

#             return FaceRecognitionResponse(
#                 user_id=matched_face.user_id,
#                 confidence=confidence,
#                 accuracy=confidence,
#                 is_recognized=True,
#                 message=f"Khuôn mặt trùng khớp với user {matched_face.user.full_name} (độ tin cậy {confidence:.2f})"
#             )
#         else:
#             return FaceRecognitionResponse(
#                 user_id=None,
#                 confidence=None,
#                 accuracy=None,
#                 is_recognized=False,
#                 message="Không tìm thấy khuôn mặt phù hợp trong cơ sở dữ liệu"
#             )

#     except Exception as e:
#         print(f"[ERROR] Recognition failed: {e}")
#         raise HTTPException(status_code=500, detail=f"Lỗi xử lý nhận diện khuôn mặt: {str(e)}")

@router.post("/recognize", response_model=FaceRecognitionResponse)
def recognize_face(
    *,
    session: SessionDep,
    image_file: UploadFile = File(...),
    threshold: float = 0.6,
) -> Any:
    """
    Nhận diện khuôn mặt từ ảnh tải lên.
    """
    try:
        # 1️⃣ Đọc ảnh
        image_bytes = image_file.file.read()

        # 2️⃣ Phát hiện & trích xuất embedding
        embeddings, num_faces, _, bboxes_list = detect_and_extract_embeddings(image_bytes)
        
        if embeddings is None or num_faces == 0:
            raise HTTPException(status_code=400, detail="Không phát hiện khuôn mặt nào trong ảnh")

        # ⚠️ Nếu có nhiều khuôn mặt → chỉ dùng khuôn mặt đầu tiên
        embedding = embeddings[0]
        bbox = bboxes_list[0].tolist()

        # 3️⃣ Tìm khuôn mặt tương tự trong database
        similar_faces = crud.find_similar_faces(
            session=session,
            query_embedding=embedding,
            threshold=threshold,
            limit=1
        )

        # 4️⃣ Xử lý kết quả
        if similar_faces and len(similar_faces) > 0:
            top_match = similar_faces[0]
            matched_face = top_match["face"]         # ✅ truy cập object FaceEmbedding
            confidence = float(top_match["similarity"])  # ✅ truy cập similarity đúng cách

            return FaceRecognitionResponse(
                user_id=matched_face.user_id,
                confidence=confidence,
                accuracy=confidence,
                is_recognized=True,
                message=f"Khuôn mặt trùng khớp với user {matched_face.user.full_name} (độ tin cậy {confidence:.2f})",
                bbox=bbox
            )
        else:
            return FaceRecognitionResponse(
                user_id=None,
                confidence=None,
                accuracy=None,
                is_recognized=False,
                message="Không tìm thấy khuôn mặt phù hợp trong cơ sở dữ liệu",
                bbox=bbox
            )

    except Exception as e:
        print(f"[ERROR] Recognition failed: {e}")
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý nhận diện khuôn mặt: {str(e)}")



@router.get("/embeddings/{user_id}", response_model=FaceEmbeddingsPublic)
def get_user_face_embeddings(
    *,
    session: SessionDep,
    user_id: uuid.UUID,
    skip: int = 0,
    limit: int = 100,
    current_user: CurrentUser,
) -> Any:
    """
    Get all face embeddings for a specific user.
    """
    try:
        # Check permissions
        if current_user.role.strip().lower() != "admin" and current_user.id != user_id:
            raise HTTPException(status_code=403, detail="Not enough permissions")
        
        # Check if user exists
        user = session.get(User, user_id)
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        
        # Get face embeddings
        face_embeddings = crud.get_face_embeddings_by_user(
            session=session, user_id=user_id, skip=skip, limit=limit
        )
        
        # Count total embeddings
        count_statement = select(func.count()).select_from(FaceEmbedding).where(FaceEmbedding.user_id == user_id)
        count = session.exec(count_statement).one()
        
        return FaceEmbeddingsPublic(data=face_embeddings, count=count)
    except Exception:
        session.rollback()   # DÒNG QUAN TRỌNG 2
        raise


@router.get("/embeddings/{user_id}/{embedding_id}", response_model=FaceEmbeddingPublic)
def get_face_embedding(
    *,
    session: SessionDep,
    user_id: uuid.UUID,
    embedding_id: int,
    current_user: CurrentUser,
) -> Any:
    """
    Get a specific face embedding by ID.
    """
    # Check permissions
    if not current_user.is_superuser and current_user.id != user_id:
        raise HTTPException(status_code=403, detail="Not enough permissions")
    
    face_embedding = crud.get_face_embedding(session=session, embedding_id=embedding_id)
    if not face_embedding:
        raise HTTPException(status_code=404, detail="Face embedding not found")
    
    if face_embedding.user_id != user_id:
        raise HTTPException(status_code=403, detail="Face embedding does not belong to this user")
    
    return face_embedding


@router.patch("/embeddings/{user_id}/{embedding_id}", response_model=FaceEmbeddingPublic)
def update_face_embedding(
    *,
    session: SessionDep,
    user_id: uuid.UUID,
    embedding_id: int,
    face_embedding_in: FaceEmbeddingUpdate,
    current_user: CurrentUser,
) -> Any:
    """
    Update a face embedding.
    """
    # Check permissions
    if not current_user.is_superuser and current_user.id != user_id:
        raise HTTPException(status_code=403, detail="Not enough permissions")
    
    face_embedding = crud.get_face_embedding(session=session, embedding_id=embedding_id)
    if not face_embedding:
        raise HTTPException(status_code=404, detail="Face embedding not found")
    
    if face_embedding.user_id != user_id:
        raise HTTPException(status_code=403, detail="Face embedding does not belong to this user")
    
    face_embedding = crud.update_face_embedding(
        session=session, db_face_embedding=face_embedding, face_embedding_in=face_embedding_in
    )
    return face_embedding


@router.delete("/embeddings/{user_id}/{embedding_id}", response_model=Message)
def delete_face_embedding(
    *,
    session: SessionDep,
    user_id: uuid.UUID,
    embedding_id: uuid.UUID,
    current_user: CurrentUser,
) -> Any:
    """
    Delete a face embedding.
    """
    # Check permissions
    if current_user.role.strip().lower() != "admin" and current_user.id != user_id:
            raise HTTPException(status_code=403, detail="Not enough permissions")
    
    face_embedding = crud.get_face_embedding(session=session, embedding_id=embedding_id)
    if not face_embedding:
        raise HTTPException(status_code=404, detail="Face embedding not found")
    
    if face_embedding.user_id != user_id:
        raise HTTPException(status_code=403, detail="Face embedding does not belong to this user")
    
    success = crud.delete_face_embedding(session=session, embedding_id=embedding_id)
    if not success:
        raise HTTPException(status_code=400, detail="Failed to delete face embedding")
    
    return Message(message="Face embedding deleted successfully")


@router.get("/embeddings/", response_model=FaceEmbeddingsPublic, dependencies=[Depends(get_current_active_superuser)])
def get_all_face_embeddings(
    *,
    session: SessionDep,
    skip: int = 0,
    limit: int = 100,
    current_user: CurrentUser,
) -> Any:
    """
    Get all face embeddings (superuser only).
    """
    statement = select(FaceEmbedding).offset(skip).limit(limit).order_by(FaceEmbedding.created_at.desc())
    face_embeddings = session.exec(statement).all()
    
    count_statement = select(func.count()).select_from(FaceEmbedding)
    count = session.exec(count_statement).one()
    
    return FaceEmbeddingsPublic(data=face_embeddings, count=count)



def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# @router.post("/extract-embeddings")
# async def extract_embeddings(
#     files: List[UploadFile] = File(...),
#     username: str = Form("guest"),
# ):
#     try:
#         embeddings = []

#         for file in files:
#             image_bytes = await file.read()
#             emb_list, count = detect_and_extract_embeddings(image_bytes, username=username)
#             if emb_list is None or count == 0:
#                 raise HTTPException(status_code=400, detail=f"No face detected in {file.filename}")

#             # Lấy embedding đầu tiên
#             embeddings.append(emb_list[0])

#         # Kiểm tra độ tương đồng giữa các embedding
#         n = len(embeddings)
#         similarities = []
#         for i in range(n):
#             for j in range(i + 1, n):
#                 sim = cosine_similarity(embeddings[i], embeddings[j])
#                 similarities.append(sim)

#         if not similarities:
#             avg_sim = 1.0  # Mặc định là 1.0 (hoàn hảo) nếu chỉ có 1 ảnh
#         else:
#             avg_sim = float(np.mean(similarities))
#         same_person = avg_sim > 0.65  # Ngưỡng có thể tinh chỉnh

#         if not same_person:
#             return JSONResponse(
#                 content={
#                     "status": "fail",
#                     "reason": "Uploaded images do not appear to be the same person.",
#                     "average_similarity": avg_sim,
#                 },
#                 status_code=400,
#             )

#         # Tạo embedding trung bình
#         avg_embedding = np.mean(embeddings, axis=0).tolist()
        
#         embeddings_list = [emb.tolist() for emb in embeddings]

#         return JSONResponse(
#             content={
#                 "status": "success",
#                 "username": username,
#                 # "same_person": True,
#                 "isConsistent": same_person,
#                 "average_similarity": avg_sim,
#                 "faces_detected": len(embeddings),
#                 "embedding_avg": avg_embedding,
#                 "embeddings": embeddings_list,
#             },
#             status_code=200,
#         )
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Failed to process images: {e}")

@router.post("/extract-embeddings")
async def extract_embeddings(
    files: List[UploadFile] = File(...),
    username: str = Form("guest"),
):
    try:
        embeddings = []
        image_urls = []

        for file in files:
            image_bytes = await file.read()
            if not image_bytes:
                raise ValueError("Empty image file")
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            input_filename = f"{username}_{timestamp}.jpg"
            
            emb_list, count, paths_list, _ = detect_and_extract_embeddings(
                image_bytes, 
                username=username,
                timestamp=timestamp,
                input_filename=input_filename)
            
            if emb_list is None or count == 0:
                raise HTTPException(status_code=400, detail=f"No face detected in {file.filename}")

            # Lấy embedding đầu tiên
            embeddings.append(emb_list[0])
            cropped_filename = os.path.basename(paths_list[0])
            public_url = os.path.join(
                    settings.BACKEND_HOST,
                    "app", 
                    # "images_input",
                    "images_cropped",
                    username,
                    # input_filename
                    cropped_filename
                ).replace("\\", "/")

            image_urls.append(public_url)

        # Kiểm tra độ tương đồng giữa các embedding
        n = len(embeddings)
        similarities = []
        for i in range(n):
            for j in range(i + 1, n):
                sim = cosine_similarity(embeddings[i], embeddings[j])
                similarities.append(sim)

        if not similarities:
            avg_sim = 1.0  # Mặc định là 1.0 (hoàn hảo) nếu chỉ có 1 ảnh
        else:
            avg_sim = float(np.mean(similarities))
        same_person = avg_sim > 0.45  # Ngưỡng có thể tinh chỉnh

        if not same_person:
            return JSONResponse(
                content={
                    "status": "fail",
                    "reason": "Uploaded images do not appear to be the same person.",
                    "average_similarity": avg_sim,
                },
                # status_code=400,
                status_code=200,
            )

        # Tạo embedding trung bình
        avg_embedding = np.mean(embeddings, axis=0).tolist()
        
        embeddings_list = [emb.tolist() for emb in embeddings]

        return JSONResponse(
            content={
                "status": "success",
                "username": username,
                # "same_person": True,
                "isConsistent": same_person,
                "average_similarity": avg_sim,
                "faces_detected": len(embeddings),
                "embedding_avg": avg_embedding,
                "embeddings": embeddings_list,
                "image_urls": image_urls
            },
            status_code=200,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process images: {e}")
    
    
import cv2
from typing import Optional
try:
    from app.services.face_pipeline import face_app, normalize_embedding
except ImportError:
    raise ImportError(
        "Không thể import 'face_app' hoặc 'normalize_embedding'. "
        "Hãy đảm bảo chúng được định nghĩa trong 'app/services/face_pipeline.py'"
    )

def preprocess_image(image_bytes: bytes) -> Optional[np.ndarray]:
    """Chuyển đổi bytes ảnh thô sang ma trận OpenCV (BGR)."""
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return img_bgr
    except Exception as e:
        print(f"[ERROR] preprocess_image thất bại: {e}")
        return None
    
@router.post("/recognize-crop", response_model=FaceRecognitionResponse)
def recognize_cropped_face(
    *,
    session: SessionDep,
    image_file: UploadFile = File(...),
    threshold: float = 0.6,
) -> Any:
    """
    Nhận diện khuôn mặt từ một ảnh ĐÃ ĐƯỢC CẮT SẴN.
    Endpoint này KHÔNG chạy detection, chỉ chạy recognition.
    """
    try:
        # 1️⃣ Đọc ảnh crop
        image_bytes = image_file.file.read()
        
        # 2️⃣ Đọc ảnh bằng OpenCV (HÀM NÀY ĐÃ TỒN TẠI)
        img_bgr = preprocess_image(image_bytes)
        if img_bgr is None or img_bgr.size == 0:
            raise HTTPException(status_code=400, detail="Ảnh crop không hợp lệ")

        # 3️⃣ Trích xuất embedding (HÀM NÀY ĐÃ TỒN TẠI)
        # face_app.get() sẽ chạy trên ảnh đã crop
        faces = face_app.get(img_bgr)
        if len(faces) == 0:
            return
            # raise HTTPException(status_code=400, detail="Không tìm thấy embedding trong ảnh crop")
        
        # HÀM NÀY ĐÃ TỒN TẠI
        embedding = normalize_embedding(faces[0].embedding)
        
        # Lấy bbox (tọa độ của mặt trong ảnh crop, dùng để debug)
        bbox = faces[0].bbox.astype(int).tolist() 

        # 4️⃣ Tìm khuôn mặt tương tự trong database
        similar_faces = crud.find_similar_faces(
            session=session,
            query_embedding=embedding,
            threshold=threshold,
            limit=1
        )

        # 5️⃣ Xử lý kết quả
        if similar_faces and len(similar_faces) > 0:
            top_match = similar_faces[0]
            matched_face = top_match["face"]
            confidence = float(top_match["similarity"])

            return FaceRecognitionResponse(
                user_id=matched_face.user_id,
                confidence=confidence,
                accuracy=confidence,
                is_recognized=True,
                message=f"Khuôn mặt trùng khớp với user {matched_face.user.full_name}",
                bbox=bbox # Trả về bbox (để debug)
            )
        else:
            return FaceRecognitionResponse(
                user_id=None,
                confidence=None,
                accuracy=None,
                is_recognized=False,
                message="Không tìm thấy khuôn mặt phù hợp",
                bbox=bbox # Vẫn trả về (để debug)
            )

    except Exception as e:
        print(f"[ERROR] Cropped recognition failed: {e}")
        # raise HTTPException(status_code=500, detail=f"Lỗi xử lý ảnh crop: {str(e)}")



# update user embeddings 
SELF_CONSISTENCY_THRESHOLD = 0.45  # Ngưỡng tự kiểm tra (các ảnh mới phải giống nhau)
PROFILE_MATCH_THRESHOLD = 0.65  # Ngưỡng so với profile hiện có
@router.post("/update-user-embeddings")
async def update_user_embeddings(
    *,
    session: SessionDep, # Thêm session CSDL
    files: List[UploadFile] = File(...),
    user_id: uuid.UUID = Form(...), # Thêm ID của user cần cập nhật
    current_user: CurrentUser,      # (Tùy chọn) Thêm để kiểm tra quyền
):
    """
    Xác thực và (tùy chọn) cập nhật embedding cho một user đã tồn tại.
    1. Kiểm tra các ảnh mới có nhất quán (cùng 1 người) không.
    2. Nếu user đã có embedding, kiểm tra ảnh mới có khớp với hồ sơ cũ không.
    """

    # (Tùy chọn) Kiểm tra quyền: Chỉ Admin/Supervisor mới được cập nhật
    if current_user.role.strip().lower() not in ("admin", "supervisor"):
        raise HTTPException(status_code=403, detail="Not enough permissions")
        
    # 1. KIỂM TRA USER
    user = crud.get_user_by_id(session=session, user_id=user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    try:
        new_embeddings = []
        new_image_urls = []

        for file in files:
            image_bytes = await file.read()
            if not image_bytes:
                raise ValueError("Empty image file")
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            input_filename = f"{user.full_name}_{timestamp}.jpg"
            
            # (Giả sử hàm này trả về cả paths_list, nếu không, logic URL của bạn sẽ khác)
            emb_list, count, paths_list, bboxes_list = detect_and_extract_embeddings(
                image_bytes, 
                username=user.full_name,
                timestamp=timestamp,
                input_filename=input_filename
            )
            
            if emb_list is None or count == 0 or paths_list is None:
                raise HTTPException(status_code=400, detail=f"No face detected in {file.filename}")

            new_embeddings.append(emb_list[0])
            
            # (Sửa logic URL: Dùng ảnh crop thay vì ảnh input)
            cropped_filename = os.path.basename(paths_list[0])
            public_url = os.path.join(
                settings.BACKEND_HOST,
                "app", 
                "images_cropped", # <-- Dùng ảnh crop
                user.full_name,
                cropped_filename
            ).replace("\\", "/")
            new_image_urls.append(public_url)

        # 2. KIỂM TRA 1: TỰ NHẤT QUÁN (SELF-CONSISTENCY)
        n = len(new_embeddings)
        similarities = []
        for i in range(n):
            for j in range(i + 1, n):
                sim = cosine_similarity(new_embeddings[i], new_embeddings[j])
                similarities.append(sim)

        avg_self_sim = 1.0 if not similarities else float(np.mean(similarities))
        is_self_consistent = avg_self_sim > SELF_CONSISTENCY_THRESHOLD

        if not is_self_consistent:
            return JSONResponse(
                content={
                    "status": "fail",
                    "reason": f"Các ảnh mới tải lên không nhất quán (độ giống: {avg_self_sim*100:.0f}%)",
                    "average_similarity": avg_self_sim,
                },
                status_code=200, # Vẫn trả về 200 (theo pattern của bạn)
            )

        # 3. KIỂM TRA 2: KHỚP VỚI HỒ SƠ CŨ (CROSS-CONSISTENCY)
        
        # Lấy embedding trung bình của các ảnh MỚI
        avg_new_embedding = np.mean(new_embeddings, axis=0)
        
        # Lấy các embedding CŨ từ CSDL
        existing_embeddings = crud.get_face_embeddings_by_user(
            session=session, user_id=user_id
        )

        if existing_embeddings:
            # User này đã có embedding -> BẮT BUỘC kiểm tra
            print(f"[INFO] User {user_id} đã có {len(existing_embeddings)} hồ sơ cũ. Đang kiểm tra chéo...")
            
            old_vectors = [e.embedding for e in existing_embeddings]
            master_old_embedding = np.mean(old_vectors, axis=0) # Tạo 1 embedding "master" cũ
            
            # Chuẩn hóa cả hai trước khi so sánh
            avg_new_embedding = normalize_embedding(avg_new_embedding)
            master_old_embedding = normalize_embedding(master_old_embedding)
            
            cross_sim = cosine_similarity(avg_new_embedding, master_old_embedding)
            
            if cross_sim < PROFILE_MATCH_THRESHOLD:
                # LỖI: Ảnh mới không khớp với ảnh cũ
                return JSONResponse(
                    content={
                        "status": "fail",
                        "reason": f"Ảnh mới không khớp với hồ sơ cũ (độ giống: {cross_sim*100:.0f}%)",
                        "average_similarity": avg_self_sim,
                        "cross_similarity": float(cross_sim)
                    },
                    status_code=200, # Vẫn trả về 200 (theo pattern của bạn)
                )
            
            print(f"[INFO] Kiểm tra chéo thành công (Độ giống: {cross_sim*100:.0f}%)")
        
        else:
            # User chưa có embedding (đăng ký lần đầu) -> Bỏ qua kiểm tra 2
            print(f"[INFO] User {user_id} chưa có hồ sơ. Bỏ qua kiểm tra chéo.")

        # 4. THÀNH CÔNG (Tất cả kiểm tra đã qua)
        # Lưu các embedding mới vào CSDL
        for i, emb_vector in enumerate(new_embeddings):
            face_emb_data = FaceEmbeddingCreate(
                embedding=emb_vector.tolist(), 
                image_url=new_image_urls[i]
            )
            crud.create_face_embedding(
                session=session,
                face_embedding_in=face_emb_data,
                user_id=user_id
            )
        
        avg_embedding = avg_new_embedding.tolist()
        embeddings_list = [emb.tolist() for emb in new_embeddings]

        return JSONResponse(
            content={
                "status": "success",
                "username": user.full_name,
                "isConsistent": True,
                "average_similarity": avg_self_sim,
                "message": f"Cập nhật thành công {len(embeddings_list)} ảnh cho {user.full_name}",
                "embeddings": embeddings_list,
                "image_urls": new_image_urls
            },
            status_code=200,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process images: {str(e)}")