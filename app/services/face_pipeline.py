# import torch
# import cv2
# import numpy as np
# from PIL import Image
# import io
# import insightface
# from insightface.app import FaceAnalysis
# from ultralytics import YOLO
# import os
# from typing import List, Tuple, Optional

# BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# print("Face Pipeline BASE_DIR:", BASE_DIR)

# # Đường dẫn model
# YOLO_MODEL_PATH = os.path.join(BASE_DIR, "models", "face_detector", "yolov8n-face.pt")
# ARCFACE_MODEL_PATH = os.path.join(BASE_DIR, "models", "face_extractor", "buffalo_l")

# # Khởi tạo model toàn cục
# yolo_model = YOLO(YOLO_MODEL_PATH)
# face_app = FaceAnalysis(
#     name=ARCFACE_MODEL_PATH,
#     providers=['CPUExecutionProvider'],
#     allowed_modules=['detection', 'landmark_2d_106', 'genderage']  # tối ưu RAM
# )
# face_app.prepare(ctx_id=0, det_size=(640, 640))

# # Cấu hình
# MAX_FACES = 5
# MIN_FACE_SIZE = 50  # pixel
# INPUT_SIZE = (640, 640)  # resize để YOLO nhanh hơn
# SAVE_CROP = False  # bật khi debug

# crop_dir = os.path.join(BASE_DIR, "images_cropped")
# if SAVE_CROP:
#     os.makedirs(crop_dir, exist_ok=True)


# def preprocess_image(img_np: np.ndarray) -> np.ndarray:
#     """Resize + pad để giữ tỷ lệ, tăng tốc YOLO"""
#     h, w = img_np.shape[:2]
#     r = min(INPUT_SIZE[0] / w, INPUT_SIZE[1] / h)
#     new_w, new_h = int(w * r), int(h * r)
#     resized = cv2.resize(img_np, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
#     # Pad to square
#     pad_w = INPUT_SIZE[0] - new_w
#     pad_h = INPUT_SIZE[1] - new_h
#     top, bottom = pad_h // 2, pad_h - pad_h // 2
#     left, right = pad_w // 2, pad_w - pad_w // 2
#     padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
#     return padded, (r, left, top)


# def postprocess_boxes(boxes: np.ndarray, scale_info) -> np.ndarray:
#     """Chuyển boxes về tọa độ gốc"""
#     r, left, top = scale_info
#     boxes = boxes.copy()
#     boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / r
#     boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / r
#     return boxes.astype(int)


# def detect_and_extract_embedding(image_bytes: bytes) -> Tuple[Optional[List[List[float]]], int]:
#     """
#     Pipeline hoàn chỉnh:
#     - Resize ảnh đầu vào
#     - YOLO detect → boxes
#     - InsightFace align + extract embedding
#     - Trả về: [list embedding], số khuôn mặt
#     """
#     try:
#         # 1. Đọc ảnh
#         image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
#         img_np = np.array(image)[:, :, ::-1].copy()  # RGB → BGR

#         if img_np.size == 0:
#             return None, 0

#         # 2. Preprocess: resize + pad
#         img_processed, scale_info = preprocess_image(img_np)

#         # 3. YOLO detect
#         results = yolo_model.predict(
#             img_processed,
#             conf=0.25,
#             iou=0.45,
#             imgsz=640,
#             verbose=False,
#             max_det=MAX_FACES
#         )
#         boxes = results[0].boxes.xyxy.cpu().numpy()
#         if len(boxes) == 0:
#             return None, 0

#         # 4. Postprocess boxes về ảnh gốc
#         orig_boxes = postprocess_boxes(boxes, scale_info)

#         embeddings = []
#         valid_faces = 0

#         for idx, (x1, y1, x2, y2) in enumerate(orig_boxes):
#             if x2 - x1 < MIN_FACE_SIZE or y2 - y1 < MIN_FACE_SIZE:
#                 continue

#             # Crop từ ảnh gốc
#             face_crop = img_np[y1:y2, x1:x2]
#             if face_crop.size == 0:
#                 continue

#             # InsightFace xử lý
#             face_crop_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
#             faces = face_app.get(face_crop_rgb)

#             if len(faces) == 0:
#                 continue

#             # Lấy embedding
#             emb = faces[0].embedding
#             embeddings.append(emb.tolist())
#             valid_faces += 1

#             # Lưu ảnh crop (chỉ khi debug)
#             if SAVE_CROP:
#                 crop_path = os.path.join(crop_dir, f"face_{idx+1}.jpg")
#                 cv2.imwrite(crop_path, face_crop)
#                 print(f"[DEBUG] Saved: {crop_path}")

#             if valid_faces >= MAX_FACES:
#                 break

#         print(f"Extracted {valid_faces} valid face embeddings.")
#         return embeddings if embeddings else None, valid_faces

#     except Exception as e:
#         print(f"Error in pipeline: {e}")
#         import traceback
#         traceback.print_exc()
#         return None, 0


# import os
# import io
# import cv2
# import numpy as np
# from PIL import Image
# from typing import List, Tuple, Optional
# from insightface.app import FaceAnalysis

# # ---------------------------
# # CONFIG
# # ---------------------------
# BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# ARCFACE_MODEL_PATH = os.path.join(BASE_DIR, "models", "face_extractor", "buffalo_l")

# # ---------------------------
# # INIT MODEL
# # ---------------------------
# print("[INFO] Initializing InsightFace (ArcFace)...")

# face_app = FaceAnalysis(
#     name=ARCFACE_MODEL_PATH,
#     providers=['CPUExecutionProvider'],
#     allowed_modules=['detection', 'landmark_2d_106', 'recognition']  # chỉ load module cần thiết
# )
# face_app.prepare(ctx_id=0, det_size=(640, 640))

# arcface_rec_model = face_app.models.get("recognition", None)
# if arcface_rec_model is None:
#     raise RuntimeError("ArcFace recognition model failed to load!")

# print("[INFO] ArcFace model loaded successfully.")

# # ---------------------------
# # CONFIG PARAMS
# # ---------------------------
# MAX_FACES = 5
# MIN_FACE_SIZE = 40
# SAVE_DEBUG_CROP = False
# CROP_DIR = os.path.join(BASE_DIR, "images_cropped")
# print(f"Face Crop Directory: {CROP_DIR}")
# if SAVE_DEBUG_CROP:
#     os.makedirs(CROP_DIR, exist_ok=True)

# # ---------------------------
# # UTILS
# # ---------------------------
# def preprocess_image(image_bytes: bytes) -> np.ndarray:
#     """Chuyển bytes -> numpy (BGR)."""
#     image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
#     return np.array(image)[:, :, ::-1].copy()


# def normalize_embedding(emb: np.ndarray) -> np.ndarray:
#     """Chuẩn hóa vector embedding."""
#     return emb / np.linalg.norm(emb)


# # ---------------------------
# # MAIN PIPELINE
# # ---------------------------
# def detect_and_extract_embeddings(image_bytes: bytes) -> Tuple[Optional[List[np.ndarray]], int]:
#     """
#     Pipeline:
#     1️⃣ Phát hiện khuôn mặt bằng InsightFace
#     2️⃣ Align khuôn mặt (InsightFace tự thực hiện)
#     3️⃣ Trích xuất embedding ArcFace
#     """
#     try:
#         img_bgr = preprocess_image(image_bytes)
#         if img_bgr is None or img_bgr.size == 0:
#             print("[ERROR] Invalid image input.")
#             return None, 0

#         # 1️⃣ Detect và extract cùng lúc
#         faces = face_app.get(img_bgr)
#         if len(faces) == 0:
#             print("[WARN] No face detected by InsightFace.")
#             return None, 0

#         embeddings = []
#         valid_faces = 0

#         print(f"[DEBUG] InsightFace detected {len(faces)} face(s).")

#         for idx, face in enumerate(faces):
#             bbox = face.bbox.astype(int)
#             x1, y1, x2, y2 = bbox
#             w, h = x2 - x1, y2 - y1
#             if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
#                 continue

#             emb = normalize_embedding(face.embedding)
#             embeddings.append(emb)
#             valid_faces += 1

#             if SAVE_DEBUG_CROP:
#                 face_crop = img_bgr[y1:y2, x1:x2]
#                 crop_path = os.path.join(CROP_DIR, f"face_{idx+1}.jpg")
#                 cv2.imwrite(crop_path, face_crop)

#             if valid_faces >= MAX_FACES:
#                 break

#         print(f"[INFO] Extracted {valid_faces} face embedding(s).")
#         return embeddings if embeddings else None, valid_faces

#     except Exception as e:
#         print(f"[ERROR] Face pipeline failed: {e}")
#         import traceback
#         traceback.print_exc()
#         return None, 0


# # ---------------------------
# # FACE MATCH FUNCTION
# # ---------------------------
# def compare_faces(emb1: np.ndarray, emb2: np.ndarray, threshold: float = 0.5) -> Tuple[float, bool]:
#     """So khớp hai embedding bằng cosine similarity."""
#     emb1 = normalize_embedding(emb1)
#     emb2 = normalize_embedding(emb2)
#     sim = np.dot(emb1, emb2)
#     return sim, sim >= threshold



import os
import io
import cv2
import numpy as np
from PIL import Image
from typing import List, Tuple, Optional
from datetime import datetime
from insightface.app import FaceAnalysis

# ---------------------------
# CONFIG
# ---------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCFACE_MODEL_PATH = os.path.join(BASE_DIR, "models", "face_extractor", "buffalo_l")

IMAGES_INPUT_DIR = os.path.join(BASE_DIR, "images_input")
IMAGES_CROPPED_DIR = os.path.join(BASE_DIR, "images_cropped")

os.makedirs(IMAGES_INPUT_DIR, exist_ok=True)
os.makedirs(IMAGES_CROPPED_DIR, exist_ok=True)

# ---------------------------
# INIT MODEL
# ---------------------------
print("[INFO] Initializing InsightFace (ArcFace)...")

face_app = FaceAnalysis(
    name=ARCFACE_MODEL_PATH,
    providers=['CPUExecutionProvider'],
    allowed_modules=['detection', 'landmark_2d_106', 'recognition']
)
face_app.prepare(ctx_id=0, det_size=(640, 640))

if face_app.models.get("recognition", None) is None:
    raise RuntimeError("ArcFace recognition model failed to load!")

print("[INFO] ArcFace model loaded successfully.")

# ---------------------------
# CONFIG PARAMS
# ---------------------------
MAX_FACES = 5
MIN_FACE_SIZE = 40


# ---------------------------
# UTILS
# ---------------------------
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Chuyển bytes -> numpy (BGR)."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return np.array(image)[:, :, ::-1].copy()


def normalize_embedding(emb: np.ndarray) -> np.ndarray:
    """Chuẩn hóa vector embedding."""
    return emb / np.linalg.norm(emb)


# ---------------------------
# MAIN PIPELINE
# ---------------------------
# def detect_and_extract_embeddings(
#     image_bytes: bytes,
#     username: str | None = "guest",
#     timestamp: str | None = None,           # ← THÊM
#     input_filename: str | None = None      # ← THÊM
# ) -> Tuple[Optional[List[np.ndarray]], int]:
#     """
#     Pipeline:
#     1️⃣ Lưu ảnh gốc vào images_input/<username>/
#     2️⃣ Detect & align khuôn mặt bằng InsightFace
#     3️⃣ Lưu ảnh khuôn mặt đã crop vào images_cropped/<username>/
#     4️⃣ Trả về danh sách embedding
#     """
#     try:
#         img_bgr = preprocess_image(image_bytes)
#         if img_bgr is None or img_bgr.size == 0:
#             print("[ERROR] Invalid image input.")
#             return None, 0

#         # Tạo thư mục người dùng
#         user_input_dir = os.path.join(IMAGES_INPUT_DIR, username)
#         user_crop_dir = os.path.join(IMAGES_CROPPED_DIR, username)
#         os.makedirs(user_input_dir, exist_ok=True)
#         os.makedirs(user_crop_dir, exist_ok=True)

#         # Lưu ảnh gốc vào thư mục input
#         # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#         # input_filename = f"{username}_{timestamp}.jpg"
#         if timestamp is None:
#             timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#         if input_filename is None:
#             input_filename = f"{username}_{timestamp}.jpg"
            
#         input_path = os.path.join(user_input_dir, input_filename)
#         cv2.imwrite(input_path, img_bgr)
#         print(f"[INFO] Saved input image → {input_path}")

#         # Detect khuôn mặt
#         faces = face_app.get(img_bgr)
#         if len(faces) == 0:
#             print("[WARN] No face detected by InsightFace.")
#             return None, 0

#         embeddings = []
#         valid_faces = 0

#         print(f"[DEBUG] InsightFace detected {len(faces)} face(s).")

#         for idx, face in enumerate(faces):
#             bbox = face.bbox.astype(int)
#             x1, y1, x2, y2 = bbox
#             w, h = x2 - x1, y2 - y1
#             if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
#                 continue

#             # Lưu khuôn mặt đã crop
#             face_crop = img_bgr[y1:y2, x1:x2]
#             crop_filename = f"face_{timestamp}_{idx+1}.jpg"
#             crop_path = os.path.join(user_crop_dir, crop_filename)
#             cv2.imwrite(crop_path, face_crop)
#             print(f"[INFO] Saved cropped face → {crop_path}")

#             emb = normalize_embedding(face.embedding)
#             embeddings.append(emb)
#             valid_faces += 1

#             if valid_faces >= MAX_FACES:
#                 break

#         print(f"[INFO] Extracted {valid_faces} face embedding(s).")
#         return embeddings if embeddings else None, valid_faces

#     except Exception as e:
#         print(f"[ERROR] Face pipeline failed: {e}")
#         import traceback
#         traceback.print_exc()
#         return None, 0


def  detect_and_extract_embeddings(
    image_bytes: bytes,
    username: str | None = "guest",
    timestamp: str | None = None,           # ← THÊM
    input_filename: str | None = None      # ← THÊM
) -> Tuple[Optional[List[np.ndarray]], int, Optional[List[str]], Optional[List[np.ndarray]]]:
    try:
        img_bgr = preprocess_image(image_bytes)
        if img_bgr is None or img_bgr.size == 0:
            print("[ERROR] Invalid image input.")
            return None, 0, None, None

        img_h, img_w = img_bgr.shape[:2]

        # Tạo thư mục người dùng
        user_input_dir = os.path.join(IMAGES_INPUT_DIR, username)
        user_crop_dir = os.path.join(IMAGES_CROPPED_DIR, username)
        os.makedirs(user_input_dir, exist_ok=True)
        os.makedirs(user_crop_dir, exist_ok=True)

        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if input_filename is None:
            input_filename = f"{username}_{timestamp}.jpg"
            
        input_path = os.path.join(user_input_dir, input_filename)
        cv2.imwrite(input_path, img_bgr)
        print(f"[INFO] Saved input image → {input_path}")

        # Detect khuôn mặt
        faces = face_app.get(img_bgr)
        if len(faces) == 0:
            print("[WARN] No face detected by InsightFace.")
            return None, 0

        embeddings = []
        cropped_paths = [] # <--- SỬA 3: Thêm list cho paths
        bboxes_list = []
        valid_faces = 0

        print(f"[DEBUG] InsightFace detected {len(faces)} face(s).")

        for idx, face in enumerate(faces):
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = bbox
            
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(img_w, x2)
            y2 = min(img_h, y2)
            # Nếu sau khi clip, box bị rỗng (ví dụ: x1=x2), thì bỏ qua
            if x1 >= x2 or y1 >= y2:
                print(f"[WARN] Skipping invalid/out-of-bounds face box: {idx}")
                continue
            
            w, h = x2 - x1, y2 - y1
            if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
                continue

            # Lưu khuôn mặt đã crop
            face_crop = img_bgr[y1:y2, x1:x2]
            crop_filename = f"face_{timestamp}_{idx+1}.jpg"
            crop_path = os.path.join(user_crop_dir, crop_filename)
            cv2.imwrite(crop_path, face_crop)
            print(f"[INFO] Saved cropped face → {crop_path}")

            emb = normalize_embedding(face.embedding)
            embeddings.append(emb)
            cropped_paths.append(crop_path)              # <--- SỬA 6: Lưu path
            bboxes_list.append(np.array([x1, y1, x2, y2]))    # <--- SỬA 7: Lưu bbox
            
            valid_faces += 1

            if valid_faces >= MAX_FACES:
                break

        print(f"[INFO] Extracted {valid_faces} face embedding(s).")
        return (
            embeddings if embeddings else None, 
            valid_faces, 
            cropped_paths if cropped_paths else None, 
            bboxes_list if bboxes_list else None
        )
        
    except Exception as e:
        print(f"[ERROR] Face pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return None, 0


# ---------------------------
# FACE MATCH FUNCTION
# ---------------------------
def compare_faces(emb1: np.ndarray, emb2: np.ndarray, threshold: float = 0.5) -> Tuple[float, bool]:
    """So khớp hai embedding bằng cosine similarity."""
    emb1 = normalize_embedding(emb1)
    emb2 = normalize_embedding(emb2)
    sim = np.dot(emb1, emb2)
    return sim, sim >= threshold
