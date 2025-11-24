# import torch
# import cv2
# import numpy as np
# from PIL import Image
# import io
# import insightface
# from insightface.app import FaceAnalysis
# from ultralytics import YOLO
# import os

# BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# print("Face Pipeline BASE_DIR:", BASE_DIR)

# # Đường dẫn model
# # YOLO_MODEL_PATH = "../models/face_detector/yolov8n-face.pt"
# YOLO_MODEL_PATH = os.path.join(BASE_DIR, "models", "face_detector", "yolov8n-face.pt")
# # ARCFACE_MODEL_PATH = "../models/face_extractor/buffalo_l"
# ARCFACE_MODEL_PATH = os.path.join(BASE_DIR, "models", "face_extractor", "buffalo_l")

# # Khởi tạo model toàn cục (chỉ load 1 lần khi server chạy)
# yolo_model = YOLO(YOLO_MODEL_PATH)
# # yolo_model = YOLO("yolov8n.pt")
# face_app = FaceAnalysis(name=ARCFACE_MODEL_PATH, providers=['CPUExecutionProvider'])
# face_app.prepare(ctx_id=0, det_size=(640, 640))

# def detect_and_extract_embedding(image_bytes: bytes):
#     """
#     Xử lý pipeline:
#     1️⃣ Phát hiện khuôn mặt bằng YOLOv8
#     2️⃣ Cắt & căn chỉnh khuôn mặt
#     3️⃣ Trích xuất đặc trưng bằng ArcFace
#     4️⃣ Trả về (embedding, số khuôn mặt)
#     """
#     # 1️⃣ Đọc ảnh từ bytes
#     image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
#     img_np = np.array(image)[:, :, ::-1]  # RGB → BGR cho OpenCV

#     # 2️⃣ Phát hiện khuôn mặt
#     results = yolo_model.predict(img_np, verbose=False)
#     boxes = results[0].boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]

#     if len(boxes) == 0:
#         return None, 0

#     embeddings = []

#     # Tạo thư mục lưu ảnh crop nếu chưa tồn tại
#     crop_dir = os.path.join(BASE_DIR, "images_cropped")
#     os.makedirs(crop_dir, exist_ok=True)

#     for idx, box in enumerate(boxes):
#         x1, y1, x2, y2 = map(int, box[:4])
#         # face_crop = img_np[y1:y2, x1:x2]
#         face_crop = img_np[y1:y2, x1:x2].copy()  # copy để tránh layout lỗi
#         cv2.rectangle(img_np, (x1, y1), (x2, y2), (0,255,0), 2)
        
#         # Lưu ảnh crop
#         crop_path = os.path.join(crop_dir, f"face_{idx+1}.jpg")
#         cv2.imwrite(crop_path, face_crop)
#         print(f"Saved cropped face to: {crop_path}")

#         # 3️⃣ Phát hiện lại landmarks + căn chỉnh với ArcFace
#         face = face_app.get(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
#         print(f"Face landmarks detected: {len(face)}")
#         if len(face) == 0:
#             continue

#         # 4️⃣ Lấy embedding đầu tiên
#         emb = face[0]['embedding'] if isinstance(face[0], dict) else face[0].embedding
#         embeddings.append(emb.tolist())

#     # Trả về embedding đầu tiên (nếu có nhiều, có thể mở rộng để lưu tất cả)
#     if len(embeddings) == 0:
#         return None, 0
    
#     print(f"Detected {len(embeddings)} faces.")
#     print(f"First embedding vector (truncated): {embeddings[0][:5]}...")

#     return embeddings[0], len(embeddings)
