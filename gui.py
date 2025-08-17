import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # Fix lỗi torch.classes với streamlit
import nest_asyncio
nest_asyncio.apply()
import streamlit as st
import cv2
import torch
from PIL import Image, ImageFont, ImageDraw
import numpy as np
from torchvision import models, transforms
from ultralytics import YOLO
import joblib
import time

st.set_page_config(page_title="Weapon Risk Detector", layout="wide")

weapon_labels = ['Axe', 'Bat', 'Bow', 'Chain link', 'Gernade', 'Hammer',
                 'HandGun', 'Knife', 'Knuckles', 'Linggis', 'Pipes',
                 'Rifle', 'Sisor', 'Sword']

cluster_to_risk = {
    0: "Đặc biệt nguy hiểm",
    1: "Nguy hiểm thấp",
    2: "Nguy hiểm trung bình",
    3: "Nguy hiểm cao"
}


def transform_image(img_pil):
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    return tf(img_pil).unsqueeze(0)

def annotate_with_unicode(image_bgr, x1, y1, label, color, font_path="arial.ttf"):
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype(font_path, 20)
    except:
        font = ImageFont.load_default()
    draw.text((x1, y1 - 25), label, font=font, fill=color[::-1])
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

@st.cache_resource
def load_models():
    yolo = YOLO("C:/Users/trant/Desktop/Python/TGMT_FINAL/TGMT_FINAL/ModelYoLo.pt")

    resnet = models.resnet50(weights=None)
    resnet.fc = torch.nn.Sequential(
        torch.nn.Dropout(0.3),
        torch.nn.Linear(2048, 512),
        torch.nn.ReLU(),
        torch.nn.Linear(512, 14),
        torch.nn.Softmax(dim=1)
    )
    resnet.load_state_dict(torch.load("C:/Users/trant/Desktop/Python/TGMT_FINAL/TGMT_FINAL/ModelResnet50.pth", map_location='cpu'))
    resnet.eval()

    extractor = torch.nn.Sequential(*list(resnet.children())[:-1])
    extractor.eval()

    kmeans = joblib.load("C:/Users/trant/Desktop/Python/TGMT_FINAL/TGMT_FINAL/kmeans_weapon_risk_model.joblib")

    return yolo, resnet, extractor, kmeans

def get_prediction(yolo, resnet, extractor, kmeans, image_bgr, return_details=False):
    results = yolo(image_bgr)[0]
    annotated = image_bgr.copy()
    predictions = []

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        crop = image_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        img_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        img_tensor = transform_image(img_pil)
        with torch.no_grad():
            pred = resnet(img_tensor)[0]
        label_idx = torch.argmax(pred).item()
        label = weapon_labels[label_idx]

        with torch.no_grad():
            feat = extractor(img_tensor).squeeze().numpy()
        cluster_id = kmeans.predict([feat])[0]
        risk = cluster_to_risk.get(cluster_id, "Không xác định")

        color = (0, 255, 0) if "thấp" in risk else (0, 165, 255) if "trung" in risk else (0, 0, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text = f"{label} - {risk}"
        annotated = annotate_with_unicode(annotated, x1, y1, text, color)
        predictions.append((label, risk))

    return (annotated, predictions) if return_details else annotated

st.title("🔫 Hệ thống nhận diện & phân loại độ nguy hiểm vũ khí")
mode = st.sidebar.radio("Chọn chế độ", ["📷 Ảnh tĩnh", "📹 Real-time Camera"])

yolo, resnet, extractor, kmeans = load_models()

if mode == "📷 Ảnh tĩnh":
    uploaded = st.file_uploader("📄 Tải lên ảnh", type=["jpg", "jpeg", "png"])
    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        image_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        annotated_img, predictions = get_prediction(yolo, resnet, extractor, kmeans, image_bgr, return_details=True)

        st.image(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB), caption="🖼️ Kết quả", use_container_width=True)

        if predictions:
            st.subheader("🔍 Kết quả chi tiết:")
            for i, (label, risk) in enumerate(predictions, 1):
                st.write(f"{i}. **{label}** → 🚨 {risk}")
        else:
            st.warning("⚠️ Không phát hiện vũ khí nào!")

elif mode == "📹 Real-time Camera":
    col1, col2 = st.columns([1, 1])
    start = col1.button("▶️ Bắt đầu")
    stop = col2.button("⛔ Dừng")
    run = start and not stop

    stframe = st.empty()

    if run:
        cam = cv2.VideoCapture(0)
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        prev_time = 0

        while cam.isOpened():
            ret, frame = cam.read()
            if not ret:
                st.error("Không mở được camera.")
                break

            curr_time = time.time()
            if curr_time - prev_time < 1/15:
                continue
            prev_time = curr_time

            annotated = get_prediction(yolo, resnet, extractor, kmeans, frame)
            stframe.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

        cam.release()
