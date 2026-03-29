from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from deep_translator import GoogleTranslator
from PIL import Image
from ultralytics import YOLO
import insightface
import numpy as np
import cv2
import io
import os
from collections import Counter
from typing import Optional

app = FastAPI(title="AI Image Analyzer", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = YOLO("yolov8s-oiv7.pt")
translator = GoogleTranslator(source='en', target='uz')

face_app = insightface.app.FaceAnalysis(providers=['CPUExecutionProvider'])
face_app.prepare(ctx_id=0, det_size=(640, 640))

KNOWN_PERSONS = {
    "husan": {
        "ref_photo": "known_persons/husan.jpg",
        "name": "Husan Dadajonov",
        "born": "5 iyul 2005",
        "age": 19,
        "profession": "Frontend dasturchi",
        "from": "Sirdaryo viloyati",
        "country": "O'zbekiston",
    }
}

_ref_embeddings: dict = {}

def _load_ref_embeddings():
    for key, info in KNOWN_PERSONS.items():
        ref = info["ref_photo"]
        if not os.path.exists(ref):
            continue
        img = cv2.imread(ref)
        faces = face_app.get(img)
        if faces:
            _ref_embeddings[key] = faces[0].normed_embedding

_load_ref_embeddings()

_translation_cache: dict = {}


def translate(label: str) -> str:
    if label in _translation_cache:
        return _translation_cache[label]
    try:
        translated = translator.translate(label)
        _translation_cache[label] = translated
        return translated
    except Exception:
        return label


def check_known_person(image_bytes: bytes) -> Optional[dict]:
    if not _ref_embeddings:
        return None
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    faces = face_app.get(img)
    if not faces:
        return None
    for face in faces:
        emb = face.normed_embedding
        for key, ref_emb in _ref_embeddings.items():
            if float(np.dot(emb, ref_emb)) > 0.4:
                return KNOWN_PERSONS[key]
    return None


def generate_summary(detections: list) -> str:
    if not detections:
        return "Rasmda hech qanday obyekt aniqlanmadi."
    counts_uz = Counter(d["label"] for d in detections)
    items_uz = ", ".join(f"{count} ta {label}" for label, count in counts_uz.most_common())
    return f"Rasmda {items_uz} aniqlandi."


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Faqat rasm fayllari qabul qilinadi")

    contents = await file.read()

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Rasm fayli noto'g'ri")

    results = model(image, conf=0.25, iou=0.45)

    detections = []
    for result in results:
        for box in result.boxes:
            label_en = model.names[int(box.cls[0])]
            label_uz = translate(label_en)
            confidence = float(box.conf[0])
            bbox = box.xyxy[0].tolist()
            detections.append({
                "label": label_uz,
                "label_en": label_en,
                "confidence": round(confidence, 4),
                "bbox": [round(v, 2) for v in bbox],
            })

    detections.sort(key=lambda x: x["confidence"], reverse=True)

    summary = generate_summary(detections)
    count = len(detections)

    person = check_known_person(contents)
    if person:
        summary = (
            f"Bu {person['name']}. "
            f"{person['born']}da tug'ilgan, yoshi {person['age']}da. "
            f"{person['profession']}, "
            f"asli {person['from']}lik, {person['country']}."
        )

    return {
        "summary": summary,
        "detections": detections,
        "count": count,
        "message": f"{count} ta obyekt aniqlandi" if count else "Hech qanday obyekt aniqlanmadi",
    }
