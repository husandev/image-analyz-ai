# AI Microservice — Rules (Python/FastAPI)

## Role
Node.js dan rasm qabul qiladi → YOLOv8 bilan obyekt aniqlaydi → yuz taniydi → O'zbekchaga tarjima qilib qaytaradi.

## Stack
FastAPI, Uvicorn, Ultralytics YOLOv8, InsightFace, deep-translator

## File Structure
```
main.py                   # FastAPI app — /health + /analyze
requirements.txt          # Python dependencies
venv/                     # Virtual environment (git ga kirmaydi)
yolov8s-oiv7.pt           # YOLOv8 small, Open Images V7 (600+ class)
known_persons/
└── husan.jpg             # Husan Dadajonov reference foto (yuz tanish uchun)
```

## Models
| Model | Fayl | Maqsad |
|-------|------|--------|
| YOLOv8s-oiv7 | `yolov8s-oiv7.pt` | 600+ class object detection |
| InsightFace buffalo_l | `~/.insightface/models/` | Yuz embedding + tanish |

> `yolov8n-oiv7.pt` (eski) o'chirildi → `yolov8s-oiv7.pt` ishlatilmoqda (aniqroq)

## API

### `GET /health`
```json
{"status": "ok"}
```

### `POST /analyze`
- **Field:** `file` (multipart/form-data)
- **Returns:**
```json
{
  "summary": "Rasmda 1 ta odam aniqlandi.",
  "detections": [
    {"label": "Odam", "label_en": "Person", "confidence": 0.92, "bbox": [x1, y1, x2, y2]}
  ],
  "count": 1,
  "message": "1 ta obyekt aniqlandi"
}
```

## Yuz Tanish (InsightFace)
- `face_app` — startup da yuklanadi, `buffalo_l` modeli ishlatiladi
- `_ref_embeddings` — startup da `known_persons/` papkasidan yuklanadi
- `check_known_person()` — cosine similarity > 0.4 bo'lsa match
- Yangi odam qo'shish: `known_persons/ism.jpg` qo'shib, `KNOWN_PERSONS` dict ga yoziladi

## KNOWN_PERSONS format
```python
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
```

## Tarjima
- `deep-translator` `GoogleTranslator` — inglizcha label → O'zbekcha
- `_translation_cache` — session davomida takroriy tarjimani oldini oladi
- YOLO detections asosida summary — Ollama/moondream o'chirilgan (sifatsiz edi)

## Critical Rules
- Python 3.9 — `dict | None` ISHLAMAYDI → `Optional[dict]` ishlatiladi
- Field nomi: `file` — Node.js tomonidan shu nom bilan yuboriladi
- Har doim `venv/bin/uvicorn` va `venv/bin/python` ishlatiladi, system Python emas
- Model startup da bir marta yuklanadi (har request da emas)
- Port 8000 — o'zgartirilmasin

## Start
```bash
# Development
venv/bin/uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# Production / manual
venv/bin/uvicorn main:app --host 0.0.0.0 --port 8000

# Port band bo'lsa
lsof -ti:8000 | xargs kill -9
```

## Dependencies (requirements.txt)
```
fastapi
uvicorn[standard]
python-multipart
ultralytics==8.4.31
Pillow
deep-translator
insightface
onnxruntime
opencv-python
numpy
```

## Ollama (hozircha o'chirilgan)
- `llama3.2:3b` va `moondream` o'rnatilgan, lekin hozir ishlatilmaydi
- Kelajakda `llava-phi3` (2.9GB) qo'shilishi rejalashtirilgan — yaxshiroq tavsif uchun
