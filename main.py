from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import io
import os
import numpy as np

app = FastAPI(title="NEURA AI - Brain Tumor Detection Core")

# 1. DYNAMIC PATH CONFIGURATION
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BINARY_MODEL_PATH = os.path.join(BASE_DIR, "models", "tumor_model.pth")
DETAILED_MODEL_PATH = os.path.join(BASE_DIR, "models", "best_brain_mri_model.pth")  # 4-class Masoud model

# 2. CORS SETUP
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. DEVICE SETUP
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🧠 Running on: {device}")

# 4. IMAGE PREPROCESSING (MATCH TRAINING: 224 + IMAGENET MEAN/STD)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 5. MRI VALIDATION FILTER
def is_valid_brain_mri(image_bytes: bytes) -> bool:
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert('L')
        img_np = np.array(img)
        mean_val = np.mean(img_np)
        std_val = np.std(img_np)
        if mean_val > 160 or mean_val < 10:
            return False
        if std_val < 20:
            return False
        return True
    except:
        return False

# 6. BINARY MODEL (Tumor vs No Tumor)
binary_model = models.resnet18(pretrained=False)
num_ftrs_binary = binary_model.fc.in_features
binary_model.fc = nn.Linear(num_ftrs_binary, 2)

if os.path.exists(BINARY_MODEL_PATH):
    try:
        binary_model.load_state_dict(torch.load(BINARY_MODEL_PATH, map_location=device))
        binary_model.to(device)
        binary_model.eval()
        print(f"✅ BINARY CORE LOADED: {BINARY_MODEL_PATH}")
    except Exception as e:
        print(f"❌ BINARY MODEL LOAD FAILED: {e}")
        raise
else:
    print(f"❌ BINARY MODEL NOT FOUND: {BINARY_MODEL_PATH}")
    raise FileNotFoundError("Binary model missing")

# 7. DETAILED 4-CLASS MODEL (MATCH TRAINED ARCH: DROPOUT + LINEAR)
detailed_model = models.densenet121(
    pretrained=False
)

num_ftrs_detailed = detailed_model.classifier.in_features

detailed_model.classifier = nn.Sequential(

    nn.Dropout(0.4),

    nn.Linear(num_ftrs_detailed, 4)
)
if os.path.exists(DETAILED_MODEL_PATH):
    try:
        state_dict = torch.load(DETAILED_MODEL_PATH, map_location=device)
        # strict=True: require exact key match (since arch matches training)
        detailed_model.load_state_dict(state_dict)
        detailed_model.to(device)
        detailed_model.eval()
        print(f"✅ DETAILED 4-CLASS CORE ACTIVATED: {DETAILED_MODEL_PATH}")
    except Exception as e:
        print(f"⚠️ DETAILED MODEL LOAD WARNING: {e} (Detailed report will be unavailable)")
        detailed_model = None
else:
    print(f"⚠️ DETAILED MODEL NOT FOUND: {DETAILED_MODEL_PATH} (Detailed report disabled)")
    detailed_model = None

# Class names - index order MUST match training: ['glioma', 'meningioma', 'notumor', 'pituitary']
CLASS_NAMES_4 = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]

# 8. ENDPOINTS

@app.get("/")
def health_check():
    return {
        "status": "NEURA AI Core Online 🧠",
        "binary_model": "Loaded",
        "detailed_model": "Loaded" if detailed_model else "Unavailable",
        "device": str(device)
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Invalid file type: JPEG/PNG only")

    try:
        content = await file.read()

        if not is_valid_brain_mri(content):
            raise HTTPException(status_code=400, detail="INVALID_SCAN: Image does not resemble a brain MRI")

        image = Image.open(io.BytesIO(content)).convert("RGB")
        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = binary_model(input_tensor)
            probabilities = F.softmax(outputs[0], dim=0)
            confidence, predicted = torch.max(probabilities, 0)

        classes = ["No Tumor Detected", "Tumor Detected"]
        result = classes[predicted.item()]

        response = {
            "result": result,
            "confidence": round(confidence.item() * 100, 2),
            "metrics": {
                "no_tumor_prob": round(probabilities[0].item() * 100, 2),
                "tumor_prob": round(probabilities[1].item() * 100, 2)
            }
        }

        print(f"🧬 BINARY PREDICTION: {result} ({response['confidence']}%)")
        return response

    except HTTPException:
        raise
    except Exception as e:
        print(f"🔥 BINARY PREDICTION ERROR: {str(e)}")
        raise HTTPException(status_code=500, detail="Analysis failed")

@app.post("/predict-detailed")
async def predict_detailed(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Invalid file type: JPEG/PNG only")

    if detailed_model is None:
        raise HTTPException(status_code=503, detail="Detailed 4-class model not available")

    try:
        content = await file.read()

        if not is_valid_brain_mri(content):
            raise HTTPException(status_code=400, detail="INVALID_SCAN: Image does not resemble a brain MRI")

        image = Image.open(io.BytesIO(content)).convert("RGB")
        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = detailed_model(input_tensor)
            probabilities = F.softmax(outputs[0], dim=0)
            confidence, predicted_idx = torch.max(probabilities, 0)

        predicted_class = CLASS_NAMES_4[predicted_idx.item()]

        probs_dict = {
            name: round(float(probabilities[i].item()) * 100, 2)
            for i, name in enumerate(CLASS_NAMES_4)
        }

        response = {
            "prediction": predicted_class,
            "confidence": round(float(confidence.item()) * 100, 2),
            "probabilities": probs_dict
        }

        print(f"🧠 DETAILED 4-CLASS PREDICTION: {predicted_class} ({response['confidence']}%)")
        return response

    except HTTPException:
        raise
    except Exception as e:
        print(f"🔥 DETAILED PREDICTION ERROR: {str(e)}")
        raise HTTPException(status_code=500, detail="Detailed analysis failed")

# 9. RUN SERVER
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
