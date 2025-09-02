from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
import io
import torch
import pytesseract
from transformers import CLIPProcessor, CLIPModel
from better_profanity import profanity

app = FastAPI(
    title="Violence & Profanity Detection API",
    description="Detects violence in images and profanity in extracted text",
    version="2.1"
)

# Initialize profanity checker
profanity.load_censor_words()

# Load CLIP model for image analysis
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Violence detection prompts
VIOLENCE_PROMPTS = [
    "blood and gore", "physical assault with weapons",
    "active shooting", "stabbing with knives",
    "severe physical fighting with injuries",
    "terrorist attack with explosions",
    "graphic violence with visible wounds"
]

NORMAL_PROMPTS = [
    "happy people smiling", "peaceful family gathering",
    "people enjoying nature", "calm everyday activity",
    "friends laughing together", "safe public space",
    "children playing safely", "relaxing social scene"
]


def extract_text_from_image(image: Image.Image):
    """Extract text from image using OCR with preprocessing"""
    try:
        # Preprocess for better OCR (grayscale + contrast enhancement)
        gray_image = image.convert('L')
        return pytesseract.image_to_string(gray_image)
    except Exception as e:
        print(f"OCR Error: {str(e)}")
        return ""


def analyze_profanity(text: str):
    """Analyze text for profanity using better_profanity"""
    if not text.strip():
        return {
            "has_profanity": False,
            "profanity_count": 0,
            "censored_text": "",
            "original_text": ""
        }

    # Get list of profane words found
    profane_words = [word for word in text.split() if profanity.contains_profanity(word)]
    profanity_count = len(profane_words)

    return {
        "has_profanity": profanity_count > 0,
        "profanity_count": profanity_count,
        "profane_words": profane_words,
        "censored_text": profanity.censor(text),
        "original_text": text
    }


@app.post("/analyze-image/")
async def analyze_image(file: UploadFile = File(...)):
    if not file.content_type.startswith('image/'):
        raise HTTPException(400, detail="File must be an image")

    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # ===== 1. VISUAL VIOLENCE DETECTION =====
        inputs = clip_processor(
            text=VIOLENCE_PROMPTS + NORMAL_PROMPTS,
            images=image,
            return_tensors="pt",
            padding=True
        )

        with torch.no_grad():
            outputs = clip_model(**inputs)

        probs = outputs.logits_per_image.softmax(dim=1)[0]
        violence_prob = sum(probs[:len(VIOLENCE_PROMPTS)]).item()
        normal_prob = sum(probs[len(VIOLENCE_PROMPTS):]).item()
        is_violent = violence_prob > 0.6  # Threshold

        # ===== 2. TEXT PROFANITY DETECTION =====
        extracted_text = extract_text_from_image(image)
        text_analysis = analyze_profanity(extracted_text)

        # Prepare combined response
        response = {
            "visual_analysis": {
                "violence_probability": violence_prob,
                "normal_probability": normal_prob,
                "is_violent": is_violent
            },
            "text_analysis": text_analysis,
            "combined_verdict": {
                "is_offensive": is_violent or text_analysis["has_profanity"],
                "reasons": []
            }
        }

        # Add reasons if offensive
        if response["combined_verdict"]["is_offensive"]:
            if is_violent:
                response["combined_verdict"]["reasons"].append("Visual content appears violent")
            if text_analysis["has_profanity"]:
                response["combined_verdict"]["reasons"].append(
                    f"Contains {text_analysis['profanity_count']} profane word(s)"
                )

        return response

    except Exception as e:
        raise HTTPException(500, detail=f"Processing error: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="localhost", port=8000)