from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import pytesseract
import io

# Initialize FastAPI app
app = FastAPI()
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Route to process image and extract text
@app.post("/extract_text/")
async def extract_text_from_image(file: UploadFile = File(...)):
    try:
        # Read the uploaded file into memory
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes))

        # Use PyTesseract to extract text from the image
        text = pytesseract.image_to_string(image)

        # Return the extracted text
        return JSONResponse(content={"extracted_text": text})

    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
