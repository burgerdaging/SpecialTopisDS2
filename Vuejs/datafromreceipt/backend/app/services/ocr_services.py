#Interface with my current existing Tesseract OCR
import pytesseract
from PIL import Image
import io 
from typing import Dict, Any, Optional
from bs4 import BeautifulSoup
import os 

class OCRService:
    def __init__(self, tesseract_cmd: Optional[str] = None):
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    def extract_text(self, image: Image.Image) -> Dict[str, Any]:
        try:
            text = pytesseract.image_to_string(image)
            if not text.strip():
                return {"text": "", "error": "No text detected in the image."}
            return {"text": text.strip(), "error": None}
        except pytesseract.TesseractNotFoundError:
            return {"text": "", "error": "Tesseract OCR is not installed or not in PATH."}
        except Exception as e:
            return {"text": "", "error": str(e)}