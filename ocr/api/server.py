from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pdf2image import convert_from_bytes

from ocr.inference import OCRPipeline
from ocr.preprocessing import read_image_from_bytes


app = FastAPI(title="CNN-based OCR Engine", version="0.1.0")

# Global pipeline instance
pipeline = OCRPipeline()


def _run_ocr_on_pdf(data: bytes) -> Dict[str, Any]:
    pages = convert_from_bytes(data)
    all_pages: List[Dict[str, Any]] = []
    markdown_pages: List[str] = []

    for idx, page in enumerate(pages):
        img = np.array(page)  # RGB
        import cv2

        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        result = pipeline.run(img_bgr)
        # Adjust page_index
        page_dict = result["pages"][0]
        page_dict["page_index"] = idx
        all_pages.append(page_dict)
        markdown_pages.append(f"<!-- Page {idx} -->\n" + result["markdown"])

    return {
        "pages": all_pages,
        "markdown": "\n\n".join(markdown_pages),
    }


def _run_ocr_on_image(data: bytes) -> Dict[str, Any]:
    import cv2

    img_bgr = read_image_from_bytes(data)
    return pipeline.run(img_bgr)


@app.post("/ocr")
async def ocr_endpoint(file: UploadFile = File(...)) -> JSONResponse:
    """
    Run end-to-end OCR on an uploaded image or PDF.

    Returns JSON with:
    - pages -> words, lines, blocks, tables, diagrams, regions
    - markdown -> Markdown rendering of the document
    """
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")

    filename = (file.filename or "").lower()
    content_type = (file.content_type or "").lower()

    try:
        if filename.endswith(".pdf") or "pdf" in content_type:
            result = _run_ocr_on_pdf(data)
        else:
            result = _run_ocr_on_image(data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR failed: {e}") from e

    return JSONResponse(content=result)


__all__ = ["app"]

