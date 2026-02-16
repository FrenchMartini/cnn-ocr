## CNN-based Document OCR Engine

This project implements a **production-grade CNN-based OCR pipeline** for real-world documents (invoices, handwritten notes, noisy scans, multilingual documents, mixed layouts) using **PyTorch**, **OpenCV**, and **FastAPI**.

### Features (Planned)

- **Preprocessing**: noise removal, deskew, binarization, contrast normalization.
- **Text Detection**: CNN-based detector (EAST-style segmentation head over ResNet/MobileNet backbone).
- **Text Recognition**: CNN + BiLSTM + CTC decoder for printed + handwritten text.
- **Multilingual**: shared character vocabulary (English + one Indic language).
- **Layout Understanding**: paragraphs, headings, lists, tables.
- **Table Detection & Structure Extraction**.
- **Diagram Detection**: flowcharts and labeled shapes.
- **Region Classification**: logos, signatures, stamps.
- **API**: FastAPI `POST /ocr` endpoint returning JSON + Markdown.

### Tech Stack

- Python
- PyTorch, torchvision
- OpenCV, NumPy
- FastAPI
- Albumentations

### Project Layout

The core Python package lives under `ocr/` and is organized by responsibility (models, preprocessing, detection, recognition, layout, tables, diagrams, classification, training, inference, api).

