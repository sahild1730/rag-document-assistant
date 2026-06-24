"""
pdf_loader.py
-------------
Handles loading and extracting text from PDF documents using PyMuPDF (fitz).
Returns structured page-level data including text, page number, and source filename.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


class PDFLoader:
    """Loads one or more PDF files and extracts text on a per-page basis."""

    def __init__(self, upload_dir: str = "data/uploaded_docs"):
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Load a single PDF and return a list of page dicts.

        Each dict contains:
            - text       : extracted page text
            - page       : 1-based page number
            - source     : original filename (stem)
            - file_path  : absolute path to the file
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        pages: List[Dict[str, Any]] = []
        try:
            doc = fitz.open(str(path))
            for page_num, page in enumerate(doc, start=1):
                text = page.get_text("text").strip()
                if text:  # skip blank pages
                    pages.append(
                        {
                            "text": text,
                            "page": page_num,
                            "source": path.stem,
                            "file_path": str(path),
                        }
                    )
            doc.close()
            logger.info("Loaded %d pages from '%s'", len(pages), path.name)
        except Exception as exc:
            logger.error("Failed to load '%s': %s", file_path, exc)
            raise

        return pages

    def load_multiple_pdfs(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """
        Load multiple PDFs and return a combined list of page dicts.
        Files that fail to load are skipped with a warning.
        """
        all_pages: List[Dict[str, Any]] = []
        for fp in file_paths:
            try:
                all_pages.extend(self.load_pdf(fp))
            except Exception as exc:
                logger.warning("Skipping '%s': %s", fp, exc)
        return all_pages

    def save_uploaded_file(self, uploaded_file) -> str:
        """
        Save a Streamlit UploadedFile object to disk and return its path.
        """
        dest = self.upload_dir / uploaded_file.name
        with open(dest, "wb") as f:
            f.write(uploaded_file.getbuffer())
        logger.info("Saved uploaded file to '%s'", dest)
        return str(dest)

    @staticmethod
    def get_page_count(file_path: str) -> int:
        """Return the total number of pages in a PDF."""
        doc = fitz.open(file_path)
        count = doc.page_count
        doc.close()
        return count
