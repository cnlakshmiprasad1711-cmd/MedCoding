"""
Text Extraction Service
Extracts clean clinical text from PDF, DOCX, and TXT files
"""

import logging
from typing import Dict

logger = logging.getLogger(__name__)


class TextExtractionService:
    """Service for extracting text from various document formats"""

    def __init__(self):
        self._pdf_available = self._check_pdf_support()
        self._docx_available = self._check_docx_support()

    def _check_pdf_support(self) -> bool:
        """Check if PDF extraction is available"""
        try:
            import pypdf

            del pypdf
            return True
        except ImportError:
            logger.warning("pypdf not installed. PDF extraction unavailable.")
            return False

    def _check_docx_support(self) -> bool:
        """Check if DOCX extraction is available"""
        try:
            import docx

            del docx
            return True
        except ImportError:
            logger.warning(
                "python-docx not installed. DOCX extraction unavailable."
            )
            return False

    async def extract_text(
        self, file_path: str, file_format: str
    ) -> Dict[str, any]:
        """
        Extract text from a document

        Args:
            file_path: Path to the document
            file_format: File format (pdf, docx, txt)

        Returns:
            Dict with extracted_text, metadata, and status
        """
        try:
            if file_format.lower() == "pdf":
                return await self._extract_from_pdf(file_path)
            elif file_format.lower() in ["docx", "doc"]:
                return await self._extract_from_docx(file_path)
            elif file_format.lower() == "txt":
                return await self._extract_from_txt(file_path)
            else:
                raise ValueError(f"Unsupported file format: {file_format}")
        except Exception as e:
            logger.error(f"Error extracting text from {file_path}: {e}")
            return {
                "extracted_text": "",
                "metadata": {},
                "status": "error",
                "error": str(e),
            }

    async def _extract_from_pdf(self, file_path: str) -> Dict:
        """Extract text from PDF file with OCR fallback for scanned docs"""
        if not self._pdf_available:
            raise ImportError(
                "pypdf is not installed. Install with: pip install pypdf"
            )

        import pypdf

        text_content = []
        metadata = {}

        try:
            with open(file_path, "rb") as file:
                pdf_reader = pypdf.PdfReader(file)
                metadata = {
                    "page_count": len(pdf_reader.pages),
                    "format": "pdf",
                }

                # Extract metadata if available
                if pdf_reader.metadata:
                    metadata["title"] = pdf_reader.metadata.get("/Title", "")
                    metadata["author"] = pdf_reader.metadata.get("/Author", "")

                # Extract text from all pages
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        page_text = page.extract_text()
                        if page_text.strip():
                            text_content.append(page_text)
                    except Exception as e:
                        logger.warning(
                            f"Error extracting text from page {page_num}: {e}"
                        )

                extracted_text = "\n\n".join(text_content)

                # If text extraction yielded very little content, try OCR
                if len(extracted_text.strip()) < 100:
                    logger.info(
                        f"Standard extraction yielded only "
                        f"{len(extracted_text)} chars. Attempting OCR..."
                    )
                    ocr_text = await self._extract_with_ocr(file_path)
                    
                    if ocr_text and len(ocr_text) > len(extracted_text):
                        extracted_text = ocr_text
                        metadata["extraction_method"] = "ocr"
                        logger.info(
                            f"OCR extraction successful: {len(ocr_text)} chars"
                        )
                    else:
                        metadata["extraction_method"] = "standard"
                else:
                    metadata["extraction_method"] = "standard"

                return {
                    "extracted_text": extracted_text,
                    "metadata": metadata,
                    "status": "success",
                }
        except Exception as e:
            logger.error(f"PDF extraction failed: {e}")
            raise

    async def _extract_with_ocr(self, file_path: str) -> str:
        """
        Extract text from PDF using OCR (for scanned documents)
        
        Requires: pip install pdf2image pytesseract
        Also requires Tesseract OCR installed on system:
        - Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki
        - Linux: sudo apt-get install tesseract-ocr
        - Mac: brew install tesseract
        """
        try:
            from pdf2image import convert_from_path
            import pytesseract
            
            logger.info("Converting PDF to images for OCR...")
            
            # Convert PDF to images (one per page)
            images = convert_from_path(file_path, dpi=300)
            
            logger.info(f"Processing {len(images)} pages with OCR...")
            
            ocr_text_content = []
            
            for i, image in enumerate(images):
                try:
                    # Extract text from image using Tesseract
                    page_text = pytesseract.image_to_string(
                        image,
                        lang='eng',
                        config='--psm 1'  # Automatic page segmentation with OSD
                    )
                    
                    if page_text.strip():
                        ocr_text_content.append(page_text)
                        
                except Exception as e:
                    logger.warning(f"OCR failed for page {i}: {e}")
            
            return "\n\n".join(ocr_text_content)
            
        except ImportError as e:
            logger.warning(
                f"OCR libraries not available: {e}. "
                "Install with: pip install pdf2image pytesseract"
            )
            return ""
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return ""

    async def _extract_from_docx(self, file_path: str) -> Dict:
        """Extract text from DOCX file"""
        if not self._docx_available:
            raise ImportError(
                "python-docx is not installed. Install with: pip install python-docx"
            )

        import docx

        try:
            doc = docx.Document(file_path)

            # Extract paragraphs
            paragraphs = [
                para.text for para in doc.paragraphs if para.text.strip()
            ]

            # Extract tables
            tables_text = []
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join([cell.text for cell in row.cells])
                    if row_text.strip():
                        tables_text.append(row_text)

            # Combine all text
            all_text = "\n\n".join(paragraphs)
            if tables_text:
                all_text += "\n\n" + "\n".join(tables_text)

            metadata = {
                "paragraph_count": len(paragraphs),
                "table_count": len(doc.tables),
                "format": "docx",
            }

            return {
                "extracted_text": all_text,
                "metadata": metadata,
                "status": "success",
            }
        except Exception as e:
            logger.error(f"DOCX extraction failed: {e}")
            raise

    async def _extract_from_txt(self, file_path: str) -> Dict:
        """Extract text from TXT file"""
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                text = file.read()

            metadata = {
                "character_count": len(text),
                "line_count": text.count("\n") + 1,
                "format": "txt",
            }

            return {
                "extracted_text": text,
                "metadata": metadata,
                "status": "success",
            }
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                with open(file_path, "r", encoding="latin-1") as file:
                    text = file.read()

                metadata = {
                    "character_count": len(text),
                    "line_count": text.count("\n") + 1,
                    "format": "txt",
                    "encoding": "latin-1",
                }

                return {
                    "extracted_text": text,
                    "metadata": metadata,
                    "status": "success",
                }
            except Exception as e:
                logger.error(f"TXT extraction failed: {e}")
                raise


# Singleton instance
text_extraction_service = TextExtractionService()
