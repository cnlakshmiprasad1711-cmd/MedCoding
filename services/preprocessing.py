"""
Clinical Text Preprocessing Service
Cleans and structures clinical text for analysis
"""

import re
import logging
from typing import Dict, List
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ClinicalSection:
    """Represents a section of clinical text"""

    title: str
    content: str
    section_type: (
        str  # chief_complaint, history, physical_exam, assessment, plan, etc.
    )
    start_pos: int
    end_pos: int


class PreprocessingService:
    """Service for preprocessing clinical text"""

    # Common clinical section headers
    SECTION_HEADERS = {
        r"chief\s+complaint": "chief_complaint",
        r"history\s+of\s+present\s+illness|hpi": "history_present_illness",
        r"past\s+medical\s+history|pmh": "past_medical_history",
        r"medications?|current\s+medications": "medications",
        r"allergies": "allergies",
        r"physical\s+exam(?:ination)?|pe": "physical_exam",
        r"vital\s+signs": "vital_signs",
        r"assessment(?:\s+and\s+plan)?|a/?p": "assessment",
        r"plan|treatment\s+plan": "plan",
        r"diagnos(?:is|es)": "diagnosis",
        r"procedures?": "procedures",
        r"lab(?:oratory)?\s+results?": "lab_results",
        r"imaging|radiology": "imaging",
        r"impression": "impression",
        r"discharge\s+summary": "discharge_summary",
    }

    def __init__(self):
        """Initialize preprocessing service"""
        pass

    async def preprocess(self, raw_text: str) -> Dict:
        """
        Preprocess clinical text

        Args:
            raw_text: Raw extracted text

        Returns:
            Dict with cleaned_text, sections, and entities
        """
        try:
            # Clean the text
            cleaned_text = self._clean_text(raw_text)

            # Detect sections
            sections = self._detect_sections(cleaned_text)

            # Extract clinical entities (basic pattern matching)
            entities = self._extract_entities(cleaned_text)

            return {
                "cleaned_text": cleaned_text,
                "sections": [
                    {
                        "title": sec.title,
                        "content": sec.content,
                        "type": sec.section_type,
                    }
                    for sec in sections
                ],
                "entities": entities,
                "status": "success",
            }
        except Exception as e:
            logger.error(f"Preprocessing failed: {e}")
            return {
                "cleaned_text": raw_text,
                "sections": [],
                "entities": {},
                "status": "error",
                "error": str(e),
            }

    def _clean_text(self, text: str) -> str:
        """Clean and normalize clinical text"""
        # Remove excessive whitespace
        text = re.sub(r"\s+", " ", text)

        # Remove page numbers
        text = re.sub(r"Page\s+\d+\s+of\s+\d+", "", text, flags=re.IGNORECASE)

        # Remove headers/footers (common patterns)
        text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)

        # Normalize line breaks
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Remove special characters but keep medical punctuation
        # Keep: periods, commas, colons, semicolons, hyphens, parentheses
        text = re.sub(r"[^\w\s.,;:()\-/]", "", text)

        return text.strip()

    def _detect_sections(self, text: str) -> List[ClinicalSection]:
        """Detect clinical document sections"""
        sections = []

        # Find all section headers
        header_positions = []
        for pattern, section_type in self.SECTION_HEADERS.items():
            for match in re.finditer(
                f"^{pattern}[:\\s]*", text, re.MULTILINE | re.IGNORECASE
            ):
                header_positions.append(
                    {
                        "pos": match.start(),
                        "end": match.end(),
                        "title": match.group().strip(),
                        "type": section_type,
                    }
                )

        # Sort by position
        header_positions.sort(key=lambda x: x["pos"])

        # Extract section content
        for i, header in enumerate(header_positions):
            start = header["end"]
            end = (
                header_positions[i + 1]["pos"]
                if i + 1 < len(header_positions)
                else len(text)
            )
            content = text[start:end].strip()

            if content:
                sections.append(
                    ClinicalSection(
                        title=header["title"],
                        content=content,
                        section_type=header["type"],
                        start_pos=header["pos"],
                        end_pos=end,
                    )
                )

        # If no sections found, treat entire text as one section
        if not sections:
            sections.append(
                ClinicalSection(
                    title="Clinical Note",
                    content=text,
                    section_type="full_note",
                    start_pos=0,
                    end_pos=len(text),
                )
            )

        return sections

    def _extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract basic clinical entities using pattern matching"""
        entities = {
            "icd_codes": [],
            "cpt_codes": [],
            "medications": [],
            "dates": [],
            "measurements": [],
        }

        # Extract ICD codes (pattern: A00.0, K21.0, etc.)
        icd_pattern = r"\b[A-Z]\d{2}(?:\.\d{1,2})?\b"
        entities["icd_codes"] = list(set(re.findall(icd_pattern, text)))

        # Extract CPT codes (5-digit numeric)
        cpt_pattern = r"\b\d{5}\b"
        entities["cpt_codes"] = list(set(re.findall(cpt_pattern, text)))

        # Extract dates
        date_pattern = r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
        entities["dates"] = list(set(re.findall(date_pattern, text)))

        # Extract measurements (e.g., 120/80 mmHg, 98.6 F)
        measurement_pattern = (
            r"\b\d+(?:\.\d+)?(?:/\d+)?\s*(?:mmHg|mg|ml|cm|kg|lbs|F|C)\b"
        )
        entities["measurements"] = list(
            set(re.findall(measurement_pattern, text, re.IGNORECASE))
        )

        return entities


# Singleton instance
preprocessing_service = PreprocessingService()
