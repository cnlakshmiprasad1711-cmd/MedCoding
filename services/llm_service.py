"""
LLM Service - Pluggable LLM Provider
Supports TinyLlama, OpenAI, and Gemini with deterministic prompts
"""

import logging
from typing import List, Dict, Optional, Any
from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import os

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Structured LLM response"""

    suggested_codes: List[Dict[str, Any]]
    reasoning: str
    confidence: float
    provider: str
    model: str
    processing_time_ms: int


class BaseLLM(ABC):
    """Abstract base class for LLM providers"""

    @abstractmethod
    async def generate(self, prompt: str, temperature: float = 0.1) -> str:
        """Generate response from LLM"""
        pass

    @abstractmethod
    def get_provider_name(self) -> str:
        """Get provider name"""
        pass


class TinyLlamaProvider(BaseLLM):
    """TinyLlama local LLM provider"""

    def __init__(self, model_name: str, max_length: int = 2048):
        """
        Initialize TinyLlama

        Args:
            model_name: Model identifier
            max_length: Maximum generation length
        """
        self.model_name = model_name
        self.max_length = max_length
        self.model = None
        self.tokenizer = None
        self._initialize_model()

    def _initialize_model(self):
        """Load TinyLlama model"""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            logger.info(f"Loading TinyLlama model: {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=(
                    torch.float16
                    if torch.cuda.is_available()
                    else torch.float32
                ),
                device_map="auto" if torch.cuda.is_available() else None,
            )
            logger.info("TinyLlama loaded successfully")
        except ImportError:
            logger.error(
                "transformers not installed. Install with: pip install transformers torch"
            )
        except Exception as e:
            logger.error(f"Error loading TinyLlama: {e}")

    async def generate(self, prompt: str, temperature: float = 0.1) -> str:
        """Generate response using TinyLlama"""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("TinyLlama model not initialized")

        try:
            import torch

            inputs = self.tokenizer(prompt, return_tensors="pt")
            if torch.cuda.is_available():
                inputs = inputs.to("cuda")

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=self.max_length,
                    temperature=temperature,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            response = self.tokenizer.decode(
                outputs[0], skip_special_tokens=True
            )

            # Extract only the generated part (after the prompt)
            if prompt in response:
                response = response.split(prompt)[-1].strip()

            return response
        except Exception as e:
            logger.error(f"Error generating with TinyLlama: {e}")
            raise

    def get_provider_name(self) -> str:
        return "TinyLlama"


class OpenAIProvider(BaseLLM):
    """OpenAI API provider"""

    def __init__(self, api_key: str, model: str = "gpt-4-turbo-preview"):
        """
        Initialize OpenAI provider

        Args:
            api_key: OpenAI API key
            model: Model name
        """
        self.api_key = api_key
        self.model = model
        self.client = None
        self._initialize_client()

    def _initialize_client(self):
        """Initialize OpenAI client"""
        try:
            from openai import OpenAI

            self.client = OpenAI(api_key=self.api_key)
            logger.info(f"OpenAI client initialized with model: {self.model}")
        except ImportError:
            logger.error(
                "openai not installed. Install with: pip install openai"
            )
        except Exception as e:
            logger.error(f"Error initializing OpenAI: {e}")

    async def generate(self, prompt: str, temperature: float = 0.1) -> str:
        """Generate response using OpenAI"""
        if self.client is None:
            raise RuntimeError("OpenAI client not initialized")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a medical coding assistant.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=2000,
            )

            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Error generating with OpenAI: {e}")
            raise

    def get_provider_name(self) -> str:
        return "OpenAI"


class GeminiProvider(BaseLLM):
    """Google Gemini API provider (MANDATORY)"""

    def __init__(self, api_key: str, model: str = "gemini-pro"):
        self.api_key = api_key
        self.model_name = model
        self.model = None
        self._initialize_client()

    def _initialize_client(self):
        try:
            import google.generativeai as genai

            genai.configure(api_key=self.api_key)

            self.model = genai.GenerativeModel(model_name=self.model_name)

            logger.info(
                f"Gemini client initialized successfully with model: {self.model_name}"
            )

        except ImportError as e:
            logger.error(
                "google-generativeai not installed. "
                "Run: python -m pip install google-generativeai"
            )
            raise e

        except Exception as e:
            logger.error(f"Failed to initialize Gemini client: {e}")
            raise e

    async def generate(self, prompt: str, temperature: float = 0.1) -> str:
        if not self.model:
            raise RuntimeError("Gemini model not initialized")

        try:
            generation_config = {
                "temperature": temperature,
                "max_output_tokens": 2048,
            }

            response = self.model.generate_content(
                contents=prompt, generation_config=generation_config
            )

            if not response or not response.text:
                raise RuntimeError("Empty response from Gemini")

            return response.text.strip()

        except Exception as e:
            logger.error(f"Gemini generation failed: {e}")
            raise

    def get_provider_name(self) -> str:
        return "Gemini"


class LLMService:
    """Main LLM service with pluggable providers"""

    MEDICAL_CODING_PROMPT_TEMPLATE = """You are a medical coding assistant with expertise in ICD-10-CM, CPT, and HCPCS coding.

CRITICAL RULES:
1. Use ONLY the retrieved context provided below
2. Do NOT guess or hallucinate codes
3. If evidence is insufficient, respond "Insufficient documentation"
4. For each code, you must:
   - State the exact code
   - Quote the exact rule or description from the context
   - Cite the source (code system and version)
   - Provide confidence level (0.0-1.0)

RETRIEVED CONTEXT:
{context}

CLINICAL TEXT:
{clinical_text}

TASK:
Analyze the clinical text and suggest appropriate medical codes.
Format your response as a JSON array of code suggestions:

[
  {{
    "code": "K21.0",
    "code_system": "ICD-10-CM",
    "description": "GERD with esophagitis",
    "evidence": "Exact quote from clinical text supporting this code",
    "source": "ICD-10-CM 2024",
    "confidence": 0.95,
    "reasoning": "Brief explanation of why this code applies"
  }}
]

If insufficient documentation, respond with:
{{"error": "Insufficient documentation", "details": "Explain what is missing"}}

Your response:"""

    def __init__(self, provider: BaseLLM):
        """
        Initialize LLM service

        Args:
            provider: LLM provider instance
        """
        self.provider = provider

    async def suggest_codes(
        self,
        clinical_text: str,
        retrieved_context: List[Dict],
        temperature: float = 0.1,
    ) -> LLMResponse:
        """
        Generate code suggestions using LLM

        Args:
            clinical_text: Clinical text to code
            retrieved_context: Retrieved code context from RAG
            temperature: Generation temperature

        Returns:
            LLMResponse with suggestions
        """
        import time

        start_time = time.time()

        # Format context
        context_str = self._format_context(retrieved_context)

        # Build prompt
        prompt = self.MEDICAL_CODING_PROMPT_TEMPLATE.format(
            context=context_str, clinical_text=clinical_text
        )

        try:
            # Generate response
            response_text = await self.provider.generate(prompt, temperature)

            # Parse response
            suggested_codes = self._parse_response(response_text)

            # Calculate processing time
            processing_time_ms = int((time.time() - start_time) * 1000)

            # Calculate average confidence
            avg_confidence = (
                sum(c.get("confidence", 0) for c in suggested_codes)
                / len(suggested_codes)
                if suggested_codes
                else 0.0
            )

            return LLMResponse(
                suggested_codes=suggested_codes,
                reasoning=response_text,
                confidence=avg_confidence,
                provider=self.provider.get_provider_name(),
                model=getattr(self.provider, "model_name", "unknown"),
                processing_time_ms=processing_time_ms,
            )

        except Exception as e:
            logger.error(f"Error in code suggestion: {e}")
            raise

    def _format_context(self, context: List[Dict]) -> str:
        """Format retrieved context for prompt"""
        formatted = []
        for i, item in enumerate(context, 1):
            formatted.append(f"[{i}] Code: {item.get('code', 'N/A')}")
            formatted.append(f"    System: {item.get('code_system', 'N/A')}")
            formatted.append(
                f"    Description: {item.get('description', 'N/A')}"
            )
            formatted.append(f"    Chapter: {item.get('chapter', 'N/A')}")
            if item.get("excludes1"):
                formatted.append(
                    f"    Excludes1: {', '.join(item['excludes1'])}"
                )
            if item.get("excludes2"):
                formatted.append(
                    f"    Excludes2: {', '.join(item['excludes2'])}"
                )
        return "\n".join(formatted)

    def _parse_response(self, response_text: str) -> List[Dict]:
        """Parse LLM response to extract code suggestions"""
        try:
            # Try to extract JSON from response
            # Look for JSON array
            start_idx = response_text.find("[")
            end_idx = response_text.rfind("]") + 1

            if start_idx != -1 and end_idx > start_idx:
                json_str = response_text[start_idx:end_idx]
                codes = json.loads(json_str)
                return codes if isinstance(codes, list) else [codes]

            # Try to find JSON object
            start_idx = response_text.find("{")
            end_idx = response_text.rfind("}") + 1

            if start_idx != -1 and end_idx > start_idx:
                json_str = response_text[start_idx:end_idx]
                code_obj = json.loads(json_str)
                return [code_obj] if not code_obj.get("error") else []

            # If no JSON found, return empty list
            logger.warning("Could not parse JSON from LLM response")
            return []

        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing error: {e}")
            return []
        except Exception as e:
            logger.error(f"Error parsing LLM response: {e}")
            return []


def get_llm_service(provider_name: Optional[str] = None) -> LLMService:
    """
    Factory function to get LLM service
    TEMPORARY: FORCE GEMINI ONLY
    """
    from backend.config.settings import settings

    # ---- FORCE GEMINI ----
    if not settings.GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Gemini is mandatory for this build."
        )

    logger.info("LLM provider forced to: gemini")

    # Export GEMINI key to the process env so google.generativeai can pick it up
    if settings.GEMINI_API_KEY:
        os.environ.setdefault("GEMINI_API_KEY", settings.GEMINI_API_KEY)
        os.environ.setdefault("GOOGLE_API_KEY", settings.GEMINI_API_KEY)
        os.environ.setdefault("GENAI_API_KEY", settings.GEMINI_API_KEY)

    provider = GeminiProvider(
        api_key=settings.GEMINI_API_KEY, model=settings.GEMINI_MODEL
    )

    return LLMService(provider)
