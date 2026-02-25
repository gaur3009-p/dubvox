"""
core/translation/nllb_engine.py
────────────────────────────────
Facebook NLLB-200 neural machine translation engine.
Supports 200 languages. Free, local, no API key needed.
"""

from typing import Optional
from loguru import logger
from config import NLLB_MODEL, DEVICE, SUPPORTED_LANGUAGES


class NLLBEngine:
    """
    NLLB-200 translation engine.
    Singleton — model loaded once and reused.
    """

    _instance = None

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self._loaded = False
        self._device = None

    @classmethod
    def get_instance(cls) -> "NLLBEngine":
        if cls._instance is None:
            cls._instance = cls()
            cls._instance._load_model()
        return cls._instance

    def _load_model(self):
        logger.info(f"Loading NLLB translation model: {NLLB_MODEL}")
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            import torch

            self.tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL)

            # Determine device
            if DEVICE == "auto":
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                self._device = DEVICE

            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                NLLB_MODEL,
                torch_dtype=torch.float16 if self._device == "cuda" else torch.float32,
            ).to(self._device)

            self.model.eval()
            self._loaded = True
            logger.success(f"NLLB model loaded on {self._device}")
        except Exception as e:
            logger.error(f"Failed to load NLLB: {e}")
            raise

    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        max_length: int = 512,
    ) -> str:
        """
        Translate text between any supported language pair.

        Args:
            text: Input text to translate
            source_lang: NLLB language code (e.g. "eng_Latn", "fra_Latn")
            target_lang: NLLB language code for output
            max_length: Maximum output token length

        Returns:
            Translated string
        """
        if not self._loaded:
            raise RuntimeError("NLLB model not loaded")
        if not text.strip():
            return ""
        if source_lang == target_lang:
            return text

        try:
            import torch

            self.tokenizer.src_lang = source_lang
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self._device)

            forced_bos_token_id = self.tokenizer.lang_code_to_id[target_lang]

            with torch.no_grad():
                output_tokens = self.model.generate(
                    **inputs,
                    forced_bos_token_id=forced_bos_token_id,
                    max_length=max_length,
                    num_beams=4,
                    early_stopping=True,
                )

            result = self.tokenizer.batch_decode(output_tokens, skip_special_tokens=True)
            translated = result[0].strip() if result else ""
            logger.debug(f"Translated [{source_lang}→{target_lang}]: {text[:40]!r} → {translated[:40]!r}")
            return translated
        except Exception as e:
            logger.error(f"Translation error: {e}")
            return text  # Fallback: return original

    def translate_by_language_name(
        self, text: str, source_name: str, target_name: str
    ) -> str:
        """
        Convenience wrapper using human language names instead of NLLB codes.

        Args:
            source_name: e.g. "English", "French"
            target_name: e.g. "Hindi", "Spanish"
        """
        source_code = SUPPORTED_LANGUAGES.get(source_name, {}).get("code")
        target_code = SUPPORTED_LANGUAGES.get(target_name, {}).get("code")

        if not source_code:
            raise ValueError(f"Unknown source language: {source_name}")
        if not target_code:
            raise ValueError(f"Unknown target language: {target_name}")

        return self.translate(text, source_code, target_code)
