"""Claim translation for cross-lingual evidence retrieval (retrieval v2).

Malay evidence is thin: Malay Wikipedia is small and few fact-checks are written in Malay, while many Malaysian
hoaxes are fact-checked in English (AFP, Reuters, Full Fact) and reported by English-language news. Retrieval v2
therefore translates each Malay claim into English and ALSO searches the English sources with it (query
translation, the usual approach to cross-language retrieval). The evidence found is still matched against, and
verified with, the original Malay claim: the sentence encoder and the NLI model are multilingual.

Model: NLLB-200 distilled 600M (Meta, 2022; Standard Malay zsm_Latn -> English eng_Latn), CC-BY-NC 4.0, which
suits this non-commercial academic project. Translations are cached on disk, so a claim is translated once.
"""
import threading
from typing import Callable

from src.config import TRANSLATION_CACHE, TRANSLATION_MODEL
from src.retrieval.cache import JsonCache

LANG_CODES = {"ms": "zsm_Latn", "en": "eng_Latn"}


class ClaimTranslator:
    def __init__(self, model_name: str = TRANSLATION_MODEL, cache: JsonCache | None = None, use_cache: bool = True,
                 translate_fn: Callable[[list[str], str, str], list[str]] | None = None, max_length: int = 128):
        """translate_fn (for tests): (texts, src_lang, tgt_lang) -> translations."""
        self.model_name, self.max_length = model_name, max_length
        self._fn = translate_fn
        if cache is None and use_cache:
            cache = JsonCache(TRANSLATION_CACHE, ttl_hours=24 * 365 * 10)      # translations do not expire
        self.cache = cache
        self._tok = self._model = None
        self._lock = threading.Lock()          # claims are retrieved in parallel threads; one model, one at a time

    def _load(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).eval()
        if self._model.dtype != torch.float32:          # half precision is very slow on a CPU
            self._model = self._model.float()

    def _translate(self, texts, src, tgt):
        if self._fn is not None:
            return list(self._fn(texts, src, tgt))
        if self._model is None:
            self._load()
        self._tok.src_lang = LANG_CODES[src]
        enc = self._tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_length)
        with self._torch.no_grad():
            # greedy decoding: about 3x faster than beam search on a CPU, and good enough to build a keyword query
            out = self._model.generate(**enc, forced_bos_token_id=self._tok.convert_tokens_to_ids(LANG_CODES[tgt]),
                                       max_length=self.max_length, num_beams=1, do_sample=False)
        return self._tok.batch_decode(out, skip_special_tokens=True)

    def translate(self, text: str, src: str = "ms", tgt: str = "en") -> str:
        if not text or src == tgt:
            return text
        key = f"{src}>{tgt}|{text}"
        if self.cache is not None and (hit := self.cache.get(key)) is not None:
            return hit
        with self._lock:
            result = self._translate([text], src, tgt)[0].strip()
        if self.cache is not None:
            self.cache.set(key, result)
        return result
