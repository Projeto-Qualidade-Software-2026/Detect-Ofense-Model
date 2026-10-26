"""Normalização de texto — aplicada IGUAL no treino e na API.

Se mudar algo aqui, retreine os modelos: o modelo aprende com o texto já normalizado.
"""
from __future__ import annotations

import re
import unicodedata

_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION = re.compile(r"@\w+")
_RT = re.compile(r"^rt\s+", re.IGNORECASE)
_REPEAT = re.compile(r"(.)\1{2,}")          # "kkkkkk" -> "kkk", "porraaaa" -> "porraaa"
_SPACES = re.compile(r"\s+")
_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def normalize(text: str) -> str:
    """Limpa ruído sem apagar sinais úteis (acentos e pontuação ficam)."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    text = _URL.sub(" <url> ", text)
    text = _MENTION.sub(" @user ", text)
    text = _RT.sub("", text)
    text = _REPEAT.sub(r"\1\1\1", text)
    text = _SPACES.sub(" ", text).strip()
    return text


def word_tokenize(text: str) -> list[str]:
    """Tokenização simples por palavra/pontuação, usada pelo modelo neural (nível 2)."""
    return _TOKEN.findall(text)
