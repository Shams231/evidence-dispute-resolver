"""Arabic text normalization for retrieval and number extraction.

We keep TWO versions of every passage:
  * text       - original wording (only whitespace cleaned). Shown to users, fed to the stance model.
  * text_norm  - normalized. Used for BM25 and for the number/date checker.

Normalization NEVER removes digits or negation words (لا، لم، لن، ليس، ما، غير...),
because they carry exactly the facts we compare.
"""
import re

_TASHKEEL = re.compile(r"[\u064B-\u0652\u0670]")          # fatha, damma, kasra, shadda, sukun, ...
_TATWEEL = "\u0640"
_ALEF = re.compile("[\u0622\u0623\u0625\u0671]")          # آ أ إ ٱ  -> ا
_DIGITS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)
_SEPARATORS = str.maketrans({"\u066B": ".", "\u066C": ",", "\u060C": ","})  # ٫ ٬ ،
_WS = re.compile(r"\s+")


def clean_whitespace(text: str) -> str:
    return _WS.sub(" ", text).strip()


def normalize_arabic(text: str) -> str:
    text = _TASHKEEL.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = _ALEF.sub("\u0627", text)
    text = text.replace("\u0649", "\u064A")               # ى -> ي
    text = text.translate(_DIGITS).translate(_SEPARATORS)
    return clean_whitespace(text)


def normalize(text: str, lang: str) -> str:
    """Arabic gets full normalization; English only whitespace cleanup + lowercase."""
    if lang == "ar":
        return normalize_arabic(text)
    return clean_whitespace(text).lower()
