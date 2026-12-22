"""
normalize.py
my own urdu normalizer. no urdu nlp library is used here, only re and unicodedata.
it is a separate step, the tokenizer itself never calls it.
"""
import re
import unicodedata

# ---------------- decisions i made (explained in the report too) ----------------

# ZWNJ (U+200C): urdu uses it on purpose, it changes how the letters join, so
# deleting it can change how the word looks on screen. so i KEEP it, but i clean it up:
# repeated ZWNJs become one, and a ZWNJ sitting next to a space / line edge is useless so
# it gets removed. the pre-tokenizer regex in bpe.py treats ZWNJ as part of the word,
# so the word does not get cut into pieces.
# set this to False if you want to delete every ZWNJ instead.
KEEP_ZWNJ = True

# digits: i picked plain ASCII digits (0-9) as the one convention, because numbers
# in news / english-mixed text are mostly ascii and it keeps number tokens shared.
DIGIT_TABLE = {}
for i in range(10):
    DIGIT_TABLE[0x0660 + i] = ord("0") + i   # arabic-indic digits
    DIGIT_TABLE[0x06F0 + i] = ord("0") + i   # extended arabic-indic (urdu/persian) digits

# letters that look the same on screen as the urdu letter but have another code point
CHAR_MAP = {
    "\u064A": "\u06CC",  # arabic yeh -> urdu yeh
    "\u0649": "\u06CC",  # alef maksura -> urdu yeh
    "\u0643": "\u06A9",  # arabic kaf -> urdu kaf
    "\u0647": "\u06C1",  # arabic heh -> heh goal (U+06C1)
    # NOTE: U+06C1 (heh goal) and U+06BE (do-chashmi heh) are different letters, so i leave them alone
}
# turn the char map into a translate table so it runs fast
CHAR_TABLE = {ord(k): v for k, v in CHAR_MAP.items()}

# invisible / formatting characters that i just delete
# (ZWNJ is handled separately below because of the decision above)
_REMOVE = [
    "\u0640",  # tatweel (kashida)
    "\u200B",  # zero width space
    "\u200D",  # zero width joiner
    "\u200E",  # left-to-right mark
    "\u200F",  # right-to-left mark
    "\u061C",  # arabic letter mark
    "\uFEFF",  # byte order mark
    "\u00AD",  # soft hyphen
    "\u202A", "\u202B", "\u202C", "\u202D", "\u202E",  # bidi embedding / override
    "\u2066", "\u2067", "\u2068", "\u2069",            # bidi isolates
]
REMOVE_TABLE = {ord(c): None for c in _REMOVE}

# line-break like characters -> normal newline
_LINEBREAKS = {ord(c): "\n" for c in ["\r", "\x0b", "\x0c", "\x85", "\u2028", "\u2029"]}

# C0 / C1 control characters, except tab, newline and the line-break ones that _LINEBREAKS handles
_CONTROL = re.compile("[\x00-\x08\x0e-\x1f\x7f-\x84\x86-\x9f]")

# arabic presentation forms (copied from pdfs mostly), NFKC turns them back to normal letters
_PRESENTATION = re.compile("[\uFB50-\uFDFF\uFE70-\uFEFE]")

_SPACES = re.compile(r"[^\S\n]+")          # any whitespace except newline (nbsp etc. included)
_NEWLINES = re.compile(r"\n{2,}")
_SPACE_AROUND_NL = re.compile(r" ?\n ?")
_ZWNJ_RUN = re.compile("\u200c+")
# zwnj right after a space/line start, or right before a space/line end
_ZWNJ_EDGE = re.compile("(?:(?<=\\s)|^)\u200c|\u200c(?=\\s|$)", re.M)


def normalize(text: str) -> str:
    # 1. NFC first: this joins things like alef + madda-above into the single letter U+0622
    text = unicodedata.normalize("NFC", text)

    # 2. presentation forms -> normal letters
    text = _PRESENTATION.sub(lambda m: unicodedata.normalize("NFKC", m.group(0)), text)

    # 3. fix the look-alike letters (yeh, kaf, heh) and the digits
    text = text.translate(CHAR_TABLE)
    text = text.translate(DIGIT_TABLE)

    # 4. delete invisible chars and tatweel
    text = text.translate(REMOVE_TABLE)

    # 5. zwnj decision
    if KEEP_ZWNJ:
        text = _ZWNJ_RUN.sub("\u200c", text)
    else:
        text = text.replace("\u200c", "")

    # 6. whitespace. order matters: control chars and line breaks first, then zwnj next to spaces /
    #    line edges, and only then collapse the spaces, so removing a zwnj can never leave a double
    #    space or a space at the end of a line.
    text = _CONTROL.sub("", text)
    text = text.translate(_LINEBREAKS)
    if KEEP_ZWNJ:
        text = _ZWNJ_EDGE.sub("", text)
    text = _SPACES.sub(" ", text)
    text = _SPACE_AROUND_NL.sub("\n", text)
    text = _NEWLINES.sub("\n", text)
    return text.strip()


if __name__ == "__main__":
    # quick check, run:  python normalize.py
    tests = [
        "كتاب",                 # arabic kaf -> urdu kaf
        "ياد",                  # arabic yeh
        "هم",                   # arabic heh
        "اردو\u0640\u0640",     # tatweel
        "اردو\u200d\u200f",     # zwj + rlm
        "قیمت ٢٠٢٥ اور ۲۰۲۵",   # both digit types
        "ایک\u00a0\u00a0 دو\r\n\r\n\r\nتین",
        "ہوئے\u200c \u200cجی",
        "ایک \u200c\nدو",       # zwnj between a space and a newline (used to leave a trailing space)
        "ایک\x00\x07 دو",       # control characters
    ]
    for t in tests:
        print(repr(t), "->", repr(normalize(t)))
