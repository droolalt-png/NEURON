"""Shared stopword list (no imports), used by recall and the quote check."""
STOPWORDS = frozenset(
    "the and for with that this from what which about into over than then when where who why "
    "how are was were been being have has had does did not but can could should would will "
    "its it's their there these those they them you your our out any all some more most very "
    "also just only such each other paper study show shows find finds found".split()
)
