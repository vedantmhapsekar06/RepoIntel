from app.excerpt import GAP, excerpt
from app.keywords import KeywordIndex

CODE = '''class Box:
    """A box.

    Long explanation of boxes.
    """
    size = 3

    def open(self):
        """Open it.

        More detail.
        """
        return self.lid

''' + "def long(x):\n" + "".join(f"    step_{i} = x + {i}\n" for i in range(60)) + "    return discount(x)\n"
WORDS = KeywordIndex([CODE, "something else", "another text"])
LAST = len(CODE.splitlines())


def show(start, end, limit=10_000, query="", path="a.py", **kw):
    return excerpt(CODE, path, start, end, limit, query, WORDS, **kw)


def test_docstrings_keep_their_first_paragraph():
    text = show(8, 13)
    assert "Open it." in text and "return self.lid" in text and "More detail" not in text
    assert GAP in text.splitlines()


def test_classes_become_outlines():
    text = show(1, 13, outline=True)
    assert "size = 3" in text and "def open(self):" in text and "return self.lid" not in text


def test_long_functions_keep_relevant_lines_and_real_line_numbers():
    text = show(15, LAST, 400, "where is the discount applied")
    assert text.startswith("15: def long(x):") and f"{LAST}:     return discount(x)" in text
    assert GAP in text.splitlines() and len(text) < 450
    assert "discount" not in show(15, LAST, 400, "unrelated")
    assert "discount" in show(15, LAST, 400, "unrelated", links={LAST})


def test_short_code_and_other_languages_are_left_alone():
    assert GAP not in show(6, 6)
    assert "More detail" in show(1, 13, path="a.js")
    assert excerpt("def broken(:\n    pass", "b.py", 1, 2, 1000, "", WORDS) == "1: def broken(:\n2:     pass"
