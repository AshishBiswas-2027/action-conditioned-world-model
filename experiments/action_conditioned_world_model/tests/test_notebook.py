"""Fail if the portable notebook falls behind a source edit."""
from pathlib import Path
import nbformat


def test_embedded_code():
    book = nbformat.read("notebooks/kaggle.ipynb", 4)
    nbformat.validate(book)
    source = ""
    for cell in book.cells:
        if cell.cell_type == "code":
            compile(cell.source, "kaggle", "exec")
            source += cell.source
    for module in Path(".").glob("*.py"):
        if module.name != "notebook.py":
            assert module.read_text() in source
