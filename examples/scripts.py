"""Canned replies for offline demos and tests."""

OK = {"approved": True, "score": 0.9, "issues": []}

TESTS = '''import unittest
from slug import slugify


class SlugifyTests(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(slugify("Hello, World!"), "hello-world")

    def test_truncation_has_no_trailing_hyphen(self):
        self.assertEqual(slugify("hello world", max_length=6), "hello")

    def test_empty(self):
        self.assertEqual(slugify("!!!"), "")
'''

BUGGY = '''import re


def slugify(text: str, max_length: int = 80) -> str:
    """Return a URL-safe slug."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:max_length]
'''

FIXED = BUGGY.replace('.strip("-")[:max_length]', '.strip("-")[:max_length].rstrip("-")')


def files(path: str, content: str) -> dict:
    return {"summary": path, "files": [{"path": path, "content": content}]}


SOFTWARE = {
    "supervisor": [{"tasks": [
        {"id": "t1", "agent": "testing", "instruction": "Write tests for slug.slugify"},
        {"id": "t2", "agent": "code", "instruction": "Implement slug.slugify",
         "depends_on": ["t1"]},
    ]}],
    "testing": [files("test_slug.py", TESTS)],
    "code": [files("slug.py", BUGGY), files("slug.py", FIXED)],
    "critic": [OK, OK, OK],
}


def _finding(source: str, quote: str) -> dict:
    return {"findings": [{"claim": quote, "source_id": source, "quote": quote}]}


RESEARCH = {
    "supervisor": [{"tasks": [
        {"id": "r1", "agent": "research", "instruction": "Find the cache savings"},
        {"id": "r2", "agent": "research", "instruction": "Find the cache risks"},
        {"id": "w1", "agent": "writer", "instruction": "Write the recommendation",
         "depends_on": ["r1", "r2"]},
    ]}],
    "research:r1": [_finding("S1", "the cache answered 31% of support questions")],
    "research:r2": [
        _finding("S2", "cached answers were wrong in most cases"),  # fabricated on purpose
        _finding("S2", "4 of 200 cached answers were out of date"),
    ],
    "writer": [{"report": (
        "# Semantic cache recommendation\n\n"
        "In the pilot, the cache answered 31% of support questions [S1].\n\n"
        "Staleness is the main risk: 4 of 200 cached answers were out of date [S2].")}],
    "critic": [OK, OK, OK, OK],
}
