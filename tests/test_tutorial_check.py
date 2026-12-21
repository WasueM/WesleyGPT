# Wesley wrote this
from wesley.tutorial.check import compare

UPSTREAM = '''
"""Module docstring."""
import torch

SIZE = 4  # a comment

def add(a, b):
    """Adds."""
    return a + b

class Box:
    def __init__(self, n):
        self.n = n

    def double(self):
        return self.n * 2
'''


def statuses(results):
    return {r.name: r.status for r in results}


def test_same_code_with_different_comments_and_docstrings_matches():
    mine = '''
import torch
SIZE = 4   # my own words
def add(a, b):
    # I explain it my way
    return a + b
class Box:
    """My docstring."""
    def __init__(self, n):
        self.n = n
    def double(self):
        return self.n * 2
'''
    assert set(statuses(compare(UPSTREAM, mine)).values()) == {"match"}


def test_typo_inside_a_function_is_reported_with_both_versions():
    mine = UPSTREAM.replace("return a + b", "return a - b")
    result = {r.name: r for r in compare(UPSTREAM, mine)}["add"]
    assert result.status == "differs"
    assert "a + b" in result.diff and "a - b" in result.diff


def test_methods_are_checked_one_by_one():
    mine = UPSTREAM.replace("self.n * 2", "self.n * 3")
    found = statuses(compare(UPSTREAM, mine))
    assert found["Box.double"] == "differs"
    assert found["Box.__init__"] == "match"


def test_pieces_not_yet_typed_are_listed_as_todo():
    mine = "import torch\nSIZE = 4\n"
    found = statuses(compare(UPSTREAM, mine))
    assert found["add"] == "todo" and found["Box.double"] == "todo"


def test_your_own_additions_are_listed_as_extra():
    mine = UPSTREAM + "\ndef helper():\n    return 1\n"
    assert statuses(compare(UPSTREAM, mine))["helper"] == "extra"


def test_a_changed_constant_is_reported_by_name():
    mine = UPSTREAM.replace("SIZE = 4", "SIZE = 8")
    assert statuses(compare(UPSTREAM, mine))["SIZE"] == "differs"


def test_mid_file_explanation_strings_are_treated_as_comments():
    upstream = UPSTREAM + '''
"""
A section explanation written as a bare string, between definitions.
"""

def sub(a, b):
    return a - b
'''
    mine = UPSTREAM + '''
def sub(a, b):
    return a - b
'''
    assert set(statuses(compare(upstream, mine)).values()) == {"match"}
