"""Switch imports between the exercise code (repo tree) and the reference solutions (solutions/ tree).

With IMPL=solution (or after calling use_solutions()), importing any module that has a
counterpart under solutions/ loads the solution file instead, e.g.
`import components.attention.multi_head` loads solutions/components/attention/multi_head.py.
Modules without a counterpart (given code with no TODOs) load from the repo as usual.
"""

import importlib.abc
import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOLUTIONS = ROOT / "solutions"


class _SolutionFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        candidate = SOLUTIONS.joinpath(*fullname.split(".")).with_suffix(".py")
        if candidate.is_file():
            return importlib.util.spec_from_file_location(fullname, candidate)
        return None


def use_solutions():
    """Route imports to solutions/ for every module that has a solution file."""
    os.environ["IMPL"] = "solution"
    if not any(isinstance(f, _SolutionFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _SolutionFinder())


if os.environ.get("IMPL") == "solution":
    use_solutions()
