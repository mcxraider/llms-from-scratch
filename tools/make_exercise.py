"""Generate exercise files in the repo tree from reference solutions in solutions/.

solutions/<path>.py  ->  <path>.py, with every TODO region blanked out:

    # >>> TODO 1: Instruction sentence.
    #     Shapes: ... (comment lines directly under the marker are kept)
    <reference code, replaced by `raise NotImplementedError("TODO 1: ...")`>
    # <<< TODO 1

A target that already has content is never overwritten (it may hold your work) unless --force.

Usage:
    python tools/make_exercise.py <path>...           # paths under solutions/ or their repo-tree twins
    python tools/make_exercise.py --check <path>...   # validate markers; exit 1 if a target is missing or differs
    python tools/make_exercise.py --force <path>...   # overwrite targets that have content
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOLUTIONS = ROOT / "solutions"

OPEN = re.compile(r"^(?P<indent>\s*)# >>> TODO (?P<n>\d+): (?P<text>\S.*?)\s*$")
CLOSE = re.compile(r"^\s*# <<< TODO (?P<n>\d+)\s*$")


class MarkerError(Exception):
    pass


def header(rel: Path) -> str:
    return f"# Exercise generated from solutions/{rel.as_posix()} by tools/make_exercise.py. Fill in the TODOs.\n"


def blank_out(source: str, filename: str) -> str:
    out = []
    lines = source.splitlines(keepends=True)
    expected = 1
    i = 0
    while i < len(lines):
        line = lines[i]
        if CLOSE.match(line):
            raise MarkerError(f"{filename}:{i + 1}: closing marker without an opening marker")
        m = OPEN.match(line)
        if not m:
            out.append(line)
            i += 1
            continue

        n, indent, text = int(m["n"]), m["indent"], m["text"]
        if n != expected:
            raise MarkerError(f"{filename}:{i + 1}: expected TODO {expected}, found TODO {n}")
        if not indent:
            raise MarkerError(f"{filename}:{i + 1}: TODO {n} is at module level; put it inside a function")
        expected += 1
        start = i
        out.append(line)
        i += 1

        # Keep the contiguous comment lines directly under the opening marker.
        while i < len(lines) and lines[i].strip().startswith("#") and not CLOSE.match(lines[i]) and not OPEN.match(lines[i]):
            out.append(lines[i])
            i += 1

        has_code = False
        while i < len(lines) and not CLOSE.match(lines[i]):
            if OPEN.match(lines[i]):
                raise MarkerError(f"{filename}:{i + 1}: TODO regions cannot nest (inside TODO {n})")
            if lines[i].strip() and not lines[i].strip().startswith("#"):
                has_code = True
            i += 1
        if i == len(lines):
            raise MarkerError(f"{filename}:{start + 1}: TODO {n} has no closing '# <<< TODO {n}'")
        if int(CLOSE.match(lines[i])["n"]) != n:
            raise MarkerError(f"{filename}:{i + 1}: closing marker does not match TODO {n}")
        if not has_code:
            raise MarkerError(f"{filename}:{start + 1}: TODO {n} contains no reference code")

        msg = f"TODO {n}: {text}".replace("\\", "\\\\").replace('"', '\\"')
        out.append(f'{indent}raise NotImplementedError("{msg}")\n')
        out.append(lines[i])
        i += 1

    if expected == 1:
        raise MarkerError(f"{filename}: no TODO markers found (code with no blanks belongs in the repo tree, not solutions/)")
    return "".join(out)


def find_solutions(paths):
    for raw in paths:
        p = Path(raw).resolve()
        if not p.is_relative_to(SOLUTIONS):
            # Accept a repo-tree path and map it to its solutions/ twin.
            p = SOLUTIONS / p.relative_to(ROOT)
        if p.is_file() and p.suffix == ".py":
            yield p
        elif p.is_dir():
            yield from sorted(p.rglob("*.py"))
        else:
            raise SystemExit(f"no solution file or directory at {p.relative_to(ROOT)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate only; write nothing")
    mode.add_argument("--force", action="store_true", help="overwrite targets that already have content")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args(argv)

    failed = False
    for sol in find_solutions(args.paths):
        rel = sol.relative_to(SOLUTIONS)
        target = ROOT / rel
        try:
            generated = header(rel) + blank_out(sol.read_text(), f"solutions/{rel}")
        except MarkerError as e:
            print(f"ERROR   {e}", file=sys.stderr)
            failed = True
            continue

        current = target.read_text() if target.exists() else ""
        if args.check:
            if not current.strip():
                print(f"MISSING {rel}", file=sys.stderr)
                failed = True
            elif current != generated:
                print(f"DIFFERS {rel} (stale, or already edited by the learner)", file=sys.stderr)
                failed = True
            else:
                print(f"ok      {rel}")
        elif current.strip() and current != generated and not args.force:
            print(f"SKIP    {rel} (has content; --force overwrites it)", file=sys.stderr)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(generated)
            print(f"wrote   {rel}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
