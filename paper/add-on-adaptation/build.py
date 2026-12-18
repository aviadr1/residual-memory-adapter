"""Write draft.md from draft.src.md and the saved results."""

from __future__ import annotations

from claims import HERE, render

NOTICE = (
    "<!-- Written by build.py from draft.src.md and the results files. "
    "Edit draft.src.md, then run build.py. -->\n\n"
)


def build() -> str:
    source = (HERE / "draft.src.md").read_text(encoding="utf-8")
    return NOTICE + render(source)[0]


if __name__ == "__main__":
    (HERE / "draft.md").write_text(build(), encoding="utf-8", newline="\n")
    print("wrote", HERE / "draft.md")
