"""Shared TeX escaping for synthetic exports and thesis print layouts."""

_TEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    # Analysis labels carry these; the thesis preamble declares no Unicode maps.
    "\u03bb": r"$\lambda$",
    "\u2212": r"$-$",
}


def tex_escape(text: str) -> str:
    return "".join(_TEX_ESCAPES.get(char, char) for char in text)
