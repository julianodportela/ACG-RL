#!/usr/bin/env python3
"""Word-for-word comparison of report.md against the generated report.tex.

Both files are reduced to a stream of words, punctuation, math and citation
tokens with all formatting stripped, then diffed. Exit code 0 means the words
match exactly; 1 means there are differences to review.

Usage: python3 integrity-check.py [report.md] [latex/report.tex] [--context N]
"""

import argparse
import difflib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CITE = "⟦CITE⟧"
URL_RE = re.compile(r"https?://[^\s<>\[\]()]+")
TOKEN_RE = re.compile(r"⟦[^⟧]*⟧|\w+(?:['’-]\w+)*|[^\w\s]")


class Stash:
    def __init__(self):
        self.items = []

    def put(self, kind: str, content: str) -> str:
        compact = re.sub(r"\s+", "", content)
        self.items.append(f"⟦{kind}:{compact}⟧")
        return f" \ue010{len(self.items) - 1}\ue011 "

    def restore(self, text: str) -> str:
        return re.sub("\ue010(\\d+)\ue011", lambda m: self.items[int(m.group(1))], text)


def normalize_common(text: str) -> str:
    text = text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    text = text.replace("—", "---").replace("–", "--").replace("\u00a0", " ")
    text = text.replace("*", " ")
    return text


def citation_keys(path: Path) -> set:
    if not path.exists():
        return set()
    return set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", path.read_text(encoding="utf-8")))


def markdown_words(md: str, keys: set) -> list:
    stash = Stash()
    md = re.sub(r"<!--.*?-->", " ", md, flags=re.DOTALL)
    md = re.sub(r"\(\s*([^()\s]+@[^()\s]+)\s*\)\s*,?", r" \1 ", md)

    footnotes = {}

    def take_footnote(m):
        footnotes[m.group(1)] = m.group(2)
        return ""

    md = re.sub(r"^\[\^([^\]]+)\]:\s*(.*(?:\n(?: {4}|\t).*)*)", take_footnote, md, flags=re.MULTILINE)
    for _ in range(3):
        md = re.sub(r"\[\^([^\]]+)\]", lambda m: " " + footnotes.get(m.group(1), m.group(0)) + " ", md)

    md = re.sub(r"^(```|~~~).*?\n(.*?)^\1\s*$", lambda m: stash.put("CODE", m.group(2)), md, flags=re.DOTALL | re.MULTILINE)
    md = re.sub(r"(`+)(.+?)\1", lambda m: " " + m.group(2).strip() + " ", md)
    md = re.sub(r"\$\$(.+?)\$\$", lambda m: stash.put("MATH", m.group(1)), md, flags=re.DOTALL)
    md = re.sub(r"\\\((.+?)\\\)", lambda m: stash.put("MATH", m.group(1)), md)
    md = re.sub(r"(?<![\\$])\$(?=\S)([^$\n]+?)(?<=\S)(?<!\\)\$(?!\d)", lambda m: stash.put("MATH", m.group(1)), md)
    md = re.sub(r"\\([\\`*_{}\[\]()#+\-.!|$&%~^<>\"])", r"\1", md)

    md = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r" \1 ", md)
    md = re.sub(r"\[([^\[\]]+)\]\([^)]*\)", r" \1 ", md)
    md = re.sub(r"<(https?://[^>]+)>", r" \1 ", md)

    def citation(m):
        items = [s.strip() for s in re.split(r"[,;]", m.group(1)) if s.strip()]
        if items and all(URL_RE.fullmatch(i) or i in keys for i in items):
            return f" {CITE} "
        return m.group(0)

    md = re.sub(r"\[([^\[\]]+)\](?!\()", citation, md)

    md = re.sub(r"^\s{0,3}#{1,6}\s+", " ", md, flags=re.MULTILINE)
    md = re.sub(r"\s#+\s*$", " ", md, flags=re.MULTILINE)
    md = re.sub(r"^\s*([-*_])(\s*\1){2,}\s*$", " ", md, flags=re.MULTILINE)
    md = re.sub(r"^\s*>\s?", " ", md, flags=re.MULTILINE)
    md = re.sub(r"^\s*([-*+]|\d+[.)])\s+", " ", md, flags=re.MULTILINE)
    md = re.sub(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$", " ", md, flags=re.MULTILINE)
    md = re.sub(r"^Table:\s*", " ", md, flags=re.MULTILINE)
    md = md.replace("|", " ")
    md = re.sub(r"(?<!\w)_+|_+(?!\w)", " ", md)
    md = md.replace("~~", " ")

    return tokenize(stash.restore(normalize_common(md)))


LATEX_DROP_WITH_ARGS = (
    "label", "ref", "eqref", "autoref", "cref", "Cref", "includegraphics", "bibliography",
    "bibliographystyle", "usepackage", "documentclass", "PassOptionsToPackage", "newcommand",
    "renewcommand", "vspace", "hspace", "setlength", "input", "include", "begin", "end",
    "newpage", "clearpage", "medskip", "bigskip", "smallskip", "maketitle", "appendix",
    "centering", "toprule", "midrule", "bottomrule", "cmidrule", "noindent", "item", "And",
    "AND", "par", "small", "footnotesize", "tiny", "large", "Large", "normalsize", "hline",
    "tableofcontents", "linewidth", "textwidth",
)

LATEX_UNESCAPE = [
    (r"\textbackslash{}", "\\"), (r"\textasciitilde{}", "~"), (r"\textasciicircum{}", "^"),
    (r"\&", "&"), (r"\%", "%"), (r"\$", "$"), (r"\#", "#"), (r"\_", "_"), (r"\{", "{"), (r"\}", "}"),
    ("``", '"'), ("''", '"'), (r"\ ", " "), (r"\,", " "), (r"\@", ""), (r"\-", ""), (r"\/", ""),
]


def balanced_arg(text: str, start: int):
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{" and (i == 0 or text[i - 1] != "\\"):
            depth += 1
        elif text[i] == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i], i + 1
    return text[start + 1 :], len(text)


def command_arg(tex: str, name: str):
    m = re.search(r"\\" + name + r"\s*(\[[^\]]*\])?\s*\{", tex)
    if not m:
        return ""
    return balanced_arg(tex, m.end() - 1)[0]


def latex_words(tex: str) -> list:
    stash = Stash()
    tex = re.sub(r"\\begin\{verbatim\}\n?(.*?)\\end\{verbatim\}", lambda m: stash.put("CODE", m.group(1)), tex, flags=re.DOTALL)
    tex = re.sub(r"\\verb(.)(.*?)\1", lambda m: stash.put("VERB", m.group(2)), tex)
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    title, authors = command_arg(tex, "title"), command_arg(tex, "author")
    body = tex.split(r"\begin{document}", 1)[-1].split(r"\end{document}", 1)[0]
    tex = title + "\n\n" + authors + "\n\n" + body
    math_envs = r"(equation|align|gather|multline|displaymath|eqnarray)\*?"
    tex = re.sub(r"\\begin\{" + math_envs + r"\}(.*?)\\end\{\1\*?\}", lambda m: stash.put("MATH", m.group(2)), tex, flags=re.DOTALL)
    tex = re.sub(r"\\\[(.*?)\\\]", lambda m: stash.put("MATH", m.group(1)), tex, flags=re.DOTALL)
    tex = re.sub(r"\\\((.*?)\\\)", lambda m: stash.put("MATH", m.group(1)), tex, flags=re.DOTALL)
    tex = re.sub(r"(?<!\\)\$(.+?)(?<!\\)\$", lambda m: stash.put("MATH", m.group(1)), tex, flags=re.DOTALL)

    tex = tex.replace(r"\begin{abstract}", " Abstract ").replace(r"\begin{ack}", " Acknowledgments ")
    tex = re.sub(r"(~?\\(cite[pt]?|citeauthor|citeyear|missingcite)\*?(\[[^\]]*\])*\{[^}]*\})+", f" {CITE} ", tex)
    tex = re.sub(r"\\url\{([^}]*)\}", lambda m: " " + m.group(1).replace(r"\%", "%").replace(r"\#", "#") + " ", tex)
    tex = re.sub(r"\\href\{[^}]*\}", " ", tex)
    tex = re.sub(r"\\(footnotetext|footnote|thanks)\*?(\[[^\]]*\])?", " ", tex)

    drop = "|".join(LATEX_DROP_WITH_ARGS)
    tex = re.sub(r"\\(" + drop + r")\b\*?(\[[^\]]*\])?((\{[^{}]*\})*)(\[[^\]]*\])?", " ", tex)
    tex = re.sub(r"\\\\(\[[^\]]*\])?", " ", tex)

    for escaped, plain in LATEX_UNESCAPE:
        tex = tex.replace(escaped, "\ue030" + str(LATEX_UNESCAPE.index((escaped, plain))) + "\ue031")
    tex = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", tex)
    tex = tex.replace("{", " ").replace("}", " ").replace("&", " ").replace("~", " ")
    tex = re.sub("\ue030(\\d+)\ue031", lambda m: LATEX_UNESCAPE[int(m.group(1))][1], tex)

    return tokenize(stash.restore(normalize_common(tex)))


def tokenize(text: str) -> list:
    return TOKEN_RE.findall(text)


def is_word(token: str) -> bool:
    return bool(re.match(r"\w", token)) or token.startswith("⟦")


def describe(tag: str, a: list, b: list) -> str:
    left, right = " ".join(a), " ".join(b)
    if tag == "delete":
        return f"  REMOVED from LaTeX : {left}"
    if tag == "insert":
        return f"  ADDED in LaTeX     : {right}"
    return f"  md   : {left}\n  tex  : {right}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("markdown", nargs="?", default=str(HERE.parent / "report.md"))
    parser.add_argument("latex", nargs="?", default=str(HERE.parent / "latex" / "report.tex"))
    parser.add_argument("--citations", default=str(HERE / "citations.txt"))
    parser.add_argument("--context", type=int, default=6, help="tokens of context around each change")
    parser.add_argument("--dump", action="store_true", help="print both token streams and exit")
    args = parser.parse_args()

    md_tokens = markdown_words(Path(args.markdown).read_text(encoding="utf-8"), citation_keys(Path(args.citations)))
    tex_tokens = latex_words(Path(args.latex).read_text(encoding="utf-8"))

    if args.dump:
        print("MD :", " ".join(md_tokens))
        print("\nTEX:", " ".join(tex_tokens))
        return 0

    matcher = difflib.SequenceMatcher(a=md_tokens, b=tex_tokens, autojunk=False)
    changes = [op for op in matcher.get_opcodes() if op[0] != "equal"]

    md_word_count = sum(map(is_word, md_tokens))
    changed_words = sum(
        max(sum(map(is_word, md_tokens[i1:i2])), sum(map(is_word, tex_tokens[j1:j2]))) for _, i1, i2, j1, j2 in changes
    )
    punctuation_only = [
        op for op in changes
        if not any(map(is_word, md_tokens[op[1]:op[2]])) and not any(map(is_word, tex_tokens[op[3]:op[4]]))
    ]

    print(f"markdown tokens : {len(md_tokens)} ({md_word_count} words)")
    print(f"latex tokens    : {len(tex_tokens)}")
    print(f"similarity      : {matcher.ratio():.4f}")
    print(f"change regions  : {len(changes)} ({len(punctuation_only)} punctuation-only)")
    print(f"words affected  : {changed_words}")

    if not changes:
        print("\nOK: wording is identical.")
        return 0

    print("\nDIFFERENCES (md -> tex):")
    for n, (tag, i1, i2, j1, j2) in enumerate(changes, 1):
        before = " ".join(md_tokens[max(0, i1 - args.context) : i1])
        after = " ".join(md_tokens[i2 : i2 + args.context])
        kind = "punctuation" if (tag, i1, i2, j1, j2) in punctuation_only else tag
        print(f"\n[{n}] {kind} at md token {i1}")
        print(f"  context: …{before} ⟨ ⟩ {after}…")
        print(describe(tag, md_tokens[i1:i2], tex_tokens[j1:j2]))
    return 1


if __name__ == "__main__":
    sys.exit(main())
