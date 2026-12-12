#!/usr/bin/env python3
"""Deterministic first-pass Markdown -> NeurIPS LaTeX converter.

Usage: python3 conv.py [report.md] [-o latex/report.tex] [--citations citations.txt]

Writes report.tex and references.bib into the output folder and prints any
citation URLs that have no entry in citations.txt yet.
"""

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL_PATTERN = r"https?://[^\s<>\[\]()]+"
URL_RE = re.compile(URL_PATTERN)
TRAILING_URL_PUNCT = ".,;:!?'\""

BOLD_OPEN, BOLD_CLOSE = "\ue000", "\ue001"
EMPH_OPEN, EMPH_CLOSE = "\ue002", "\ue003"
PLACEHOLDER = "\ue010{}\ue011"
PLACEHOLDER_RE = re.compile("\ue010(\\d+)\ue011")

LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "%": r"\%",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
LATEX_ESCAPE_RE = re.compile("|".join(re.escape(c) for c in LATEX_ESCAPES))

HEADING_COMMANDS = {2: "section", 3: "subsection", 4: "subsubsection", 5: "paragraph", 6: "subparagraph"}


def escape_latex(text: str) -> str:
    return LATEX_ESCAPE_RE.sub(lambda m: LATEX_ESCAPES[m.group()], text)


def escape_url(url: str) -> str:
    return url.replace("\\", "/").replace("%", r"\%").replace("#", r"\#").replace("{", "").replace("}", "")


def normalize_url(url: str) -> str:
    url = url.strip().rstrip(TRAILING_URL_PUNCT).rstrip("/")
    url = re.sub(r"^http://", "https://", url)
    url = re.sub(r"^https://www\.", "https://", url)
    arxiv = re.match(r"https://arxiv\.org/(?:abs|pdf|html)/([^?#]+?)(?:v\d+)?(?:\.pdf)?$", url)
    if arxiv:
        return f"https://arxiv.org/abs/{arxiv.group(1)}"
    return url


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")



@dataclass
class BibEntry:
    key: str
    urls: list
    raw: str


def load_citations(path: Path) -> list:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    entries = []
    for match in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,", text):
        start = match.start()
        depth, i = 0, text.index("{", start)
        while i < len(text):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        raw = text[start : i + 1]
        urls = re.findall(r"\b(?:url|aliases)\s*=\s*[{\"]([^}\"]+)[}\"]", raw, flags=re.IGNORECASE)
        flat = [normalize_url(u) for group in urls for u in re.split(r"[\s,]+", group) if u]
        entries.append(BibEntry(match.group(1), flat, raw))
    return entries


class CitationResolver:
    def __init__(self, entries: list):
        self.by_url = {url: e for e in entries for url in e.urls}
        self.by_key = {e.key: e for e in entries}
        self.used = []
        self.missing = []

    def is_citation_item(self, item: str) -> bool:
        return bool(URL_RE.fullmatch(item)) or item in self.by_key

    def render(self, items: list) -> str:
        keys, missing = [], []
        for item in items:
            entry = self.by_key.get(item) or self.by_url.get(normalize_url(item))
            if entry:
                keys.append(entry.key)
                if entry not in self.used:
                    self.used.append(entry)
            else:
                missing.append(item)
                if item not in self.missing:
                    self.missing.append(item)
        parts = []
        if keys:
            parts.append(r"\citep{" + ",".join(keys) + "}")
        parts += [r"\missingcite{" + escape_url(m) + "}" for m in missing]
        return "~".join(parts)



class InlineConverter:
    def __init__(self, resolver: CitationResolver, footnotes: dict):
        self.resolver = resolver
        self.footnotes = footnotes
        self.stash = []

    def _protect(self, latex: str) -> str:
        self.stash.append(latex)
        return PLACEHOLDER.format(len(self.stash) - 1)

    def _restore(self, text: str) -> str:
        while PLACEHOLDER_RE.search(text):
            text = PLACEHOLDER_RE.sub(lambda m: self.stash[int(m.group(1))], text)
        return text

    def convert(self, text: str) -> str:
        text = re.sub(r"<!--.*?-->", "", text)
        text = re.sub(r"(`+)(.+?)\1", lambda m: self._protect(self._code(m.group(2).strip())), text)
        text = re.sub(r"\$\$(.+?)\$\$", lambda m: self._protect(r"\[" + m.group(1).strip() + r"\]"), text)
        text = re.sub(r"\\\((.+?)\\\)", lambda m: self._protect("$" + m.group(1) + "$"), text)
        text = re.sub(r"(?<![\\$])\$(?=\S)([^$\n]+?)(?<=\S)(?<!\\)\$(?!\d)", lambda m: self._protect("$" + m.group(1) + "$"), text)
        text = re.sub(r"\\([\\`*_{}\[\]()#+\-.!|$&%~^<>\"])", lambda m: self._protect(escape_latex(m.group(1))), text)
        text = re.sub(r"\[\^([^\]]+)\]", self._footnote, text)
        text = re.sub(r"!\[([^\]]*)\]\(([^)\s]+)[^)]*\)", lambda m: self._protect(self._inline_image(m)), text)
        text = re.sub(r"\[([^\[\]]+)\]\(([^)\s]+)[^)]*\)", self._link, text)
        text = re.sub(r"<(" + URL_PATTERN + r")>", lambda m: self._protect(r"\url{" + escape_url(m.group(1)) + "}"), text)
        text = re.sub(r"\[([^\[\]]+)\](?!\()", self._citation, text)
        text = URL_RE.sub(self._bare_url, text)
        text = self._emphasis(text)
        text = re.sub(r'"([^"\n]*)"', "\ue020\\1\ue021", text)
        text = escape_latex(text)
        text = text.replace("\ue020", "``").replace("\ue021", "''")
        text = text.replace(BOLD_OPEN, r"\textbf{").replace(EMPH_OPEN, r"\emph{")
        text = text.replace(BOLD_CLOSE, "}").replace(EMPH_CLOSE, "}")
        return self._restore(text)

    def _code(self, code: str) -> str:
        return r"\texttt{" + escape_latex(code) + "}"

    def _footnote(self, m) -> str:
        body = self.footnotes.get(m.group(1))
        if body is None:
            return m.group(0)
        return self._protect(r"\footnote{" + InlineConverter(self.resolver, self.footnotes).convert(body) + "}")

    def _inline_image(self, m) -> str:
        return r"\includegraphics[width=\linewidth]{" + m.group(2) + "}"

    def _link(self, m) -> str:
        label, url = m.group(1), m.group(2)
        inner = InlineConverter(self.resolver, self.footnotes).convert(label)
        return self._protect(r"\href{" + escape_url(url) + "}{" + inner + "}")

    def _citation(self, m) -> str:
        items = [s.strip() for s in re.split(r"[,;]", m.group(1)) if s.strip()]
        if items and all(self.resolver.is_citation_item(i) for i in items):
            return self._protect(self.resolver.render(items))
        return m.group(0)

    def _bare_url(self, m) -> str:
        url = m.group(0)
        trailing = ""
        while url and url[-1] in TRAILING_URL_PUNCT:
            trailing = url[-1] + trailing
            url = url[:-1]
        return self._protect(r"\url{" + escape_url(url) + "}") + trailing

    def _emphasis(self, text: str) -> str:
        text = re.sub(r"\*\*\*(?=\S)(.+?)(?<=\S)\*\*\*", BOLD_OPEN + EMPH_OPEN + r"\1" + EMPH_CLOSE + BOLD_CLOSE, text)
        text = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", BOLD_OPEN + r"\1" + BOLD_CLOSE, text)
        text = re.sub(r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)", BOLD_OPEN + r"\1" + BOLD_CLOSE, text)
        text = re.sub(r"(?<![*\w])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![*\w])", EMPH_OPEN + r"\1" + EMPH_CLOSE, text)
        text = re.sub(r"(?<!\w)_(?=[^\s_])(.+?)(?<=[^\s_])_(?!\w)", EMPH_OPEN + r"\1" + EMPH_CLOSE, text)
        text = re.sub(r"~~(?=\S)(.+?)(?<=\S)~~", r"\1", text)
        return text



LIST_ITEM_RE = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")
TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
HR_RE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
FOOTNOTE_DEF_RE = re.compile(r"^\[\^([^\]]+)\]:\s*(.*)$")
IMAGE_LINE_RE = re.compile(r"^\s*!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"([^\"]*)\")?\)\s*$")
AUTHOR_RE = re.compile(r"\s*([^,(]+?)\s*\(\s*([^()\s]+@[^()\s]+)\s*\)\s*,?")


@dataclass
class Document:
    title: str = ""
    authors: list = field(default_factory=list)
    author_notes: list = field(default_factory=list)
    abstract: list = field(default_factory=list)
    body: list = field(default_factory=list)
    has_appendix: bool = False


class Converter:
    def __init__(self, md_text: str, resolver: CitationResolver, md_dir: Path, out_dir: Path):
        self.lines = md_text.splitlines()
        self.resolver = resolver
        self.md_dir = md_dir
        self.out_dir = out_dir
        self.footnotes = self._collect_footnotes()
        self.doc = Document()

    def inline(self, text: str) -> str:
        return InlineConverter(self.resolver, self.footnotes).convert(text)

    def _collect_footnotes(self) -> dict:
        notes, kept = {}, []
        i = 0
        while i < len(self.lines):
            m = FOOTNOTE_DEF_RE.match(self.lines[i])
            if not m:
                kept.append(self.lines[i])
                i += 1
                continue
            body = [m.group(2)]
            i += 1
            while i < len(self.lines) and self.lines[i].startswith(("    ", "\t")):
                body.append(self.lines[i].strip())
                i += 1
            notes[m.group(1)] = " ".join(body)
        self.lines = kept
        return notes

    def run(self) -> Document:
        i = self._front_matter()
        target = self.doc.body
        appendix_started = False
        while i < len(self.lines):
            line = self.lines[i]
            heading = HEADING_RE.match(line)
            if heading and len(heading.group(1)) >= 2:
                level, text = len(heading.group(1)), heading.group(2)
                lowered = text.strip().lower()
                if level == 2 and lowered == "abstract":
                    target = self.doc.abstract
                    i += 1
                    continue
                target = self.doc.body
                if level == 2 and lowered.startswith("appendi") and not appendix_started:
                    appendix_started = True
                    self.doc.has_appendix = True
                    target.append("%%APPENDIX%%")
                if level == 2 and lowered in ("acknowledgments", "acknowledgements"):
                    target.append("%%ACK%%")
                    i += 1
                    continue
                command = HEADING_COMMANDS[level]
                target.append("")
                target.append(f"\\{command}{{{self.inline(text)}}}")
                if level <= 4:
                    target.append(f"\\label{{sec:{slugify(text)}}}")
                i += 1
                continue
            i = self._block(i, target)
        self._close_ack()
        return self.doc

    def _close_ack(self):
        body = self.doc.body
        if "%%ACK%%" not in body:
            return
        start = body.index("%%ACK%%")
        end = start + 1
        while end < len(body) and not re.match(r"\\(section|subsection)\{", body[end]) and body[end] != "%%APPENDIX%%":
            end += 1
        while end > start + 1 and body[end - 1] == "":
            end -= 1
        while start + 1 < end and body[start + 1] == "":
            del body[start + 1]
            end -= 1
        body[start] = r"\begin{ack}"
        body.insert(end, r"\end{ack}")

    def _front_matter(self) -> int:
        i = 0
        while i < len(self.lines) and not self.lines[i].strip():
            i += 1
        heading = HEADING_RE.match(self.lines[i]) if i < len(self.lines) else None
        if not heading or len(heading.group(1)) != 1:
            return i
        self.doc.title = self.inline(heading.group(2))
        i += 1
        while i < len(self.lines) and not HEADING_RE.match(self.lines[i]):
            line = self.lines[i].strip()
            i += 1
            if not line:
                continue
            authors = AUTHOR_RE.findall(line)
            if authors and AUTHOR_RE.sub("", line).strip() == "":
                self.doc.authors += authors
            else:
                self.doc.author_notes.append(line)
        return i

    def _block(self, i: int, out: list) -> int:
        line = self.lines[i]
        stripped = line.strip()
        if not stripped:
            if out and out[-1] != "":
                out.append("")
            return i + 1
        if stripped.startswith("<!--"):
            return self._html_comment(i, out)
        if stripped.startswith(("```", "~~~")):
            return self._fenced_code(i, out)
        if stripped.startswith("$$") and not (len(stripped) > 4 and stripped.endswith("$$")):
            return self._display_math(i, out)
        if stripped.startswith("$$"):
            out.append(r"\[")
            out.append(stripped[2:-2].strip())
            out.append(r"\]")
            return i + 1
        if HR_RE.match(line):
            out.append(r"\medskip")
            return i + 1
        image = IMAGE_LINE_RE.match(line)
        if image:
            return self._figure(image, out, i)
        if "|" in line and i + 1 < len(self.lines) and TABLE_SEP_RE.match(self.lines[i + 1]):
            return self._table(i, out)
        if LIST_ITEM_RE.match(line):
            return self._list(i, out)
        if stripped.startswith(">"):
            return self._quote(i, out)
        return self._paragraph(i, out)

    def _html_comment(self, i: int, out: list) -> int:
        text = []
        while i < len(self.lines):
            text.append(self.lines[i])
            i += 1
            if "-->" in text[-1]:
                break
        body = "\n".join(text).replace("<!--", "").replace("-->", "").strip()
        out += ["% " + l for l in body.splitlines()]
        return i

    def _fenced_code(self, i: int, out: list) -> int:
        fence = self.lines[i].strip()[:3]
        i += 1
        out.append(r"\begin{verbatim}")
        while i < len(self.lines) and not self.lines[i].strip().startswith(fence):
            out.append(self.lines[i])
            i += 1
        out.append(r"\end{verbatim}")
        return i + 1

    def _display_math(self, i: int, out: list) -> int:
        first = self.lines[i].strip()[2:].strip()
        body = [first] if first else []
        i += 1
        while i < len(self.lines) and "$$" not in self.lines[i]:
            body.append(self.lines[i].rstrip())
            i += 1
        if i < len(self.lines):
            tail = self.lines[i].split("$$")[0].strip()
            if tail:
                body.append(tail)
        out.append(r"\[")
        out += body
        out.append(r"\]")
        return i + 1

    def _figure(self, image, out: list, i: int) -> int:
        caption, src = image.group(1), image.group(2)
        if not re.match(r"https?://", src):
            src = os.path.relpath((self.md_dir / src).resolve(), self.out_dir)
        out += [
            r"\begin{figure}[htbp]",
            r"  \centering",
            r"  \includegraphics[width=\linewidth]{" + src + "}",
        ]
        if caption:
            out.append(r"  \caption{" + self.inline(caption) + "}")
            out.append(r"  \label{fig:" + slugify(Path(src).stem) + "}")
        out.append(r"\end{figure}")
        return i + 1

    def _split_row(self, row: str) -> list:
        row = row.strip()
        if row.startswith("|"):
            row = row[1:]
        if row.endswith("|") and not row.endswith(r"\|"):
            row = row[:-1]
        return [c.strip() for c in re.split(r"(?<!\\)\|", row)]

    def _table(self, i: int, out: list) -> int:
        caption = None
        while out and out[-1] == "" and len(out) > 1 and out[-2].startswith("%%TABLECAPTION%%"):
            out.pop()
        if out and out[-1].startswith("%%TABLECAPTION%%"):
            caption = out.pop()[len("%%TABLECAPTION%%"):]
        header = self._split_row(self.lines[i])
        aligns = []
        for cell in self._split_row(self.lines[i + 1]):
            left, right = cell.startswith(":"), cell.endswith(":")
            aligns.append("c" if left and right else "r" if right else "l")
        i += 2
        rows = []
        while i < len(self.lines) and "|" in self.lines[i] and self.lines[i].strip():
            rows.append(self._split_row(self.lines[i]))
            i += 1
        j = i
        while j < len(self.lines) and not self.lines[j].strip():
            j += 1
        if caption is None and j < len(self.lines) and re.match(r"^\s*Table:\s*", self.lines[j]):
            caption = re.sub(r"^\s*Table:\s*", "", self.lines[j])
            i = j + 1
        out.append(r"\begin{table}[htbp]")
        if caption:
            out.append(r"  \caption{" + self.inline(caption) + "}")
            out.append(r"  \label{tab:" + slugify(caption)[:40] + "}")
        out.append(r"  \centering")
        out.append(r"  \begin{tabular}{" + "".join(aligns) + "}")
        out.append(r"    \toprule")
        out.append("    " + " & ".join(self.inline(c) for c in header) + r" \\")
        out.append(r"    \midrule")
        for row in rows:
            row = (row + [""] * len(aligns))[: len(aligns)]
            out.append("    " + " & ".join(self.inline(c) for c in row) + r" \\")
        out.append(r"    \bottomrule")
        out.append(r"  \end{tabular}")
        out.append(r"\end{table}")
        return i

    def _list(self, i: int, out: list) -> int:
        stack = []
        while i < len(self.lines):
            line = self.lines[i]
            m = LIST_ITEM_RE.match(line)
            if m:
                indent = len(m.group(1).expandtabs(4))
                env = "enumerate" if m.group(2)[0].isdigit() else "itemize"
                while stack and indent < stack[-1][0]:
                    out.append(f"\\end{{{stack.pop()[1]}}}")
                if not stack or indent > stack[-1][0]:
                    stack.append((indent, env))
                    out.append(f"\\begin{{{env}}}")
                elif stack[-1][1] != env:
                    out.append(f"\\end{{{stack.pop()[1]}}}")
                    stack.append((indent, env))
                    out.append(f"\\begin{{{env}}}")
                out.append(r"\item " + self.inline(m.group(3)))
                i += 1
                continue
            if line.strip() and line.startswith((" ", "\t")):
                out[-1] += " " + self.inline(line.strip())
                i += 1
                continue
            if not line.strip() and i + 1 < len(self.lines) and (
                LIST_ITEM_RE.match(self.lines[i + 1]) or self.lines[i + 1].startswith(("  ", "\t"))
            ):
                i += 1
                continue
            break
        while stack:
            out.append(f"\\end{{{stack.pop()[1]}}}")
        return i

    def _quote(self, i: int, out: list) -> int:
        text = []
        while i < len(self.lines) and self.lines[i].strip().startswith(">"):
            text.append(self.lines[i].strip()[1:].strip())
            i += 1
        out.append(r"\begin{quote}")
        out.append(self.inline(" ".join(t for t in text if t)))
        out.append(r"\end{quote}")
        return i

    def _paragraph(self, i: int, out: list) -> int:
        text = []
        while i < len(self.lines):
            line = self.lines[i]
            stripped = line.strip()
            if not stripped or HEADING_RE.match(line) or stripped.startswith(("```", "~~~", "$$", ">", "<!--")):
                break
            if LIST_ITEM_RE.match(line) or IMAGE_LINE_RE.match(line) or HR_RE.match(line):
                break
            if "|" in line and i + 1 < len(self.lines) and TABLE_SEP_RE.match(self.lines[i + 1]):
                break
            text.append(stripped)
            i += 1
        joined = " ".join(text)
        caption = re.match(r"^Table:\s*(.*)$", joined)
        if caption and self._next_nonblank_is_table(i):
            out.append("%%TABLECAPTION%%" + caption.group(1))
            return i
        out.append(self.inline(joined))
        return i

    def _next_nonblank_is_table(self, i: int) -> bool:
        while i < len(self.lines) and not self.lines[i].strip():
            i += 1
        return i + 1 < len(self.lines) and "|" in self.lines[i] and bool(TABLE_SEP_RE.match(self.lines[i + 1]))



def render_author(name: str, email: str, inline) -> str:
    marker = re.search(r"[*†‡§]+$", name)
    clean = name[: marker.start()].strip() if marker else name.strip()
    sup = r"\textsuperscript{" + marker.group() + "}" if marker else ""
    return f"  {inline(clean)}{sup} \\\\\n  \\texttt{{{escape_latex(email)}}}"


def render_note(note: str, inline) -> str:
    marker = re.match(r"^([*†‡§]+)\s*(.*)$", note)
    if marker:
        return r"\textsuperscript{" + marker.group(1) + "}" + inline(marker.group(2))
    return inline(note)


def build_tex(doc: Document, converter: Converter, style_option: str, has_bib: bool) -> str:
    inline = converter.inline
    authors = "\n  \\And\n".join(render_author(n, e, inline) for n, e in doc.authors)
    notes = ""
    if doc.author_notes:
        rendered = " ".join(render_note(n, inline) for n in doc.author_notes)
        notes = "{\\renewcommand{\\thefootnote}{}\\footnotetext{" + rendered + "}}\n"

    body = "\n".join(collapse_blank_lines(doc.body)).strip("\n")
    bibliography = "\\bibliographystyle{plainnat}\n\\bibliography{references}\n" if has_bib else ""
    if doc.has_appendix:
        body = body.replace("%%APPENDIX%%", bibliography + "\n\\newpage\n\\appendix", 1)
        bibliography = ""
    abstract = "\n".join(collapse_blank_lines(doc.abstract)).strip("\n")

    option = f"[{style_option}]" if style_option else ""
    return f"""\\documentclass{{article}}

\\PassOptionsToPackage{{numbers, compress}}{{natbib}}
\\usepackage{option}{{neurips_2026}}

\\usepackage[utf8]{{inputenc}}
\\usepackage[T1]{{fontenc}}
\\usepackage{{hyperref}}
\\usepackage{{url}}
\\usepackage{{booktabs}}
\\usepackage{{amsmath}}
\\usepackage{{amssymb}}
\\usepackage{{nicefrac}}
\\usepackage{{microtype}}
\\usepackage{{xcolor}}
\\usepackage{{graphicx}}

\\newcommand{{\\missingcite}}[1]{{\\textcolor{{red}}{{[missing citation: \\url{{#1}}]}}}}

\\title{{{doc.title}}}

\\author{{%
{authors}
}}

\\begin{{document}}

\\maketitle
{notes}
\\begin{{abstract}}
{abstract}
\\end{{abstract}}

{body}

{bibliography}
\\end{{document}}
"""


def collapse_blank_lines(lines: list) -> list:
    result = []
    for line in lines:
        if line == "" and result and result[-1] == "":
            continue
        result.append(line)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("markdown", nargs="?", default=str(HERE.parent / "report.md"))
    parser.add_argument("-o", "--output", default=str(HERE.parent / "latex" / "report.tex"))
    parser.add_argument("--citations", default=str(HERE / "citations.txt"))
    parser.add_argument("--style-option", default="preprint", help="neurips_2026 option: preprint, final, main, ... ('' for none)")
    args = parser.parse_args()

    md_path, out_path = Path(args.markdown).resolve(), Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    resolver = CitationResolver(load_citations(Path(args.citations)))
    converter = Converter(md_path.read_text(encoding="utf-8"), resolver, md_path.parent, out_path.parent)
    doc = converter.run()

    bib_path = out_path.parent / "references.bib"
    bib_path.write_text("\n\n".join(e.raw for e in resolver.used) + "\n", encoding="utf-8")
    out_path.write_text(build_tex(doc, converter, args.style_option, bool(resolver.used)), encoding="utf-8")

    print(f"wrote {out_path}")
    print(f"wrote {bib_path} ({len(resolver.used)} entries)")
    if resolver.missing:
        print(f"\nMISSING CITATIONS ({len(resolver.missing)}): add these to {args.citations}")
        for url in resolver.missing:
            print(f"  {url}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
