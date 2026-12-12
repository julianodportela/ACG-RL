---
name: md-to-latex
description: Convert writing/report.md into a NeurIPS-style LaTeX paper (writing/latex/report.tex) and check that no wording changed. Use when the user asks to convert their md file, report, or markdown into LaTeX or NeurIPS format.
---

# Markdown to NeurIPS LaTeX

The output must contain the user's words exactly as written in `report.md`.
Only formatting may differ. Course rules bar AI from writing this report, so a
changed word is a real problem, not a style choice.

All paths below are relative to the repo root.

| File | Role |
|---|---|
| `writing/report.md` | Source. Never edit it. |
| `writing/md-to-latex/conv.py` | Deterministic first pass. |
| `writing/md-to-latex/integrity-check.py` | Word-for-word diff of md vs tex. |
| `writing/md-to-latex/md-to-latex-notes.txt` | Memory: manual fixes to reapply each run. |
| `writing/md-to-latex/citations.txt` | Memory: BibTeX for every citation seen so far. |
| `writing/latex/` | Output: `report.tex`, `references.bib`, `report.pdf`, `neurips_2026.sty`. |

## Steps

### 1. Load memory

Read `md-to-latex-notes.txt` and `citations.txt` in full.

### 2. Run the converter

```bash
python3 writing/md-to-latex/conv.py
```

Exit code 2 means some citations have no entry in `citations.txt`. The script
prints those URLs.

`conv.py` overwrites `report.tex` every run. All manual fixes from earlier runs
are gone until step 4 reapplies them.

### 3. Resolve missing citations

The user cites with brackets of URLs: `[https://arxiv.org/abs/2402.03300]` or
`[url1, url2]`. For each URL that `conv.py` reported:

1. Get the real metadata. Never fill in authors, titles or years from memory.
   - arXiv: `curl -sSL "https://export.arxiv.org/api/query?id_list=<id>"`.
     It gives the title, every author, the first-version date, and
     `arxiv:journal_ref` / `arxiv:doi` when the paper was published.
   - Anything else: fetch the page, or search for it, and use the publisher's
     or the venue's own page.
2. If the paper appeared at a peer-reviewed venue (from `journal_ref`, the
   venue's site, or DBLP), cite the venue with `@inproceedings` and
   `booktitle`, or `@article` and `journal`. Otherwise use `@article` with
   `journal = {arXiv preprint arXiv:<id>}`.
3. Append the entry to `citations.txt`:

   ```bibtex
   @article{shao2024deepseekmath,
     title   = {{DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models}},
     author  = {Shao, Zhihong and Wang, Peiyi and Zhu, Qihao and others},
     journal = {arXiv preprint arXiv:2402.03300},
     year    = {2024},
     url     = {https://arxiv.org/abs/2402.03300}
   }
   ```

   - Key: first author's last name, year, first content word of the title, all lowercase.
   - Wrap the title in double braces so BibTeX keeps its capitals.
   - List every author up to 10. With more than 10, list the first 10, then `and others`.
   - `url` must be the URL the user wrote. For another spelling of the same paper,
     add `aliases = {url2 url3}`.
4. Run `conv.py` again. Repeat until it exits 0.

If you cannot confirm a paper's metadata, leave it out. The PDF then shows a red
"missing citation" marker. Tell the user which one it is.

### 4. Reapply saved fixes

For each `active` entry in `md-to-latex-notes.txt`, check whether its trigger
appears in the new `report.tex`. If it does, apply the fix and update the
entry's `last applied` date. If the trigger is gone, mark the entry
`retired (<reason>)`.

### 5. Review and fix the formatting

1. Read all of `writing/latex/report.tex`.
2. Compile it:

   ```bash
   cd writing/latex && latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
   ```

   If `neurips_2026.sty` is missing, get it from the "Paper template" zip linked
   on https://neurips.cc/Conferences/2026/CallForPapers.
3. Check `report.log` for errors, undefined references, and overfull boxes
   wider than about 10pt.
4. Look at each page: `sips -s format png report.pdf --out <scratch folder>/page.png`
   renders page 1. For later pages, split the PDF first or read the PDF directly.
5. Fix whatever looks wrong. Typical problems: float placement, table widths,
   long URLs or code breaking the margin, an appendix heading that repeats the
   word "Appendix" after LaTeX's own letter, math that `conv.py` escaped by
   mistake, and markdown it doesn't parse.

How to edit:

- Use the Edit tool with the smallest `old_string` that is unique. Never rewrite
  a paragraph or a whole file. Copying prose through your own output is how
  words drift.
- Change only markup: commands, environments, escapes, spacing, float options,
  and labels.
- Do not fix typos, grammar, or wording, even obvious ones. List them for the
  user instead.
- You may change `report.tex` only. Leave `report.md` alone. Do not edit `conv.py`
  unless the user asks.

### 6. Record new fixes

For each fix in step 5 that a future run will need again, add an entry to
`md-to-latex-notes.txt` in the format at the top of that file. Write the trigger
precisely enough that a future run can find it, such as a heading name or a
markdown construct, not a line number. Skip one-time fixes.

If an entry has been applied on three or more runs, suggest to the user that
`conv.py` handle it instead. Don't change `conv.py` without their approval.

### 7. Check the wording

```bash
python3 writing/md-to-latex/integrity-check.py
```

It reduces both files to words, punctuation, math, code, and a `⟦CITE⟧` token
per citation, then diffs them. Exit 0 means an exact match. Otherwise read each
difference:

- **Wording change** (words added, dropped, or swapped in the prose): find the
  cause in `report.tex` and restore the md wording. If you caused it, undo your
  edit. If `conv.py` caused it, fix the tex and add a note.
- **Checker artifact** (the same words appear on both sides, but the checker
  reads the markup wrong): leave the tex alone, and say why it is an artifact.
- **Intentional formatting** (for example `\appendix` changing how a heading
  reads): keep it, and say so.

Run the checker again after any fix. `--dump` prints both token streams in full,
which helps when a difference is unclear.

### 8. Report to the user

Keep it short:

- Where the PDF and tex are.
- Citations added to `citations.txt` this run, and any left unresolved.
- Notes reapplied, added, or retired.
- The integrity result. Give the final similarity score, and list each remaining
  difference with your verdict. Say clearly if any wording changed.
- Typos or other wording problems you saw in `report.md` but did not fix.
