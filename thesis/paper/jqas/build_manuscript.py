"""Build the anonymized JQAS manuscript (manuscript.tex) from the working draft ../paper.tex.

manuscript.tex = head.tex (De Gruyter preamble, anonymized front matter, abstract <= 250 words)
               + the body of ../paper.tex (Introduction ... Conclusion, then the appendices), with the edits below
               + tail.tex (Harvard reference list).

Usage:  python build_manuscript.py && latexmk -pdf manuscript.tex
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE.parent / "paper.tex").read_text()

start = src.index("\\section{Introduction}")
end_main = src.index("\\section*{Data and code availability}")
app_start = src.index("\\appendix")
app_end = src.index("\\bibliographystyle")
body, appendix = src[start:end_main], src[app_start:app_end]

# Figures: uploaded separately as Figure1..Figure7, in order of appearance.
FIGS = ["opponent_pit", "worked_frontiers", "h2h_forest", "h2h_hits", "h2h_reliability", "h2h_cumulative",
        "h2h_league_rank"]
for i, name in enumerate(FIGS, 1):
    assert f"{{{name}.pdf}}" in body, name
    body = body.replace(f"{{{name}.pdf}}", f"{{Figure{i}}}")

EDITS = [
    # no positional words ("below", "above") for floats or text
    ("every manager below is run", "each manager is run"),
    # research-ethics statement in the methods, as the Instructions for Authors ask
    ("weekly squad, eleven, captain, vice-captain and chips.",
     "weekly squad, eleven, captain, vice-captain and chips. All data are publicly available game records;\n"
     "managers are identified only by their FPL team numbers, and the study involved no human or animal subjects,\n"
     "so no ethical approval was required."),
]
for old, new in EDITS:
    assert old in body, old
    body = body.replace(old, new)

DATA = r"""\section*{Data availability}
The FPL and match data are public (see Section~\ref{sec:design}). The code, input data and notebooks will be made
publicly available on publication; for review, they are available from the editor on request.

"""

appendix = appendix.replace("fitted with pyvinecopulib.", "fitted with pyvinecopulib \\citep{pyvinecopulib}.")
# Appendix floats are numbered A.1, B.1, ... (Instructions for Authors)
appendix = appendix.replace(
    "\\appendix\n",
    "\\appendix\n\\renewcommand{\\thetable}{\\thesection.\\arabic{table}}\\setcounter{table}{0}\n"
    "\\renewcommand{\\thefigure}{\\thesection.\\arabic{figure}}\\setcounter{figure}{0}\n", 1)

out = (HERE / "head.tex").read_text() + body + DATA + appendix + (HERE / "tail.tex").read_text()
(HERE / "manuscript.tex").write_text(out)
print("wrote manuscript.tex")
