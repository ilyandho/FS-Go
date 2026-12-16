"""Convert thesis/must/thesis_must.tex to .docx via pandoc.

Usage: python make_docx.py <out.docx> <path-to-pandoc>  (run pdflatex first: numbers come from the .aux)

Pandoc can't render TikZ, algorithmic blocks or PDF figures, so those are
rendered to PNG first and swapped in as \\includegraphics.
"""
import datetime, pathlib, re, shutil, subprocess, sys, tempfile

SRC = pathlib.Path("/home/ilyandho/Dev/FS-Go/thesis/must")
OUT = pathlib.Path(sys.argv[1])
PANDOC = sys.argv[2]
BUILD = pathlib.Path(tempfile.mkdtemp(prefix="thesis_docx_"))
shutil.rmtree(BUILD, ignore_errors=True)
BUILD.mkdir(parents=True)
IMG = BUILD / "img"
IMG.mkdir()

main = (SRC / "thesis_must.tex").read_text()

def flatten(text):
    def rep(m):
        name = m.group(2)
        p = SRC / (name if name.endswith(".tex") else name + ".tex")
        return flatten(p.read_text())
    return re.sub(r"\\(input|tabinput)\{([^}]+)\}", rep, text)

text = flatten(main)
text = re.sub(r"(?m)^\s*%.*$", "", text)          # whole-line comments
preamble, body = text.split(r"\begin{document}", 1)

# ---- cross-references: numbers from the LaTeX build's .aux, so they match the PDF
labels = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}",
                         (SRC / "thesis_must.aux").read_text()))
def math_env(m):
    return re.sub(r"\\label\{([^}]+)\}",
                  lambda l: r"\tag{%s}" % labels[l.group(1)] if l.group(1) in labels else "",
                  m.group(0))
body = re.sub(r"\\begin\{(equation|align|gather|multline|eqnarray)\}.*?\\end\{\1\}",
              math_env, body, flags=re.S)
body = re.sub(r"\\eqref\{([^}]+)\}", lambda m: "(%s)" % labels.get(m.group(1), "??"), body)
body = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels.get(m.group(1), "??"), body)


# ---- render TikZ pictures and algorithmic blocks as standalone PNGs
standalone_pre = preamble.replace(r"\documentclass[12pt,oneside,a4paper]{book}",
                                  r"\documentclass[12pt]{article}")
standalone_pre = re.sub(r"\\usepackage\[hmargin[^\n]*", "", standalone_pre)
standalone_pre = re.sub(r"\\renewcommand\{\\subsection\}[^\n]*", "", standalone_pre)
standalone_pre += "\n\\usepackage[active,tightpage,border=6pt]{preview}\n\\pagestyle{empty}\n"

counter = [0]
def render(env_text, width):
    counter[0] += 1
    name = f"snip{counter[0]}"
    doc = (standalone_pre + "\\begin{document}\n\\begin{preview}"
           + (f"\\begin{{minipage}}{{{width}}}" if width else "")
           + env_text + ("\\end{minipage}" if width else "")
           + "\\end{preview}\n\\end{document}\n")
    (BUILD / f"{name}.tex").write_text(doc)
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", f"{name}.tex"],
                       cwd=BUILD, capture_output=True, text=True)
    if not (BUILD / f"{name}.pdf").exists():
        print(r.stdout[-2000:]); raise SystemExit(f"failed: {name}")
    subprocess.run(["pdftoppm", "-png", "-r", "220", "-singlefile",
                    f"{name}.pdf", str(IMG / name)], cwd=BUILD, check=True)
    return f"img/{name}.png"

body = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}",
              lambda m: r"\includegraphics[width=0.9\textwidth]{%s}" % render(m.group(0), None),
              body, flags=re.S)
body = re.sub(r"\\begin\{algorithmic\}.*?\\end\{algorithmic\}",
              lambda m: r"\includegraphics[width=\textwidth]{%s}" % render(m.group(0), "15cm"),
              body, flags=re.S)
body = re.sub(r"\\begin\{algorithm\}(\[[^]]*\])?", r"\\begin{figure}", body)
body = body.replace(r"\end{algorithm}", r"\end{figure}")

# ---- math pandoc can't parse
body = body.replace(r"{n! \over x_{1}!\cdots x_{k}!}", r"\frac{n!}{x_{1}!\cdots x_{k}!}")
body = re.sub(r"\\resizebox\{\\hsize\}\{!\}\{\s*\$(.*?)\$\s*\}", r"\1", body, flags=re.S)

body = body.replace(r"\not\exists", r"\nexists")
body = re.sub(r"\\(cmidrule|cline)(\([a-z]*\))?\{[^}]*\}", "", body)

# ---- PDF figures -> PNG
def fig(m):
    stem = pathlib.Path(m.group(2)).stem
    png = IMG / f"{stem}.png"
    if not png.exists():
        subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile",
                        str(SRC / "figures" / f"{stem}.pdf"), str(IMG / stem)], check=True)
    return r"\includegraphics%s{img/%s.png}" % (m.group(1) or "", stem)
body = re.sub(r"\\includegraphics(\[[^]]*\])?\{([^}]+?\.pdf)\}", fig, body)

# ---- title page: plain centred paragraphs pandoc understands
today = datetime.date.today()
body = re.sub(r"\\the\\day\\ \\monthname\\ \\the\\year",
              f"{today.day} {today:%B %Y}", body)
body = re.sub(r"\\begin\{titlepage\}", r"\\begin{center}", body)
body = body.replace(r"\end{titlepage}", r"\end{center}")
body = re.sub(r"\\vspace\*?\{[^}]*\}|\\vfill|\\clearpage|\\tableofcontents|\\listoffigures|\\listoftables", "", body)
body = re.sub(r"\\makeatletter.*?\\makeatother", "", body)
body = re.sub(r"\\bibliographystyle\{[^}]*\}", "", body)
body = re.sub(r"\\bibliography\{[^}]*\}", r"\\chapter*{References}\n\n::REFS::\n", body)

preamble = preamble.replace(r"\renewcommand{\cite}{\citep}", "")
preamble = re.sub(r"\\newcommand\{\\monthname\}[^\n]*", "", preamble)
(BUILD / "thesis.tex").write_text(preamble + r"\begin{document}" + body)

# ---- pandoc
for b in ("references.bib", "ch4_structural.bib"):
    shutil.copy(SRC / b, BUILD / b)
args = [PANDOC, "thesis.tex", "-f", "latex", "-t", "docx", "-o", str(OUT),
        "--lua-filter", str(pathlib.Path(__file__).resolve().parent / "refs.lua"), "--citeproc", "--bibliography=references.bib", "--bibliography=ch4_structural.bib",
        "--toc", "--toc-depth=2", "--number-sections", "-M", "link-citations=true",
        "--resource-path=.:img"]
if len(sys.argv) > 3:
    args += ["--csl", sys.argv[3]]
r = subprocess.run(args, cwd=BUILD, capture_output=True, text=True)
print(r.stderr[-4000:])
print("wrote", OUT, r.returncode)
