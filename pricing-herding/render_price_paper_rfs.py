from pathlib import Path
import re


ROOT = Path("/Users/bytedance/Documents/Herding/pricing-herding")
SRC = ROOT / "paper_draft_jebo.md"
OUT_DIR = ROOT / "paper_rfs"
OUT_TEX = OUT_DIR / "paper_draft_jebo_rfs.tex"


def esc(text: str) -> str:
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    out = []
    for ch in text:
        out.append(repl.get(ch, ch))
    return "".join(out)


def mathify_core(core: str) -> str:
    core = core.replace("λ*(L=2)", r"\lambda^*(L=2)")
    core = core.replace("λ*(L)", r"\lambda^*(L)")
    core = core.replace("λ*", r"\lambda^*")
    core = core.replace("L*", r"L^*")
    core = core.replace("𝓗", r"\mathcal{H}")
    core = core.replace("π", r"\pi")
    core = core.replace("μ", r"\mu")
    core = core.replace("λ", r"\lambda")
    core = core.replace("θ", r"\theta")
    core = core.replace("ρ", r"\rho")
    core = core.replace("τ", r"\tau")
    core = core.replace("Σ", r"\Sigma")
    core = core.replace("Δ", r"\Delta")
    core = core.replace("ω", r"\omega")
    core = core.replace("≡", r"\equiv")
    core = core.replace("∈", r"\in")
    core = core.replace("≤", r"\leq")
    core = core.replace("≥", r"\geq")
    core = core.replace("≈", r"\approx")
    core = core.replace("≠", r"\neq")
    core = core.replace("→", r"\to")
    core = core.replace("−", "-")
    core = core.replace("₀", "_0").replace("₁", "_1").replace("₂", "_2")
    core = re.sub(r"([A-Za-z\\]+)_([A-Za-z0-9]+)", r"\1_{\2}", core)
    core = re.sub(r"([A-Za-z\\]+)_\{([^}]+)\}", r"\1_{\2}", core)
    core = re.sub(r"\^\(([^)]+)\)", r"^{(\1)}", core)
    core = re.sub(r"\^([A-Za-z0-9*]+)", r"^{\1}", core)
    return core


def split_table_row(line: str) -> list[str]:
    row = line.strip().strip("|")
    cells = []
    buf = []
    for idx, ch in enumerate(row):
        if ch == "|" and (idx == 0 or row[idx - 1] != "\\"):
            cells.append("".join(buf).replace(r"\|", "|").strip())
            buf = []
        else:
            buf.append(ch)
    cells.append("".join(buf).replace(r"\|", "|").strip())
    return cells


def protect_fragments(text: str) -> tuple[str, list[str]]:
    protected: list[str] = []

    def hold(latex: str) -> str:
        key = f"MATHPLACEHOLDER{len(protected)}END"
        protected.append(latex)
        return key

    replacements = [
        ("E[V|history]", r"$E[V\mid history]$"),
        ("E[V | x = 0, 𝓗_L]", r"$E[V\mid x=0,\mathcal{H}_L]$"),
        ("E[V | x = 0, 𝓗_L^(λ)]", r"$E[V\mid x=0,\mathcal{H}_L^{(\lambda)}]$"),
        ("E[V|x=0, 𝓗_L]", r"$E[V\mid x=0,\mathcal{H}_L]$"),
        ("E[V | x = 0, 𝓗₁]", r"$E[V\mid x=0,\mathcal{H}_1]$"),
        ("E[V | x = 0, 𝓗₂]", r"$E[V\mid x=0,\mathcal{H}_2]$"),
        ("E[V | x = 0]", r"$E[V\mid x=0]$"),
        ("E[V | x, 𝓗_t]", r"$E[V\mid x,\mathcal{H}_t]$"),
        ("E_B[V | x, 𝓗_t]", r"$E_B[V\mid x,\mathcal{H}_t]$"),
        ("E[V | 𝓗_L]", r"$E[V\mid\mathcal{H}_L]$"),
        ("E[V | H_t]", r"$E[V\mid H_t]$"),
        ("R²(P_T, V)", r"$R^2(P_T,V)$"),
        ("R²", r"$R^2$"),
        ("P_{t−1}", r"$P_{t-1}$"),
        ("P_{t-1}", r"$P_{t-1}$"),
        ("P_t", r"$P_t$"),
        ("P_T", r"$P_T$"),
        ("P_0", r"$P_0$"),
        ("P_L^(λ)", r"$P_L^{(\lambda)}$"),
        ("P_L", r"$P_L$"),
        ("H_t", r"$H_t$"),
        ("𝓗_t", r"$\mathcal{H}_t$"),
        ("𝓗_L^(λ)", r"$\mathcal{H}_L^{(\lambda)}$"),
        ("𝓗_L", r"$\mathcal{H}_L$"),
        ("𝓗₁", r"$\mathcal{H}_1$"),
        ("𝓗₂", r"$\mathcal{H}_2$"),
        ("π_event", r"$\pi_{event}$"),
        ("π_L(v)", r"$\pi_L(v)$"),
        ("Σ_t", r"$\sum_t$"),
        ("Σ_v", r"$\sum_v$"),
        ("Δ_L", r"$\Delta_L$"),
        ("θ_eff", r"$\theta_{eff}$"),
        ("h(θ)", r"$h(\theta)$"),
        ("Mispricing(θ)", r"$\operatorname{Mispricing}(\theta)$"),
        ("Mispricing_signal-noise(θ)", r"$\operatorname{Mispricing}_{signal-noise}(\theta)$"),
        ("Mispricing_price-reading(θ)", r"$\operatorname{Mispricing}_{price-reading}(\theta)$"),
        ("G(λ*)", r"$G(\lambda^*)$"),
        ("G(λ)", r"$G(\lambda)$"),
        ("λ\\*(L=2)", r"$\lambda^*(L=2)$"),
        ("λ*(L=2)", r"$\lambda^*(L=2)$"),
        ("λ\\*(L)", r"$\lambda^*(L)$"),
        ("λ*(L)", r"$\lambda^*(L)$"),
        ("λ\\*", r"$\lambda^*$"),
        ("λ*", r"$\lambda^*$"),
        ("L\\*", r"$L^*$"),
        ("L*", r"$L^*$"),
        ("a_τ'", r"$a_{\tau'}$"),
        ("a_τ", r"$a_{\tau}$"),
        ("E_τ'", r"$E_{\tau'}$"),
        ("E_τ", r"$E_{\tau}$"),
        ("τ'", r"$\tau'$"),
        ("τ", r"$\tau$"),
        ("ρ", r"$\rho$"),
        ("θ", r"$\theta$"),
        ("π", r"$\pi$"),
        ("μ", r"$\mu$"),
        ("λ", r"$\lambda$"),
        ("𝓗", r"$\mathcal{H}$"),
        ("½", r"$\frac{1}{2}$"),
        ("≥", r"$\geq$"),
        ("≤", r"$\leq$"),
        ("∈", r"$\in$"),
        ("≠", r"$\neq$"),
        ("≈", r"$\approx$"),
        ("≡", r"$\equiv$"),
        ("→", r"$\to$"),
        ("↑", r"$\uparrow$"),
        ("↓", r"$\downarrow$"),
        ("×", r"$\times$"),
        ("±", r"$\pm$"),
    ]

    text = text.replace("−", "-").replace("–", "--").replace("—", "---")
    for raw, latex in sorted(replacements, key=lambda item: len(item[0]), reverse=True):
        text = text.replace(raw, hold(latex))
    return text, protected


def inline_format(text: str, allow_markup: bool = True) -> str:
    text = text.replace("∎", "QED")
    styles: list[str] = []

    def hold_style(latex: str) -> str:
        key = f"STYLEPLACEHOLDER{len(styles)}END"
        styles.append(latex)
        return key

    if allow_markup:
        text = re.sub(
            r"(?<!\\)\*\*(.+?)(?<!\\)\*\*",
            lambda m: hold_style(r"\textbf{" + inline_format(m.group(1), allow_markup=False) + "}"),
            text,
        )
        text = re.sub(
            r"(?<!\\)\*(.+?)(?<!\\)\*",
            lambda m: hold_style(r"\emph{" + inline_format(m.group(1), allow_markup=False) + "}"),
            text,
        )
    text, protected = protect_fragments(text)
    text = esc(text)
    for idx, latex in enumerate(protected):
        text = text.replace(f"MATHPLACEHOLDER{idx}END", latex)
    for idx, latex in enumerate(styles):
        text = text.replace(f"STYLEPLACEHOLDER{idx}END", latex)
    return text


def split_blocks(lines: list[str]) -> list[tuple[str, object]]:
    blocks = []
    i = 0
    while i < len(lines):
        line = lines[i].rstrip("\n")
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            blocks.append(("hr", None))
            i += 1
            continue

        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            blocks.append(("math", stripped[2:-2].strip()))
            i += 1
            continue

        if stripped == "$$":
            math_lines = []
            i += 1
            while i < len(lines) and lines[i].strip() != "$$":
                math_lines.append(lines[i].rstrip("\n"))
                i += 1
            blocks.append(("math", "\n".join(math_lines).strip()))
            i += 1
            continue

        if stripped.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            blocks.append(("table", table_lines))
            continue

        if re.match(r"^[-*] ", stripped):
            items = []
            while i < len(lines) and re.match(r"^[-*] ", lines[i].strip()):
                items.append(re.sub(r"^[-*] ", "", lines[i].strip()))
                i += 1
            blocks.append(("ul", items))
            continue

        if re.match(r"^\d+\. ", stripped):
            items = []
            while i < len(lines) and re.match(r"^\d+\. ", lines[i].strip()):
                items.append(re.sub(r"^\d+\. ", "", lines[i].strip()))
                i += 1
            blocks.append(("ol", items))
            continue

        if stripped.startswith("### "):
            blocks.append(("h3", re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", stripped[4:])))
            i += 1
            continue

        if stripped.startswith("## "):
            blocks.append(("h2", re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", stripped[3:])))
            i += 1
            continue

        if stripped.startswith("# "):
            blocks.append(("h1", stripped[2:]))
            i += 1
            continue

        para = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if not nxt:
                break
            if (
                nxt == "---"
                or nxt == "$$"
                or nxt.startswith("|")
                or nxt.startswith("#")
                or re.match(r"^[-*] ", nxt)
                or re.match(r"^\d+\. ", nxt)
            ):
                break
            para.append(nxt)
            i += 1
        blocks.append(("p", " ".join(para)))
    return blocks


def render_table(table_lines: list[str]) -> str:
    rows = []
    for line in table_lines:
        cells = split_table_row(line)
        rows.append(cells)
    if len(rows) < 2:
        return ""
    header = rows[0]
    body = [r for r in rows[2:] if any(cell.strip() for cell in r)]
    cols = len(header)
    if cols == 1:
        spec = "p{0.9\\textwidth}"
    elif cols <= 4:
        spec = "p{0.22\\textwidth}" + "p{0.16\\textwidth}" * (cols - 1)
    else:
        first_width = 0.18
        other_width = (0.86 - first_width) / (cols - 1)
        spec = f"p{{{first_width:.2f}\\textwidth}}" + f"p{{{other_width:.2f}\\textwidth}}" * (cols - 1)
    out = [r"\begin{center}"]
    if cols > 6:
        out.extend([r"\scriptsize", r"\setlength{\tabcolsep}{3pt}"])
    else:
        out.append(r"\small")
    out.extend([rf"\begin{{longtable}}{{{spec}}}", r"\toprule"])
    out.append(" & ".join(inline_format(c) for c in header) + r" \\")
    out.append(r"\midrule")
    out.append(r"\endfirsthead")
    out.append(r"\toprule")
    out.append(" & ".join(inline_format(c) for c in header) + r" \\")
    out.append(r"\midrule")
    out.append(r"\endhead")
    for row in body:
        padded = row + [""] * (cols - len(row))
        out.append(" & ".join(inline_format(c) for c in padded[:cols]) + r" \\")
    out.append(r"\bottomrule")
    out.append(r"\end{longtable}")
    out.append(r"\normalsize")
    out.append(r"\end{center}")
    return "\n".join(out)


def render_blocks(blocks: list[tuple[str, object]]) -> str:
    title = ""
    abstract_parts = []
    body = []
    in_abstract = False

    for kind, value in blocks:
        if kind == "h1":
            title = str(value)
            continue

        if kind == "p" and str(value) == r"\textbf{Abstract}":
            in_abstract = True
            continue

        if kind == "p" and str(value).startswith("**Abstract**"):
            in_abstract = True
            continue

        if in_abstract and kind == "p" and (str(value).startswith("**Keywords:**") or str(value).startswith("**JEL Classification:**")):
            abstract_parts.append(inline_format(str(value)))
            continue

        if in_abstract and kind in {"h2", "h3"}:
            in_abstract = False

        if in_abstract and kind == "p":
            abstract_parts.append(inline_format(str(value)))
            continue

        if kind == "hr":
            continue
        if kind == "h2":
            body.append(r"\section{" + inline_format(str(value)) + "}")
        elif kind == "h3":
            body.append(r"\subsection{" + inline_format(str(value)) + "}")
        elif kind == "p":
            body.append(inline_format(str(value)) + "\n")
        elif kind == "math":
            math = str(value)
            math = math.replace("𝓗", r"\mathcal{H}")
            math = math.replace("τ", r"\tau")
            math = math.replace("ρ", r"\rho")
            math = math.replace("π", r"\pi")
            math = math.replace("μ", r"\mu")
            math = math.replace("λ", r"\lambda")
            math = math.replace("θ", r"\theta")
            math = math.replace("ω", r"\omega")
            math = math.replace("−", "-")
            math = math.replace("₀", "_0").replace("₁", "_1").replace("₂", "_2")
            body.append(r"\begin{equation*}" + "\n" + math + "\n" + r"\end{equation*}")
        elif kind == "table":
            body.append(render_table(value))
        elif kind == "ul":
            body.append(r"\begin{itemize}")
            for item in value:
                body.append(r"\item " + inline_format(item))
            body.append(r"\end{itemize}")
        elif kind == "ol":
            body.append(r"\begin{enumerate}")
            for item in value:
                body.append(r"\item " + inline_format(item))
            body.append(r"\end{enumerate}")

    abstract = "\n\n".join(abstract_parts)
    return title, abstract, "\n\n".join(body)


def build_tex(title: str, abstract: str, body: str) -> str:
    return rf"""\documentclass[12pt]{{article}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{fontspec}}
\usepackage{{setspace}}
\usepackage{{booktabs}}
\usepackage{{longtable}}
\usepackage{{array}}
\usepackage{{amsmath,amssymb}}
\usepackage{{hyperref}}
\usepackage{{xcolor}}
\setmainfont{{Times New Roman}}
\doublespacing
\setlength{{\parindent}}{{1.5em}}
\setlength{{\parskip}}{{0.3em}}
\hypersetup{{colorlinks=true,linkcolor=black,urlcolor=blue,citecolor=black}}

\begin{{document}}

\begin{{center}}
{{\LARGE \textbf{{{inline_format(title)}}}\par}}
\vspace{{1em}}
{{\large RFS-Style Draft\par}}
\vspace{{1.5em}}
\end{{center}}

\noindent\textbf{{Abstract.}} {abstract}

\vspace{{1em}}

{body}

\end{{document}}
"""


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    blocks = split_blocks(SRC.read_text().splitlines())
    title, abstract, body = render_blocks(blocks)
    tex = build_tex(title, abstract, body)
    OUT_TEX.write_text(tex)
    print(OUT_TEX)


if __name__ == "__main__":
    main()
