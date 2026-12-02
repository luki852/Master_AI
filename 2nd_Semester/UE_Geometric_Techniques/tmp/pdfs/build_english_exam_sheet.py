from pathlib import Path
src = Path("tmp/pdfs/revise_exam_sheet.py").read_text(encoding="utf-8")
src = src[:src.rfind("exec(compile(")]
ctx = {}
exec(src, ctx)
source = ctx["source"]
changes = {
    "[(1,'DE')]": "[(0,'EN')]",
    "Geometric_Techniques_Cheatsheet_A4.pdf": "Geometric_Techniques_Cheatsheet_A4_EN.pdf",
    "CHEAT SHEET  /  EN": "CHEATSHEET  /  A4",
    "Sources: Exam questions GDL and Oxford 2024 lecture slides": "Based on Exam questions GDL and the answers in the project chats",
    "Example: path 1-2-3, h=(2,4,7). Sum of neighbours gives (4,9,4); adding self gives (6,13,11). Swap 1 and 3 → (11,13,6) in new row order.": "Path 1-2-3 with h=(1,2,4). Neighbour sums: (2,5,2). Including own feature: (3,7,6). Swap 1 and 3 → (6,7,3).",
    "no general guarantee of global optimality.": "Overparameterisation can allow many equally good solutions with near-zero training loss.",
    "For invariant target, approximation cannot worsen": "For an invariant target under squared loss, approximation cannot worsen",
    "High-dimensional orbit space can still be cursed.": "Estimation can still suffer from the curse of dimensionality if the orbit space is high-dimensional.",
    "Full eigendecomposition is expensive; dense basis needs O(n²) storage and transform work.": "Dense eigendecomposition costs O(n³). Basis changes and storage cost O(n²).",
    "Scalar spectral multipliers are isotropic (no orientation within a frequency), even if stable.": "Scalar spectral filters remain isotropic even when stable. A fixed hop count usually covers a smaller physical radius on a finer mesh.",
    "A=Tᵣ, B=T[c]ᵀ": "A=Tᵣ, B=T_cᵀ",
}
for old, new in changes.items():
    assert old in source, old
    source = source.replace(old, new)
exec(compile(source, "english_sheet", "exec"))
