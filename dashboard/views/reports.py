"""Reports & downloads: research paper, consulting report, executive slides, and the machine-readable results."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import store as S  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402

ui.page("Reports & downloads",
        "The written deliverables. Each is built from the same results files and number macros as this site.",
        ["OBSERVED", "RECONSTRUCTED", "SIMULATED", "HYPOTHETICAL"], eyebrow="Validation & documentation")


@st.cache_data(show_spinner=False)
def page_count(rel: str, mtime: float) -> int | None:
    p = S.ROOT / rel
    try:
        if p.suffix == ".pdf":
            from pypdf import PdfReader

            return len(PdfReader(str(p)).pages)
        if p.suffix == ".pptx":
            from pptx import Presentation

            return len(Presentation(str(p)).slides)
    except Exception:
        return None
    return None


DOCS = [
    ("Research paper", "reports/paper/main.pdf", "application/pdf",
     "Full academic paper: model, proofs (appendix), experiments, methodological audit and limitations.", "pages"),
    ("Consulting report", "reports/consulting/report.pdf", "application/pdf",
     "Hypothetical engagement report for a non-technical policy audience: findings, recommendation, caveats.", "pages"),
    ("Executive presentation", "reports/slides/systemic_contagion.pptx",
     "application/vnd.openxmlformats-officedocument.presentationml.presentation", "Executive slide deck.", "slides"),
]
newest = S.results_newest_mtime()
cols = st.columns(3, gap="medium")
for col, (title, rel, mime, desc, unit) in zip(cols, DOCS):
    info = S.file_info(rel)
    with col, st.container(border=True):
        st.markdown(f"#### {title}")
        st.caption(desc)
        if info is None:
            st.warning("Not built yet. See README → Reproduce.")
            continue
        n = page_count(rel, info["path"].stat().st_mtime)
        st.markdown(f"{n} {unit} · {info['bytes'] / 1e6:.1f} MB · built {info['modified']:%Y-%m-%d %H:%M}" if n else
                    f"{info['bytes'] / 1e6:.1f} MB · built {info['modified']:%Y-%m-%d %H:%M}")
        if info["path"].stat().st_mtime < newest:
            st.markdown(":orange-badge[OUT OF DATE] Built before the latest results; rebuild with `make report`.")
        st.download_button(f"Download {title.lower()}", S.file_bytes(rel), file_name=Path(rel).name, mime=mime,
                           type="primary", width="stretch", icon=":material/download:", key=f"dl_{rel}")

st.subheader("Machine-readable results and documentation")
EXTRA = [("Headline numbers", "results/headline_numbers.json", "application/json"),
         ("Run manifest", "results/manifest.json", "application/json"),
         ("Methodology", "METHODOLOGY.md", "text/markdown"),
         ("V2 roadmap", "EXTENSION_ROADMAP.md", "text/markdown"),
         ("Requirements", "documentation/REQUIREMENTS_CHECKLIST.md", "text/markdown")]
st.caption("Headline numbers (JSON) are shared with the paper; the run manifest records seeds, parameters and data hashes.")
c = st.columns(len(EXTRA))
for col, (label, rel, mime) in zip(c, EXTRA):
    if S.file_info(rel):
        col.download_button(label, S.file_bytes(rel), file_name=Path(rel).name, mime=mime, width="stretch", key=f"dl_{rel}")

ui.callout("Reproducing everything",
           "<code>make install &amp;&amp; make data &amp;&amp; make standard &amp;&amp; make report</code> downloads the "
           "public data, runs all experiments with fixed seeds, and rebuilds the numbers, figures, paper, report and "
           "slides. Then launch this site with <code>.venv/bin/python -m streamlit run dashboard/app.py</code>.",
           kind="method")
ui.footer()
