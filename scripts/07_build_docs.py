"""
Build deliverable documents from Markdown sources.

Pipeline:  paper/*.md  ->  styled HTML (figures base64-embedded)  ->  PDF (LibreOffice)

Usage:
    python scripts/07_build_docs.py            # build all
    python scripts/07_build_docs.py paper      # build one by stem name
"""
from __future__ import annotations

import base64
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]

CSS = """
@page { size: A4; margin: 20mm 16mm; }
body { font-family: Helvetica, Arial, sans-serif; font-size: 10.5pt; color: #23272b;
       line-height: 1.5; margin: 0; }
h1 { font-size: 21pt; color: #123f6b; border-bottom: 2.5px solid #123f6b;
     padding-bottom: 6px; margin: 0 0 4px 0; }
h2 { font-size: 14pt; color: #123f6b; margin-top: 22px; border-bottom: 1px solid #cdd7e0;
     padding-bottom: 3px; }
h3 { font-size: 11.5pt; color: #2c3e50; margin-top: 16px; }
h4 { font-size: 10.5pt; color: #2c3e50; margin-top: 12px; }
/* LibreOffice forces its own fonts on h1-h4, so the PDF path rewrites headings
   to these styled paragraphs (identical look in a browser). */
p.h1 { font-family: Helvetica, Arial, sans-serif; font-size: 21pt; font-weight: bold;
       color: #123f6b; margin: 0 0 4px 0;
       border-bottom: 2.5px solid #123f6b; padding-bottom: 6px; }
p.h2 { font-family: Helvetica, Arial, sans-serif; font-size: 14pt; font-weight: bold;
       color: #123f6b; margin: 22px 0 2px 0;
       border-bottom: 1px solid #cdd7e0; padding-bottom: 3px; }
p.h3 { font-family: Helvetica, Arial, sans-serif; font-size: 11.5pt; font-weight: bold;
       color: #2c3e50; margin: 16px 0 3px 0; }
p.h4 { font-family: Helvetica, Arial, sans-serif; font-size: 10.5pt; font-weight: bold;
       color: #2c3e50; margin: 12px 0 2px 0; }
hr { border: none; border-top: 1px solid #cdd7e0; margin: 4px 0 8px 0; }
p  { text-align: justify; margin: 7px 0; }
ul, ol { margin: 6px 0 6px 18px; }
li { margin: 3px 0; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 9.5pt; }
th { background: #e8eff6; color: #123f6b; font-weight: bold; }
td, th { border: 1px solid #9fb3c4 !important; padding: 5px 7px; text-align: left;
         vertical-align: top; }
tr:nth-child(even) td { background: #f7fafc; }
.kpi { background: #eef4fa; border-left: 4px solid #123f6b; padding: 8px 12px;
       margin: 10px 0; }
.note { background: #fff8e6; border-left: 4px solid #e0a800; padding: 8px 12px;
        margin: 10px 0; }
.caption { font-size: 9pt; color: #5a6672; font-style: italic; text-align: center;
           margin: 4px 0 14px 0; }
img { max-width: 100%; }
.sub { color: #5a6672; font-size: 11pt; margin-top: 2px; }
.meta { font-size: 9pt; color: #5a6672; border-top: 1px solid #cdd7e0;
        padding-top: 8px; margin-top: 18px; }
.abstract { background: #f4f7fa; border: 1px solid #cdd7e0; padding: 10px 14px;
            margin: 14px 0; font-size: 10pt; }
.toc { background: #f8fafc; border: 1px solid #dde5ec; padding: 10px 16px;
       margin: 14px 0; font-size: 10pt; }
.toc li { margin: 2px 0; }
code { background: #f2f4f6; padding: 1px 4px; font-size: 9.5pt; }
"""


def _token_map() -> dict[str, str]:
    """Flatten metrics/eda JSON into <<TOKEN>> replacements for the paper."""
    import json as _json
    tok: dict[str, str] = {}
    try:
        m = _json.loads((ROOT / "reports" / "metrics.json").read_text())
        names = {"LR": "Logistic Regression (baseline)",
                 "RF": "Random Forest", "XGB": "XGBoost"}
        for short, full in names.items():
            mm = m["models"][full]
            for key in ("test_accuracy", "test_balanced_accuracy", "test_f1_macro",
                        "test_f1_weighted", "test_roc_auc_ovr_macro", "test_log_loss",
                        "cv_accuracy_mean", "cv_accuracy_std", "cv_f1_macro_mean",
                        "cv_f1_macro_std", "fit_seconds"):
                tok[f"{short}_{key.upper()}"] = f"{mm[key]:.4f}".rstrip("0").rstrip(".") \
                    if isinstance(mm[key], float) else str(mm[key])
            tok[f"{short}_FIT"] = f"{mm['fit_seconds']:.1f}"
            # per-class P/R/F1 from the classification report
            rep = mm["classification_report"]
            cls_key = {"Low": "LOW", "Medium": "MED", "High": "HIGH"}
            for cls in ("Low", "Medium", "High"):
                ck = cls_key[cls]
                for met, short_met in (("precision", "PRE"), ("recall", "REC"),
                                       ("f1-score", "F1")):
                    tok[f"{short}_{ck}_{short_met}"] = \
                        f"{rep[cls][met]:.3f}"
            cm = mm["confusion_matrix"]
            for i, cls in enumerate(("Low", "Medium", "High")):
                ck = cls_key[cls]
                tok[f"{short}_CM_{ck}_SUM"] = f"{sum(cm[i]):,}"
                for j, cls2 in enumerate(("Low", "Medium", "High")):
                    ck2 = cls_key[cls2]
                    tok[f"{short}_CM_{ck}_{ck2}"] = f"{cm[i][j]:,}"
        tok["BEST_MODEL"] = m["best_model"]
        tok["N_TRAIN"] = f"{m['n_train']:,}"
        tok["N_TEST"] = f"{m['n_test']:,}"
        tok["SPLIT_TS"] = str(m["split_timestamp"])[:16].replace("T", " ")
        tok["TRAIN_LOW_PCT"] = f"{100 * m['class_distribution']['Low'] / sum(m['class_distribution'].values()):.1f}"
        # derived: baseline-vs-best macro-F1 gain, fit-time totals
        lr_f1 = m["models"]["Logistic Regression (baseline)"]["test_f1_macro"]
        best_name_ = m["best_model"]
        rf_f1 = m["models"][best_name_]["test_f1_macro"]
        rf_acc = m["models"][best_name_]["test_accuracy"]
        tok["RF_IMPROVEMENT"] = f"{rf_f1 - lr_f1:+.3f}"
        tok["RF_TEST_F1_MACRO_MINUS_LR"] = f"{(rf_f1 - lr_f1) * 100:.1f}"
        tok["BEST_TEST_ACCURACY"] = f"{rf_acc:.4f}".rstrip("0").rstrip(".")
        tok["BEST_FIT"] = f"{m['models'][best_name_]['fit_seconds']:.1f}"
        tok["TOTAL_FIT"] = f"{sum(v['fit_seconds'] for v in m['models'].values()):.0f}"
        cm_best = m["models"][best_name_]["confusion_matrix"]
        tok["BEST_CM_TOTAL"] = f"{sum(sum(r) for r in cm_best):,}"
        tok["BEST_CM_ERRORS"] = f"{sum(sum(r) for r in cm_best) - sum(cm_best[i][i] for i in range(3)):,}"
        rep_best = m["models"][best_name_]["classification_report"]
        tok["BEST_ACC"] = f"{rf_acc:.4f}"
        tok["BEST_MACRO_F1"] = f"{rf_f1:.4f}"
        tok["BEST_LOW_F1"] = f"{rep_best['Low']['f1-score']:.3f}"
        tok["BEST_MED_F1"] = f"{rep_best['Medium']['f1-score']:.3f}"
        tok["BEST_HIGH_F1"] = f"{rep_best['High']['f1-score']:.3f}"
        tok["BEST_HIGH_REC"] = f"{rep_best['High']['recall']:.3f}"
    except Exception as e:  # pragma: no cover
        print(f"    (metrics tokens unavailable: {e})")

    try:
        e = _json.loads((ROOT / "reports" / "eda_stats.json").read_text())
        for cls, v in e["class_counts"].items():
            tok[f"CLASS_{cls.upper()}_N"] = f"{v:,}"
        for cls, v in e["class_share"].items():
            tok[f"CLASS_{cls.upper()}_PCT"] = f"{v * 100:.1f}"
        tok["IMBALANCE_RATIO"] = (
            f"{e['class_counts']['Low'] / max(1, e['class_counts']['High']):.1f}")
        tok["N_ROWS"] = f"{e['n_rows']:,}"
        tok["N_MACHINES"] = str(e["n_machines"])
        tok["N_DAYS"] = str(e["n_days"])
        tok["T_START"] = str(e["time_start"])[:16]
        tok["T_END"] = str(e["time_end"])[:16]
        tok["RULE_ACC"] = f"{e['discovered_label_rule']['accuracy_vs_ground_truth'] * 100:.3f}"
        tok["MACH_HIGH_MIN"] = f"{e['machine_high_share_min'] * 100:.1f}"
        tok["MACH_HIGH_MAX"] = f"{e['machine_high_share_max'] * 100:.1f}"
        for k, v in e["network_quality_counts"].items():
            tok[f"NETQ_{str(k).upper()}_N"] = f"{v:,}"
            tok[f"NETQ_{str(k).upper()}_PCT"] = f"{v / e['n_rows'] * 100:.1f}"
    except Exception as e2:  # pragma: no cover
        print(f"    (eda tokens unavailable: {e2})")

    try:
        import csv as _csv
        rows = list(_csv.DictReader((ROOT / "reports" / "feature_importance.csv").open()))
        imp_col = "shap" if rows and "shap" in rows[0] else "permutation"

        def feat_name(r: dict) -> str:
            for k in ("index", "feature", ""):
                if k in r and r[k]:
                    return str(r[k]).replace("_", " ")
            return next(iter(r.values())).replace("_", " ")

        rows.sort(key=lambda r: -float(r.get(imp_col) or 0))
        tok["TOP1_FEAT"] = feat_name(rows[0])
        tok["TOP2_FEAT"] = feat_name(rows[1]) if len(rows) > 1 else ""
        tok["TOP3_FEAT"] = feat_name(rows[2]) if len(rows) > 2 else ""
        tok["IMP_COL"] = imp_col
        # importance sums per group
        sums: dict[str, float] = {}
        for r in rows:
            g = r.get("feature_group", "Other")
            sums[g] = sums.get(g, 0.0) + float(r.get(imp_col) or 0)
        for g, v in sums.items():
            key = re.sub(r"[^A-Z0-9]", "_", g.upper())
            tok[f"GRPU_{key}"] = f"{v:.4f}"
        tok["GRPU_NETWORK"] = f"{sums.get('Network 6G', 0.0):.4f}"
        tok["GRPU_SENSOR"] = f"{sums.get('Sensor', 0.0):.4f}"
        tok["GRPU_QUALITY"] = f"{sums.get('Quality & Error', 0.0):.4f}"
        tok["GRPU_PRODUCTION"] = f"{sums.get('Production', 0.0):.4f}"
        tok["GRPU_TIME"] = f"{sums.get('Time', 0.0):.4f}"
        tok["GRPU_MODE"] = f"{sums.get('Operation Mode', 0.0):.4f}"
        tok["GRPU_MAINT"] = f"{sums.get('Maintenance', 0.0):.4f}"
        tok["TOP5_IMPORTANCE"] = ", ".join(
            f"{feat_name(r)} ({float(r.get(imp_col) or 0):.3f})" for r in rows[:5])
        tok["PERM_TOP1_LOSS"] = f"{float(rows[0].get('permutation') or 0):.2f}"
        tok["TOP1_PERM"] = f"{float(rows[0].get('permutation') or 0):.3f}"
    except Exception as e3:  # pragma: no cover
        print(f"    (importance tokens unavailable: {e3})")

    # confidence statistics for the selected model on its held-out window
    try:
        import csv as _csv2
        rows2 = list(_csv2.DictReader((DATA_PREDS := ROOT / "data" / "predictions_full.csv").open()))
        test_rows = [r for r in rows2 if r.get("split") == "test"]
        if not test_rows:
            test_rows = rows2
        confs = [float(r["confidence"]) for r in test_rows]
        tok["RF_MEAN_CONF"] = f"{sum(confs) / len(confs):.3f}"
        tok["RF_OF_ALL_PREDICTED"] = f"{100 * sum(c >= 0.8 for c in confs) / len(confs):.1f} %"
        tok["N_PRED_ROWS"] = f"{len(rows2):,}"
        agree = sum(1 for r in test_rows if r["y_pred"] == r["y_true"])
        tok["TEST_AGREE"] = f"{100 * agree / len(test_rows):.2f}"
        tok["N_TEST_ROWS"] = f"{len(test_rows):,}"
    except Exception as e4:  # pragma: no cover
        print(f"    (confidence tokens unavailable: {e4})")
    return tok


def substitute_tokens(text: str) -> tuple[str, list[str]]:
    tok = _token_map()
    used, missing = [], []

    def repl(m: re.Match) -> str:
        key = m.group(1)
        if key in tok:
            used.append(key)
            return tok[key]
        missing.append(key)
        return m.group(0)

    out = re.sub(r"<<([A-Z0-9_]+)>>", repl, text)
    return out, sorted(set(missing))


def md_to_html(md_path: Path) -> str:
    text = md_path.read_text(encoding="utf-8")
    text, missing = substitute_tokens(text)
    if missing:
        print(f"    WARNING unresolved tokens: {missing}")
    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "sane_lists", "attr_list",
                    "md_in_html"],
        extension_configs={"tables": {"use_align_attribute": True}},
    )
    # LibreOffice's web import ignores CSS borders on tables -> use HTML attrs
    body = re.sub(
        r"<table(?![^>]*border=)",
        '<table border="1" cellpadding="6" cellspacing="0"',
        body,
    )
    # strip <figure>/<figcaption> wrappers (unsupported) -> plain img + caption p
    body = re.sub(r"<figure[^>]*>", "", body)
    body = body.replace("</figure>", "")
    body = re.sub(r"<figcaption[^>]*>(.*?)</figcaption>",
                  r'<p class="caption">\1</p>', body, flags=re.S)
    # embed local images as data URIs (LibreOffice drops file/relative srcs)
    def embed(m: re.Match) -> str:
        src = m.group(1)
        if src.startswith(("http://", "https://", "data:")):
            return m.group(0)
        img_path = (md_path.parent / src).resolve()
        if not img_path.exists():
            img_path = (ROOT / src).resolve()
        if not img_path.exists():
            return m.group(0)
        b64 = base64.b64encode(img_path.read_bytes()).decode()
        mime = {"png": "image/png", "jpg": "image/jpeg",
                "jpeg": "image/jpeg", "svg+xml": "image/svg+xml"}.get(
            img_path.suffix.lower().lstrip("."), "image/png")
        return m.group(0).replace(src, f"data:{mime};base64,{b64}")

    body = re.sub(r'<img[^>]+src="([^"]+)"', embed, body)
    title = md_path.stem.replace("_", " ").replace("-", " ").title()
    return (
        f'<!DOCTYPE html><html><head><meta charset="utf-8">'
        f"<title>{title}</title><style>{CSS}</style></head>"
        f"<body>{body}</body></html>"
    )


def html_to_pdf(html_path: Path) -> Path:
    soffice = "/Applications/LibreOffice.app/Contents/MacOS/soffice"
    out = html_path.with_suffix(".pdf")
    if out.exists():
        out.unlink()
    # Unique -env:UserInstallation profile per conversion: without it soffice
    # joins any already-running instance (e.g. a leftover headless process)
    # and can return a DIFFERENT open document's PDF instead of converting
    # html_path. The profile dir is removed afterwards.
    profile = Path(tempfile.mkdtemp(prefix="lo_profile_"))
    try:
        subprocess.run(
            [soffice, f"-env:UserInstallation={profile.as_uri()}",
             "--headless", "--convert-to", "pdf",
             "--outdir", str(html_path.parent), str(html_path)],
            check=True, capture_output=True, timeout=300,
        )
    finally:
        shutil.rmtree(profile, ignore_errors=True)
    return out


# --------------------------------------------------------------------------- #
# PDF-only adaptation for LibreOffice's HTML import
# --------------------------------------------------------------------------- #
# Boxed divs -> 1-cell tables. LibreOffice CANNOT paint a multi-line <div>
# background as one block: it stripes the fill per text line, and this holds
# for every line-height (1.0/1.15/1.5), with or without div margin, and with
# collapsed whitespace (controlled tests t14-t16). A 1-cell <table>/<td> box
# renders perfectly solid with the same colours/padding (verified t17/t18),
# so boxed divs are wrapped in a 1-cell table for the PDF only — the .html
# deliverable keeps the original semantic markup.
#   (table_style, td_style): margins live on the table, fill/border/padding
#   on the cell. `meta` has no background -> stays an inline-styled <div>.
PDF_BOX_TABLES = {
    "kpi": ("width:100%;margin:10px 0;border-collapse:collapse",
            "background-color:#eef4fa;border-left:4px solid #123f6b;"
            "padding:8px 12px;line-height:1.15"),
    "note": ("width:100%;margin:10px 0;border-collapse:collapse",
             "background-color:#fff8e6;border-left:4px solid #e0a800;"
             "padding:8px 12px;line-height:1.15"),
    "abstract": ("width:100%;margin:14px 0;border-collapse:collapse",
                 "background-color:#f4f7fa;border:1px solid #cdd7e0;"
                 "padding:10px 14px;font-size:10pt;line-height:1.15"),
    "toc": ("width:100%;margin:14px 0;border-collapse:collapse",
            "background-color:#f8fafc;border:1px solid #dde5ec;"
            "padding:10px 16px;font-size:10pt;line-height:1.15"),
    "meta": None,   # background-less box: inline-styled div (below)
}
PDF_DIV_STYLES = {
    "meta": ("border-top:1px solid #cdd7e0;padding-top:8px;margin-top:18px;"
             "font-size:9pt;color:#5a6672"),
}


def html_for_pdf(html: str) -> str:
    """Adapt the semantic HTML for LibreOffice's web import.

    The .html deliverable keeps standards-based markup; this transform is
    applied only to the temp file that feeds the PDF renderer, which:
      * forces serif fonts on <h1>-<h4>       -> rewrite them to styled <p>
      * ignores CSS backgrounds on <div>      -> inline background-color
      * ignores CSS backgrounds on <th>       -> bgcolor attributes
      * ignores CSS max-width on <img>        -> explicit width attribute
      * renders <hr> with its own default     -> sized/coloured attributes
    """
    # 1. headings -> styled paragraphs (p.h1 .. p.h4 defined in the CSS)
    html = re.sub(
        r"<h([1-4])[^>]*>(.*?)</h\1>",
        lambda m: f'<p class="h{m.group(1)}">{m.group(2)}</p>',
        html, flags=re.S,
    )

    # 2. boxed divs -> 1-cell tables (LibreOffice stripes multi-line div
    #    backgrounds; table cell fills are solid). Background-less boxes
    #    (meta) keep their div with an inline style.
    #    NOTE: this must be a splice, not re.sub — the replacement consumes
    #    the inner content up to the matching </div>, which re.sub would
    #    leave in place (duplicating the text).
    out, pos = [], 0
    _open = re.compile(r'<div class="(\w+)"([^>]*)>')
    _tag = re.compile(r"<div[\s>]|</div>")
    while True:
        m = _open.search(html, pos)
        if not m:
            out.append(html[pos:])
            break
        cls, extra = m.group(1), m.group(2)
        spec = PDF_BOX_TABLES.get(cls, "skip")
        if spec == "skip":
            out.append(html[pos:m.end()])
            pos = m.end()
            continue
        if spec is None:
            out.append(html[pos:m.start()])
            out.append(f'<div{extra} style="{PDF_DIV_STYLES[cls]}">')
            pos = m.end()
            continue
        # find the matching </div> (count nesting)
        depth, i = 1, m.end()
        close = None
        while depth:
            nxt = _tag.search(html, i)
            if not nxt:
                break
            if nxt.group(0).startswith("</div"):
                depth -= 1
                i = nxt.end()
                if depth == 0:
                    close = nxt
            else:
                depth += 1
                i = nxt.start() + 4
        if close is None:          # malformed: leave the rest untouched
            out.append(html[pos:])
            break
        inner = html[m.end():close.start()]
        table_style, td_style = spec
        out.append(html[pos:m.start()])
        out.append(f'<table border="0" cellpadding="0" cellspacing="0" '
                   f'style="{table_style}"><tr>'
                   f'<td style="{td_style}">{inner}</td></tr></table>')
        pos = close.end()
    html = "".join(out)

    # 3. table header fill (CSS `th { background }` is dropped).
    #    (?=[\s>]) is essential: without it the pattern also matches the
    #    <th in <thead>, corrupting it into a stray empty header cell that
    #    LibreOffice renders as a phantom row above the table.
    html = re.sub(r"<th(?=[\s>])(?![^>]*bgcolor=)", '<th bgcolor="#e8eff6"', html)

    # 4. horizontal rules: explicit thin coloured line
    html = re.sub(r"<hr\s*/?>",
                  '<hr size="1" width="100%" color="#cdd7e0">', html)

    # 5. figures: CSS max-width is ignored -> fixed pixel width that fits A4
    #    (178 mm text column ~ 673 px at 96 dpi)
    html = re.sub(r"<img (?![^>]*width=)", '<img width="660" ', html)

    return html


def build(md_path: Path) -> None:
    html = md_to_html(md_path)
    html_path = md_path.with_suffix(".html")
    html_path.write_text(html, encoding="utf-8")
    print(f"  HTML  {html_path.relative_to(ROOT)}  ({len(html)/1e6:.1f} MB)")

    # PDF is built from a transformed copy so the .html deliverable stays
    # clean, semantic HTML.
    tmp_html = md_path.with_name(md_path.stem + ".print.html")
    tmp_html.write_text(html_for_pdf(html), encoding="utf-8")
    try:
        tmp_pdf = html_to_pdf(tmp_html)          # -> <stem>.print.pdf
        final_pdf = md_path.with_suffix(".pdf")
        if final_pdf.exists():
            final_pdf.unlink()
        tmp_pdf.rename(final_pdf)
        print(f"  PDF   {final_pdf.relative_to(ROOT)}  "
              f"({final_pdf.stat().st_size/1e6:.1f} MB)")
    finally:
        tmp_html.unlink(missing_ok=True)
        md_path.with_name(md_path.stem + ".print.pdf").unlink(missing_ok=True)


def main() -> None:
    targets = sys.argv[1:]
    docs = sorted(ROOT.glob("paper/*.md")) + sorted(ROOT.glob("executive_summary/*.md"))
    if targets:
        docs = [d for d in docs if d.stem in targets]
    if not docs:
        print("No markdown sources found.")
        return
    for d in docs:
        print(f"Building {d.relative_to(ROOT)} ...")
        build(d)


if __name__ == "__main__":
    main()
