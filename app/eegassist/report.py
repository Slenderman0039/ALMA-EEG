"""Referto: testo strutturato IT/EN (solo valori misurati) e PDF A4."""
from __future__ import annotations

import io
from datetime import datetime
from xml.sax.saxutils import escape

from . import i18n as L


def _mmss(s: float) -> str:
    s = int(round(s))
    return f"{s // 60:02d}:{s % 60:02d}"


def findings(res: dict, lang: str) -> list[dict]:
    out, T = [], res["tools"]
    edf = res["kind"] == "edf"
    if "ied" in T:
        b = T["ied"]
        line = f"{L.t(L.VERDICT['ied'], b['verdict'], lang)} — {L.t(L.LABELS, 'prob', lang)} {L.num(b['p_max'], lang)}"
        if edf:
            line += (f"; {len(b['events'])} {L.t(L.LABELS, 'events', lang)} ({L.num(b['per_min'], lang)} {L.t(L.LABELS, 'per_min', lang)})"
                     f"; {L.t(L.LABELS, 'fused' if b.get('fused') else 'vision', lang)}")
        out.append({"tool": "ied", "label": L.t(L.TOOL, "ied", lang), "text": line, "verdict": b["verdict"]})
    if "loc" in T:
        b = T["loc"]
        if b.get("skipped"):
            line = L.t(L.LABELS, "not_eval", lang)
        else:
            line = f"{L.t(L.LOC, b['top'], lang)} ({L.t(L.LABELS, 'prevalent', lang)}, {L.pct(b['top_p'], lang)})"
        out.append({"tool": "loc", "label": L.t(L.TOOL, "loc", lang), "text": line, "verdict": None})
    if "sz" in T:
        b = T["sz"]
        line = f"{L.t(L.VERDICT['sz'], b['verdict'], lang)} — {L.t(L.LABELS, 'prob', lang)} {L.num(b['p_max'], lang)}"
        if edf and b.get("events"):
            line += "; " + ", ".join(f"{_mmss(e['start'])}–{_mmss(e['end'])}" for e in b["events"][:8])
        out.append({"tool": "sz", "label": L.t(L.TOOL, "sz", lang), "text": line, "verdict": b["verdict"]})
    if "abn" in T:
        b = T["abn"]
        line = (f"{L.t(L.VERDICT['abn'], b['verdict'], lang)} — {L.t(L.LABELS, 'mean_prob', lang)} {L.num(b['p_mean'], lang)}"
                f" ({L.EXPERIMENTAL['it' if lang == 'it' else 'en']})")
        out.append({"tool": "abn", "label": L.t(L.TOOL, "abn", lang), "text": line, "verdict": b["verdict"], "experimental": True})
    if "iiic" in T:
        b = T["iiic"]
        line = f"{L.t(L.IIIC, b['top'], lang)} ({L.t(L.LABELS, 'prevalent', lang)}, {L.pct(b['top_p'], lang)}; {L.EXPERIMENTAL['it' if lang == 'it' else 'en']})"
        out.append({"tool": "iiic", "label": L.t(L.TOOL, "iiic", lang), "text": line, "verdict": None, "experimental": True})
    return out


def reliability_lines(rel: dict, res: dict, lang: str) -> list[str]:
    lines = []
    for k in [k for k in ("ied", "sz", "abn") if k in res["tools"]]:
        key = "ied_fused" if k == "ied" and res["tools"]["ied"].get("fused") else k
        r = rel[key]
        lines.append(f"{L.t(L.TOOL, k, lang)}: AUROC {L.num(r['auroc'], lang)}, "
                     f"{'sensibilità' if lang == 'it' else 'sensitivity'} {L.pct(r['sensitivity'], lang)}, "
                     f"{'specificità' if lang == 'it' else 'specificity'} {L.pct(r['specificity'], lang)} "
                     f"(n={r['n']}, {'validazione incrociata 9 fold' if lang == 'it' else '9-fold cross-validation'})")
    for k in [k for k in ("loc", "iiic") if k in res["tools"]]:
        lines.append(f"{L.t(L.TOOL, k, lang)}: {'accuratezza bilanciata' if lang == 'it' else 'balanced accuracy'} {L.num(rel[k]['balanced_accuracy'], lang)}")
    return lines


def build(res: dict, meta: dict, lang: str = "it", mode: str = "pro") -> dict:
    lang = "it" if lang == "it" else "en"
    level = res["summary"]["level"]
    inp = meta.get("input", {})
    if res["kind"] == "edf":
        inp_line = f"{L.t(L.LABELS, 'edf', lang)}: {inp.get('name', '')} — {L.t(L.LABELS, 'duration', lang)} {_mmss(res['duration_s'])}"
    else:
        inp_line = f"{L.t(L.LABELS, 'image', lang)}: {inp.get('name', '')} — {L.num(res['seconds'], lang, 0)} {L.t(L.LABELS, 'seconds', lang)}"
    f = findings(res, lang)
    conclusion = L.t(L.LEVEL, level, lang) + ". " + L.t(L.NEXT, level, lang)
    m = meta.get("model", {})
    trace = (f"{L.t(L.LABELS, 'model', lang)}: ALMA-EEG (Qwen3-VL-4B + LoRA) [{m.get('adapter_label', '?')}, sha {m.get('adapter_sha12', '?')}, "
             f"{m.get('precision', '?')}] · {L.t(L.LABELS, 'thresholds', lang)}: {meta.get('thresholds_version', '?')} · "
             f"ALMA-EEG {meta.get('app_version', '?')} · {L.t(L.LABELS, 'date', lang)}: {meta.get('timestamp', datetime.now().isoformat(timespec='seconds'))}")
    sections = [{"h": L.t(L.LABELS, "input", lang), "body": [inp_line]},
                {"h": L.t(L.LABELS, "findings", lang), "body": [f"{x['label']}: {x['text']}" for x in f]},
                {"h": L.t(L.LABELS, "conclusion", lang), "body": [conclusion]},
                {"h": L.t(L.LABELS, "method", lang), "body": reliability_lines(meta.get("reliability", {}), res, lang)},
                {"h": L.t(L.LABELS, "trace", lang), "body": [trace]}]
    title = L.t(L.LABELS, "report", lang)
    disc = L.DISCLAIMER[lang]
    text = "\n\n".join([title] + [s["h"].upper() + "\n" + "\n".join(s["body"]) for s in sections] + [disc])
    return {"title": title, "level": level, "findings": f, "sections": sections, "disclaimer": disc, "text": text}


def pdf(res: dict, meta: dict, lang: str = "it", edited_text: str | None = None) -> bytes:
    from pathlib import Path
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    font = Path(__file__).resolve().parents[2] / "DejaVuSans.ttf"
    if "DejaVu" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("DejaVu", str(font)))
    rep = build(res, meta, lang)
    teal, ink, muted = colors.HexColor("#0E7490"), colors.HexColor("#0F172A"), colors.HexColor("#475569")
    st = {"h1": ParagraphStyle("h1", fontName="DejaVu", fontSize=16, leading=20, textColor=ink, spaceAfter=4),
          "h2": ParagraphStyle("h2", fontName="DejaVu", fontSize=11, leading=14, textColor=teal, spaceBefore=8, spaceAfter=3),
          "p": ParagraphStyle("p", fontName="DejaVu", fontSize=9.5, leading=13, textColor=ink),
          "small": ParagraphStyle("s", fontName="DejaVu", fontSize=7.5, leading=10, textColor=muted)}
    level_color = {"green": "#15803D", "yellow": "#B45309", "red": "#B91C1C"}[rep["level"]]
    story = [Paragraph(escape(rep["title"]), st["h1"]),
             Table([[Paragraph(f'<font color="white">{escape(L.t(L.LEVEL, rep["level"], lang))}</font>', st["p"])]],
                   colWidths=[180 * mm], style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(level_color)),
                                                            ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6),
                                                            ("BOTTOMPADDING", (0, 0), (-1, -1), 6)])),
             Spacer(1, 4 * mm)]
    if edited_text:  # referto modificato dal professionista: si stampa il suo testo, i dati restano in coda
        story += [Paragraph(escape(line) or "&nbsp;", st["p"]) for line in edited_text.splitlines()]
        story.append(Spacer(1, 4 * mm))
    for s in rep["sections"]:
        if edited_text and s["h"] in (L.t(L.LABELS, "conclusion", lang),):
            continue
        story.append(Paragraph(escape(s["h"]), st["h2"]))
        if s["h"] == L.t(L.LABELS, "findings", lang):
            rows = [[Paragraph(escape(x["label"]), st["p"]), Paragraph(escape(x["text"]), st["p"])] for x in rep["findings"]]
            story.append(Table(rows, colWidths=[62 * mm, 118 * mm], style=TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9"))])))
        else:
            story += [Paragraph(escape(b), st["small"] if s["h"] == L.t(L.LABELS, "trace", lang) else st["p"]) for b in s["body"]]

    def footer(c, doc):
        c.saveState()
        c.setFont("DejaVu", 7)
        c.setFillColor(muted)
        y = 10 * mm
        words, line, lines = rep["disclaimer"].split(), "", []
        for w in words:
            if c.stringWidth(line + " " + w, "DejaVu", 7) > 180 * mm:
                lines.append(line); line = w
            else:
                line = (line + " " + w).strip()
        lines.append(line)
        for i, ln in enumerate(reversed(lines)):
            c.drawString(15 * mm, y + i * 9, ln)
        c.drawRightString(195 * mm, 287 * mm, f"ALMA-EEG · {doc.page}")
        c.restoreState()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=15 * mm, bottomMargin=25 * mm,
                            title=rep["title"], author="ALMA-EEG")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
