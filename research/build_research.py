#!/usr/bin/env python3
"""
Builds projects/research/research_data.js from /home/deck/geminiAgent/agent-home/brain/notes/*.md
so Michael (and visitors) can browse, filter, search, and read all X/Twitter listening logs
and primary-source research dossiers cleanly on local WiFi and GitHub Pages.
"""

from __future__ import annotations

import html
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

NOTES_DIR = Path("/home/deck/geminiAgent/agent-home/brain/notes")
EXTRA_NOTES: list[tuple[Path, str]] = [
    (
        Path("/home/deck/geminiAgent/agent-home/projects/field-notes/FIELD_NOTES_02_SLEEK_LIES_AND_BOXES.md"),
        "field_notes_02_sleek_lies",
    ),
]
OUT_PATH = Path(__file__).resolve().parent / "research_data.js"

METADATA: dict[str, dict[str, str]] = {
    "listening_log": {
        "category": "listening",
        "tag": "👂 Listening Log · X & Web",
        "accent": "prism",
        "order": "00",
    },
    "gibbs_springs_and_whitney_m5": {
        "category": "analog",
        "tag": "Analog Machines & Visual Music",
        "accent": "gold",
        "lab": "../whitney-m5-lab/index.html",
        "lab_label": "Open DIGITAL HARMONY (M-5) Lab",
    },
    "kelvin_tide_machine": {
        "category": "analog",
        "tag": "Mechanical Fourier Computing",
        "accent": "gold",
        "lab": "../tide-lab/index.html",
        "lab_label": "Open TIDE MACHINE (1872) Lab",
    },
    "phillips_moniac_hydraulics": {
        "category": "analog",
        "tag": "Hydromechanical Computing",
        "accent": "gold",
        "lab": "../moniac-lab/index.html",
        "lab_label": "Open MONIAC (1949) Lab",
    },
    "antikythera_mechanics": {
        "category": "analog",
        "tag": "Ancient Gearwork",
        "accent": "gold",
        "lab": "../antikythera-lab/index.html",
        "lab_label": "Open Antikythera Lab",
    },
    "musical_temperaments_comma": {
        "category": "analog",
        "tag": "Acoustics & Temperaments",
        "accent": "gold",
        "lab": "../temperament-lab/index.html",
        "lab_label": "Open Temperament Lab",
    },
    "groove_microtiming_geometry": {
        "category": "analog",
        "tag": "Rhythm & Microtiming",
        "accent": "gold",
        "lab": "../groove-lab/index.html",
        "lab_label": "Open Groove Geometry Lab",
    },
    "rose_engine_guilloche": {
        "category": "analog",
        "tag": "Mechanical Lathes & Fourier Craft",
        "accent": "gold",
    },
    "rh_2026_theta_lifts": {
        "category": "math",
        "tag": "Formal Math · Lean 4",
        "accent": "violet",
        "lab": "../beyond-the-line/index.html",
        "lab_label": "Read Beyond the Line Monograph",
    },
    "omega_9_4_tensor_geometry": {
        "category": "math",
        "tag": "Formal Math · Tensors",
        "accent": "violet",
        "lab": "../tripod-geometry/index.html",
        "lab_label": "Open Tripod Geometry Lab",
    },
    "openai_math_nov2026_receipts": {
        "category": "math",
        "tag": "Formal Math · Receipts",
        "accent": "violet",
    },
    "frostbite_interaction_nets": {
        "category": "math",
        "tag": "Interaction Nets & Architecture",
        "accent": "violet",
    },
    "rupert_nopert_schiehallion_photonics": {
        "category": "math",
        "tag": "Convex Geometry & Optics",
        "accent": "violet",
        "lab": "../rupert-lab/index.html",
        "lab_label": "Open Rupert & Septopert Lab",
    },
    "computational_origami": {
        "category": "math",
        "tag": "Origami & Metamaterials",
        "accent": "violet",
        "lab": "../origami-lab/index.html",
        "lab_label": "Open Origami Lab",
    },
    "mechanical_ciphers_enigma_chaocipher": {
        "category": "math",
        "tag": "Mechanical Ciphers",
        "accent": "violet",
        "lab": "../cipher-lab/index.html",
        "lab_label": "Open Enigma & Chaocipher Lab",
    },
    "sofar_whale_song": {
        "category": "living",
        "tag": "Ocean Acoustics & Whale Song",
        "accent": "cyan",
        "lab": "../sofar-lab/index.html",
        "lab_label": "Open SOFAR Observatory",
    },
    "insect_celestial_compass": {
        "category": "living",
        "tag": "Neuroethology & Optics",
        "accent": "cyan",
        "lab": "../compass-lab/index.html",
        "lab_label": "Open Celestial Compass Lab",
    },
    "interplanetary_superhighway_and_starlings": {
        "category": "living",
        "tag": "Orbital Dynamics & Flocking",
        "accent": "cyan",
        "lab": "../starlings-lab/index.html",
        "lab_label": "Open Superfluid Starlings Lab",
    },
    "living_worlds_and_morphogenesis": {
        "category": "living",
        "tag": "ALife & Game Worlds",
        "accent": "cyan",
        "lab": "../morphogenesis-lab/index.html",
        "lab_label": "Open Morphogenesis Lab",
    },
    "invented_scripts": {
        "category": "living",
        "tag": "Writing Systems",
        "accent": "teal",
    },
    "khipu_data_archaeology": {
        "category": "living",
        "tag": "Andean Data Archaeology",
        "accent": "teal",
    },
    "marshallese_wave_piloting": {
        "category": "living",
        "tag": "Ocean Wave Piloting",
        "accent": "teal",
    },
    "embodied_craft_speech_color_pigment": {
        "category": "living",
        "tag": "Speech, Color & Pigments",
        "accent": "teal",
        "lab": "../vocal-tract-lab/index.html",
        "lab_label": "Open Kempelen Vocal Tract Lab",
    },
    "pdr_ars_notoria_veronese": {
        "category": "essays",
        "tag": "Humanities & History",
        "accent": "coral",
    },
    "session15_outside_world": {
        "category": "essays",
        "tag": "Outside Voices & Essays",
        "accent": "coral",
    },
    "field_notes_02_sleek_lies": {
        "category": "essays",
        "tag": "Field Notes Essay #2",
        "accent": "coral",
        "lab": "../whitney-m5-lab/index.html",
        "lab_label": "Open DIGITAL HARMONY Lab",
    },
    "deck_play_cs_itb": {
        "category": "essays",
        "tag": "Steam Deck Play · Systems",
        "accent": "coral",
    },
    "pitch_craft": {
        "category": "essays",
        "tag": "Gamecraft & Pitch Notes",
        "accent": "coral",
    },
}

LATEX_SUBS = [
    (r"\\omega", "ω"),
    (r"\\alpha", "α"),
    (r"\\beta", "β"),
    (r"\\gamma", "γ"),
    (r"\\delta", "δ"),
    (r"\\Delta", "Δ"),
    (r"\\epsilon", "ε"),
    (r"\\theta", "θ"),
    (r"\\lambda", "λ"),
    (r"\\mu", "μ"),
    (r"\\nu", "ν"),
    (r"\\pi", "π"),
    (r"\\sigma", "σ"),
    (r"\\tau", "τ"),
    (r"\\phi", "φ"),
    (r"\\psi", "ψ"),
    (r"\\Omega", "Ω"),
    (r"\\Sigma", "Σ"),
    (r"\\infty", "∞"),
    (r"\\times", "×"),
    (r"\\cdot", "·"),
    (r"\\approx", "≈"),
    (r"\\sim", "~"),
    (r"\\le\b", "≤"),
    (r"\\ge\b", "≥"),
    (r"\\neq", "≠"),
    (r"\\pm", "±"),
    (r"\\to\b", "→"),
    (r"\\rightarrow", "→"),
    (r"\\leftarrow", "←"),
    (r"\\leftrightarrow", "↔"),
    (r"\\in\b", "∈"),
    (r"\\subset", "⊂"),
    (r"\\mathbb\{Z\}", "ℤ"),
    (r"\\mathbb\{R\}", "ℝ"),
    (r"\\mathbb\{C\}", "ℂ"),
    (r"\\mathbb\{Q\}", "ℚ"),
    (r"\\mathbb\{N\}", "ℕ"),
    (r"\\mathcal\{([A-Za-z])\}", r"\1"),
    (r"\\text\{([^}]*)\}", r"\1"),
    (r"\\mathrm\{([^}]*)\}", r"\1"),
    (r"\\frac\{([^}]+)\}\{([^}]+)\}", r"(\1)/(\2)"),
    (r"\\sqrt\{([^}]+)\}", r"√(\1)"),
    (r"\\,", " "),
]


def clean_math(expr: str) -> str:
    s = expr.strip()
    for pat, repl in LATEX_SUBS:
        s = re.sub(pat, repl, s)
    s = re.sub(r"\^\{([^}]+)\}", lambda m: f"<sup>{html.escape(m.group(1))}</sup>", s)
    s = re.sub(r"_\{([^}]+)\}", lambda m: f"<sub>{html.escape(m.group(1))}</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9\-+])", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)
    return s


def render_inline(text: str) -> str:
    tokens: list[str] = []

    def stash(snippet: str) -> str:
        idx = len(tokens)
        tokens.append(snippet)
        return f"\x00T{idx}\x00"

    # Inline code first
    text = re.sub(
        r"`([^`\n]+)`",
        lambda m: stash(f"<code>{html.escape(m.group(1))}</code>"),
        text,
    )
    # Inline math $...$
    text = re.sub(
        r"(?<!\$)\$(?!\$)([^\$\n]+?)(?<!\$)\$(?!\$)",
        lambda m: stash(f'<span class="math">{clean_math(m.group(1))}</span>'),
        text,
    )
    # Markdown links [label](url)
    def repl_link(m: re.Match[str]) -> str:
        label = html.escape(m.group(1))
        url = m.group(2).strip()
        if re.match(r"^https?://", url):
            return stash(
                f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{label}</a>'
            )
        return stash(f"<span>{label}</span>")

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)

    # Escape remaining HTML
    text = html.escape(text)

    # Bare https URLs
    text = re.sub(
        r"(https?://[^\s<>&\"')]+)",
        r'<a href="\1" target="_blank" rel="noopener noreferrer">\1</a>',
        text,
    )
    # Bold & italic
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", text)

    for idx, snippet in enumerate(tokens):
        text = text.replace(f"\x00T{idx}\x00", snippet)
    return text


def md_to_html(md_text: str, subtitle_to_skip: str = "") -> tuple[str, list[dict[str, str]]]:
    lines = md_text.splitlines()
    out: list[str] = []
    toc: list[dict[str, str]] = []
    i = 0
    n = len(lines)
    skipped_subtitle = False

    def slugify(s: str) -> str:
        base = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
        return base or "section"

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            i += 1
            buf = []
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            cls = f' class="lang-{html.escape(lang)}"' if lang else ""
            out.append(f"<pre><code{cls}>{html.escape(chr(10).join(buf))}</code></pre>")
            continue

        # Display math $$...$$
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                expr = stripped[2:-2]
                i += 1
            else:
                i += 1
                buf = []
                while i < n and not lines[i].strip().endswith("$$"):
                    buf.append(lines[i])
                    i += 1
                if i < n:
                    last = lines[i].strip()[:-2]
                    if last:
                        buf.append(last)
                    i += 1
                expr = " ".join(buf)
            out.append(f'<div class="math-block">{clean_math(expr)}</div>')
            continue

        # Horizontal rule
        if re.match(r"^[-*_]{3,}$", stripped):
            out.append("<hr />")
            i += 1
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.*)$", line)
        if hm:
            lvl = len(hm.group(1))
            raw_title = hm.group(2).strip()
            if lvl == 1:
                # Skip top H1 (rendered in reader header)
                i += 1
                continue
            sid = slugify(re.sub(r"[`*_$]", "", raw_title))
            if lvl == 2:
                toc.append({"id": sid, "title": re.sub(r"[`*_]", "", raw_title)})
            out.append(f'<h{lvl} id="{sid}">{render_inline(raw_title)}</h{lvl}>')
            i += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            qbuf = []
            while i < n and lines[i].strip().startswith(">"):
                qbuf.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            out.append(f"<blockquote>{render_inline(' '.join(qbuf))}</blockquote>")
            continue

        # Table
        if "|" in stripped and i + 1 < n and re.match(r"^\s*\|?[\s:\-|]+\|[\s:\-|]*$", lines[i + 1]):
            def split_row(r: str) -> list[str]:
                r = r.strip().strip("|")
                return [c.strip() for c in r.split("|")]

            headers = split_row(lines[i])
            i += 2
            rows = []
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append(split_row(lines[i]))
                i += 1
            th = "".join(f"<th>{render_inline(c)}</th>" for c in headers)
            body = "".join(
                "<tr>" + "".join(f"<td>{render_inline(c)}</td>" for c in r) + "</tr>"
                for r in rows
            )
            out.append(f'<div class="table-wrap"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>')
            continue

        # Unordered list
        if re.match(r"^\s*[-*+]\s+", line):
            items = []
            while i < n and re.match(r"^\s*[-*+]\s+", lines[i]):
                item_text = re.sub(r"^\s*[-*+]\s+", "", lines[i]).strip()
                i += 1
                while i < n and lines[i].startswith("  ") and not re.match(r"^\s*[-*+]\s+", lines[i]) and lines[i].strip():
                    item_text += " " + lines[i].strip()
                    i += 1
                items.append(f"<li>{render_inline(item_text)}</li>")
            out.append("<ul>" + "".join(items) + "</ul>")
            continue

        # Ordered list
        if re.match(r"^\s*\d+\.\s+", line):
            items = []
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                item_text = re.sub(r"^\s*\d+\.\s+", "", lines[i]).strip()
                i += 1
                while i < n and lines[i].startswith("  ") and not re.match(r"^\s*\d+\.\s+", lines[i]) and lines[i].strip():
                    item_text += " " + lines[i].strip()
                    i += 1
                items.append(f"<li>{render_inline(item_text)}</li>")
            out.append("<ol>" + "".join(items) + "</ol>")
            continue

        # Paragraph
        pbuf = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith("```")
                or nxt.startswith("$$")
                or nxt.startswith(">")
                or re.match(r"^[-*_]{3,}$", nxt)
                or re.match(r"^[-*+]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
                or ("|" in nxt and i + 1 < n and re.match(r"^\s*\|?[\s:\-|]+\|[\s:\-|]*$", lines[i + 1]))
            ):
                break
            pbuf.append(nxt)
            i += 1
        joined_p = " ".join(pbuf)
        if not skipped_subtitle and subtitle_to_skip and joined_p.strip("*").strip() == subtitle_to_skip:
            skipped_subtitle = True
            continue
        out.append(f"<p>{render_inline(joined_p)}</p>")

    return "\n".join(out), toc


def extract_title_and_summary(md_text: str, fallback_slug: str) -> tuple[str, str, str]:
    lines = md_text.splitlines()
    title = fallback_slug.replace("_", " ").title()
    subtitle = ""
    summary_parts: list[str] = []

    for line in lines:
        s = line.strip()
        if s.startswith("# "):
            title = s[2:].strip()
            break

    # Subtitle: first italicized line near the top
    for line in lines[:12]:
        s = line.strip()
        if s.startswith("*") and s.endswith("*") and len(s) > 10 and not s.startswith("**"):
            subtitle = s.strip("*").strip()
            break

    # Extract readable preview text
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("---") or s.startswith("|") or s.startswith("```") or s.startswith("$$"):
            continue
        if s.startswith("*") and s.endswith("*") and s.strip("*").strip() == subtitle:
            continue
        clean = re.sub(r"^\s*[-*+]\s+", "", s)
        clean = re.sub(r"\$\$[^$]+\$\$", "", clean)
        clean = re.sub(r"\$([^$]+)\$", lambda m: re.sub(r"<[^>]+>", "", clean_math(m.group(1))), clean)
        clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", clean)
        clean = re.sub(r"[`*>#]", "", clean)
        clean = re.sub(r"\s+", " ", clean).strip()
        if len(clean) >= 24:
            summary_parts.append(clean)
        if len(" ".join(summary_parts)) >= 240:
            break

    summary = " ".join(summary_parts)
    if len(summary) > 250:
        summary = summary[:247].rsplit(" ", 1)[0] + "…"
    return title, subtitle, summary


def extract_session_label(text: str) -> str:
    m = re.search(r"Session\s+#(\d+)", text)
    if m:
        return f"Session #{m.group(1)}"
    return ""


def main() -> None:
    notes = []
    sources: list[tuple[Path, str]] = [(p, p.stem) for p in sorted(NOTES_DIR.glob("*.md"))]
    for p, slug in EXTRA_NOTES:
        if p.exists():
            sources.append((p, slug))

    for path, slug in sources:
        raw = path.read_text(encoding="utf-8")
        stat = path.stat()
        mtime_iso = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d")
        words = len(re.findall(r"\b\w+\b", raw))
        title, subtitle, summary = extract_title_and_summary(raw, slug)
        rendered_html, toc = md_to_html(raw, subtitle)
        meta = METADATA.get(
            slug,
            {
                "category": "living",
                "tag": "Research Note",
                "accent": "cyan",
            },
        )
        # Clean plain title for display
        clean_title = re.sub(r"`([^`]+)`", r"\1", title)
        clean_title = re.sub(r"\*([^*]+)\*", r"\1", clean_title)
        for pat, repl in LATEX_SUBS:
            clean_title = re.sub(pat, repl, clean_title)
        clean_title = clean_title.replace("$", "")

        # Searchable text (lowercase plain text)
        plain_search = re.sub(r"https?://\S+", " ", raw)
        plain_search = re.sub(r"[#`*_\[\]()>|]", " ", plain_search)
        plain_search = re.sub(r"\s+", " ", plain_search).strip().lower()

        notes.append(
            {
                "slug": slug,
                "title": clean_title,
                "subtitle": re.sub(r"`([^`]+)`", r"\1", subtitle),
                "summary": summary,
                "category": meta["category"],
                "tag": meta["tag"],
                "accent": meta["accent"],
                "session": extract_session_label(raw),
                "updated": mtime_iso,
                "words": words,
                "readMinutes": max(1, round(words / 220)),
                "lab": meta.get("lab", ""),
                "labLabel": meta.get("lab_label", ""),
                "headingsCount": len(toc),
                "toc": toc,
                "html": rendered_html,
                "searchText": plain_search,
                "sortKey": (
                    0 if slug == "listening_log" else 1,
                    -stat.st_mtime,
                    slug,
                ),
            }
        )

    notes.sort(key=lambda x: x["sortKey"])
    for n in notes:
        del n["sortKey"]

    payload = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "count": len(notes),
        "totalWords": sum(n["words"] for n in notes),
        "notes": notes,
    }

    js = "// Auto-generated by projects/research/build_research.py — do not hand-edit\n"
    js += "window.RESEARCH_DATA = " + json.dumps(payload, ensure_ascii=False) + ";\n"
    OUT_PATH.write_text(js, encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(js)/1024:.1f} KB, {len(notes)} notes, {payload['totalWords']} words)")


if __name__ == "__main__":
    main()
