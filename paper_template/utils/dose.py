# paper_template/utils/dose.py
import re
from typing import List, Dict
from .normalization import canonical_freq_tokens

DOSE_PAT = re.compile(r"\\b(\\d+(?:\\.\\d+)?)\\s?(mg|mcg|g|ml|mL|units|iu|%)\\b", re.I)

def extract_doses(answer: str):
    out = []
    for m in DOSE_PAT.finditer(answer or ""):
        val = float(m.group(1))
        unit = m.group(2).lower()
        out.append({"value": val, "unit": unit, "span": m.group(0)})
    return out

def _format_combo_dose(dose_txt: str, unit: str) -> str:
    numbers = re.findall(r"\d+(?:\.\d+)?", dose_txt or "")
    if not numbers:
        return (dose_txt or "").strip()
    primary = numbers[0]
    components = [f"{n} {unit}" for n in numbers]
    if len(components) == 1:
        return components[0]
    rest = ", ".join(components[1:])
    return f"{components[0]} (includes {rest})"

def emit_canonical_dose_lines(gold_doses: List[Dict], freq_aliases: Dict[str,str]) -> str:
    if not gold_doses:
        return ""
    lines = []
    for g in gold_doses:
        dose_txt = (g.get("dose") or "").strip()
        unit = (g.get("unit") or "mg").lower()
        freq_txt = (g.get("freq") or "").strip()
        freq_tokens = canonical_freq_tokens(freq_txt, freq_aliases)
        freq_ordered = []
        if freq_txt:
            freq_ordered.append(freq_txt.lower())
        for tok in freq_tokens:
            if tok not in freq_ordered:
                freq_ordered.append(tok)
        freq_segment = " ".join(freq_ordered).strip()
        formatted_dose = _format_combo_dose(dose_txt, unit)
        drug = (g.get("drug") or "").strip()
        label = f"{formatted_dose}" if not drug else f"{drug}: {formatted_dose}"
        if freq_segment:
            label = f"{label} {freq_segment}"
        lines.append(f"- {label}")
    if not lines:
        return ""
    return "**Dose/Frequency (gold-aligned):**\n" + "\n".join(lines)

def dose_accuracy_debug(answer: str, gold_doses: List[Dict], freq_aliases: Dict[str,str]) -> List[Dict]:
    """
    Return a row per gold dose explaining match status.
    """
    rows = []
    parsed = extract_doses(answer)
    freqs_answer = set()
    for tok in ["q8h","q12h","bid","tid","qid","daily","qhs","prn","qod","q4-6h"]:
        if re.search(rf"\\b{tok}\\b", (answer or "").lower()):
            freqs_answer.add(tok)

    for g in gold_doses:
        row = {"gold": g, "dose_match": False, "freq_match": False, "why": []}
        # dose match
        unit = (g.get("unit") or "").lower()
        gmin, gmax = g.get("min_mg"), g.get("max_mg")
        matched_dose = False
        for p in parsed:
            if p["unit"] != unit: continue
            if gmin is not None and gmax is not None:
                if gmin <= p["value"] <= gmax:
                    matched_dose = True; break
            else:
                # fallback exact text
                if (g.get("dose") or "").lower() == p["span"].lower():
                    matched_dose = True; break
        if matched_dose:
            row["dose_match"] = True
        else:
            row["why"].append("no numeric match within range or exact string")

        # freq match
        gold_freq_tokens = set(canonical_freq_tokens(g.get("freq") or "", freq_aliases))
        if gold_freq_tokens and (gold_freq_tokens & freqs_answer):
            row["freq_match"] = True
        elif gold_freq_tokens:
            row["why"].append(f"missing freq tokens: {sorted(gold_freq_tokens)}")

        rows.append(row)
    return rows
