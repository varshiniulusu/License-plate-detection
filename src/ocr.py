from dataclasses import dataclass
from string import ascii_uppercase, digits

from src.preprocessing import enhance
from src.validator import normalize


@dataclass
class Reading:
    raw: str
    number: str
    status: str
    confidence: float
    variant: str


def recognize(reader, crop):
    results = []
    for variant, image in zip(("original", "enhanced", "threshold"), (crop, *enhance(crop))):
        parts = reader.readtext(image, allowlist=ascii_uppercase + digits, detail=1)
        # Group boxes into rows before joining fragments of two-line plates.
        rows = []
        for box, word, score in sorted(parts, key=lambda part: min(p[1] for p in part[0])):
            x = min(p[0] for p in box)
            top, bottom = min(p[1] for p in box), max(p[1] for p in box)
            center = (top + bottom) / 2
            if not rows or center - rows[-1][0] > .6 * max(1, bottom - top):
                rows.append((center, []))
            rows[-1][1].append((x, word, score))
        tokens = [item for _, row in rows for item in sorted(row)]
        raw = " ".join(word for _, word, _ in tokens)
        confidence = sum(len(w)*s for _, w, s in tokens) / max(1, sum(len(w) for _, w, _ in tokens))
        number, status = normalize(raw)
        results.append(Reading(raw, number, status, float(confidence), variant))
    return results


def best(readings, threshold=0):
    eligible = [r for r in readings if r.number and r.confidence >= threshold]
    return max(eligible or readings, key=lambda r: (r.status in ("matched", "corrected"), r.confidence))

