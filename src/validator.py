import re

DIGITS = str.maketrans("OIBSZ", "01852")
LETTERS = str.maketrans("01852", "OIBSZ")
MASKS = ["LLDD" + "L" * n + "DDDD" for n in (1, 2, 3)] + ["DDBHDDDDLL"]


def normalize(raw):
    text = re.sub("[^A-Z0-9]", "", raw.upper())
    candidates = []
    for mask in MASKS:
        if len(text) != len(mask):
            continue
        value = []
        for char, kind in zip(text, mask):
            if kind == "L":
                char = char.translate(LETTERS)
                valid = char.isalpha()
            elif kind == "D":
                char = char.translate(DIGITS)
                valid = char.isdigit()
            else:
                valid = char == kind
            if not valid:
                break
            value.append(char)
        else:
            corrected = "".join(value)
            candidates.append((sum(a != b for a, b in zip(text, corrected)), corrected))
    if candidates:
        changes, result = min(candidates)
        return result, "corrected" if changes else "matched"
    return text, "other format" if text else "unreadable"

