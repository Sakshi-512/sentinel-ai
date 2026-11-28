"""One place that decides 'pickup' and 'truck' mean the same thing, so storage, matching and search all agree."""
import re
from typing import Optional

SYNONYMS = {"pickup": "truck", "pickup truck": "truck", "pick-up": "truck", "lorry": "truck", "sedan": "car",
            "hatchback": "car", "grey": "gray", "f-150": "f150", "f 150": "f150", "f-series": "f150", "ford f-150": "f150",
            "kick scooter": "scooter", "e-scooter": "scooter", "electric scooter": "scooter", "bike": "bicycle",
            "motorbike": "motorcycle", "sport utility vehicle": "suv"}


def norm(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    s = re.sub(r"\s+", " ", str(s).strip().lower())
    return SYNONYMS.get(s, s) or None
