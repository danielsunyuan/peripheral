"""Historical extracts. See PROVENANCE.json and ../../notices/sentinel-natural-language-processing.md."""
import re

def normalize(s: str) -> str:
    return re.sub('\\s+', ' ', s).strip().lower()

def tokenize_name(name: str) -> list[str]:
    return [t for t in re.split('[^\\wÀ-ÖØ-öø-ÿ]+', name) if t]
