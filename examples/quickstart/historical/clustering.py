"""Historical extracts. See PROVENANCE.json and ../../notices/sentinel-story-clustering.md."""

def jaccard_similarity(set1: set[str], set2: set[str]) -> float:
    if not set1 or not set2:
        return 0.0
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return intersection / union if union > 0 else 0.0
