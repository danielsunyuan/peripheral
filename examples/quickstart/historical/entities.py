"""Historical extracts. See PROVENANCE.json and ../../notices/sentinel-core.md."""
import re

def normalize_entity_name(name: str) -> str:
    if not name:
        return name
    result = name.lower()
    result = result.replace('‘', "'").replace('’', "'")
    result = result.replace('“', '').replace('”', '')
    result = result.replace('—', ' ')
    result = result.replace('–', '-')
    result = re.sub('(\\w)\\.(?=\\w)', '\\1', result)
    result = re.sub('(\\w)\\.(\\s|$)', '\\1\\2', result)
    result = re.sub('\\s+', ' ', result).strip()
    return result
