import datetime
import dateutil.parser as dateparser
from worker.collectors.base_collector import BaseCollector

def parse_date_to_naive_utc(date_str: str) -> datetime.datetime | None:
    """Parse a date string and convert to naive UTC datetime.

    If the parsed date is timezone-aware, converts to UTC then strips tzinfo.
    If the parsed date is naive (no timezone), returns as-is (assumed UTC).
    """
    try:
        parsed = dateparser.parse(date_str)
        if parsed is None:
            return None
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(datetime.timezone.utc).replace(tzinfo=None)
        return parsed
    except Exception:
        return None

class BaseWebCollector(BaseCollector):
    def clean_url(self, url: str) -> str:
        return url.split("?")[0].split("#")[0]
