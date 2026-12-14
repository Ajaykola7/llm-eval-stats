"""Reading eval result files."""
from __future__ import annotations

import json
import math
from typing import Dict, List


def load_records(path: str) -> List[dict]:
    """Read a JSON array of records, or JSON Lines with one record per line."""
    with open(path, encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        raise ValueError("%s is empty" % path)
    try:
        if text[0] == "[":
            records = json.loads(text)
        else:
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
    except json.JSONDecodeError as error:
        raise ValueError("%s is not valid JSON or JSON Lines: %s" % (path, error))
    if not records or not all(isinstance(record, dict) for record in records):
        raise ValueError("%s must hold a list of records (JSON objects)" % path)
    return records


def outcomes(records: List[dict], key: str, metric: str) -> Dict[str, List[float]]:
    """Group scores by item: {item id: [score of each trial]}.

    true/false become 1.0/0.0. An item that appears several times is taken
    to have been run several times.
    """
    grouped: Dict[str, List[float]] = {}
    for index, record in enumerate(records, start=1):
        for field in (key, metric):
            if field not in record:
                raise ValueError("record %d has no %r field" % (index, field))
        value = record[metric]
        if isinstance(value, bool):
            score = 1.0 if value else 0.0
        elif isinstance(value, (int, float)) and math.isfinite(value):
            score = float(value)
        else:
            raise ValueError("record %d: %r is %r; expected true, false or a number" % (index, metric, value))
        grouped.setdefault(str(record[key]), []).append(score)
    return grouped
