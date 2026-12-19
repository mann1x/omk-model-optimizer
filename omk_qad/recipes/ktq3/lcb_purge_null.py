# SPDX-License-Identifier: Apache-2.0
"""Delete the cached LCB "failures" a killed eval leaves behind (bm-934 4B chain, drain safety).

Killing an LCB eval makes every pending request fail against the dead server; omnimergekit's lcb shim caches those as
responses (empty completion, completion_tokens None, gen_secs ~0) and a resume scores them as wrong answers
(omnimergekit eval/lcb/lcb_cache_integrity.py). This removes exactly those rows so a resume regenerates them.

  python lcb_purge_null.py DB [DB ...]      prints removed task ids per db
"""

import sys

from sqlitedict import SqliteDict

for db in sys.argv[1:]:
    with SqliteDict(db, tablename="responses", autocommit=True) as d:
        bad = [k for k in list(d.keys())
               if not (d[k] or {}).get("completion") and (d[k] or {}).get("completion_tokens") is None]
        for k in bad:
            del d[k]
        print(f"LCB_PURGE {db}: removed {len(bad)} null rows {bad[:8]}")
