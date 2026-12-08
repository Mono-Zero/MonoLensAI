"""Step 1: turn the saved tracking list into a clean, deduped domain list.

Usage:  python3 clean_trackers.py DTD
Output: trackers.txt  (one lowercase domain per line)
"""
import re
import sys

src = sys.argv[1] if len(sys.argv) > 1 else "DTD"
out = "trackers.txt"

# a plain domain: labels of letters/digits/hyphens joined by dots
domain_re = re.compile(r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+$")

domains = set()
with open(src, encoding="utf-8", errors="ignore") as f:
    for line in f:
        line = line.split("#")[0].strip().lower()  # drop comments
        for token in line.split():
            if token.split(".")[-1].isdigit():  # skips IPs like 0.0.0.0
                continue
            if domain_re.match(token):
                domains.add(token)

with open(out, "w", encoding="utf-8") as f:
    f.write("\n".join(sorted(domains)) + "\n")

print(f"read {src}, wrote {len(domains)} unique domains to {out}")
