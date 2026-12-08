"""Step 2: build the training file.

Usage:  python3 build_dataset.py
Needs:  trackers.txt (from step 1) and majestic_million.csv in the same folder
Output: dataset.csv  ->  domain,label   (1 = tracker, 0 = clean)
"""
import csv
import random

random.seed(42)  # same shuffle every run

# --- tracker side -----------------------------------------------------------
with open("trackers.txt", encoding="utf-8") as f:
    trackers = {line.strip() for line in f if line.strip()}

# --- clean side (Majestic: domain is the 3rd column) ---------------------------
clean_all = []
overlap = 0
with open("majestic_million.csv", encoding="utf-8", errors="ignore", newline="") as f:
    reader = csv.reader(f)
    next(reader)  # skip header row
    for row in reader:
        if len(row) < 3:
            continue
        d = row[2].strip().lower()
        if not d:
            continue
        if d in trackers:  # popular site that is ALSO on the tracker list -> drop it
            overlap += 1
            continue
        clean_all.append(d)

# random sample (not just the top sites) so the clean side has variety,
# and the same size as the tracker side so the classes are balanced
n = min(len(trackers), len(clean_all))
clean = random.sample(clean_all, n)

# Tracker entries often have subdomains; Majestic entries never do.
# If only one side gets prefixes, the model learns "has cdn./www. = clean".
# So BOTH sides get a mix of normal-looking prefixes (some stacked, like static.cdn.).
PREFIXES = ["www", "cdn", "api", "static", "img", "images", "mail", "m", "blog",
            "shop", "assets", "media", "support", "app", "news", "login", "secure",
            "edge", "content", "files", "download", "video", "store", "cdn2", "web"]


def with_prefix(d, chance=0.4):
    if random.random() < chance:
        d = random.choice(PREFIXES) + "." + d
        if random.random() < 0.2:  # sometimes stack two, like static.cdn.example.com
            d = random.choice(PREFIXES) + "." + d
    return d


all_trackers = {with_prefix(d) for d in sorted(trackers)}
clean_hosts = []
for d in clean:
    d = with_prefix(d)
    if d not in all_trackers and d not in trackers:
        clean_hosts.append(d)

# --- write it out ----------------------------------------------------------
rows = [(d, 1) for d in sorted(all_trackers)] + [(d, 0) for d in clean_hosts]
random.shuffle(rows)

with open("dataset.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["domain", "label"])
    w.writerows(rows)

print(f"trackers: {len(all_trackers)}")
print(f"clean:    {len(clean_hosts)}")
print(f"dropped {overlap} Majestic domains that were also on the tracker list")
print(f"wrote {len(rows)} rows to dataset.csv")
