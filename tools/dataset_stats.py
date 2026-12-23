import json
from collections import Counter

with open('data/Df_pro_V2.json', encoding='utf-8') as f:
    data = json.load(f)
if isinstance(data, dict):
    entries = data.get('data') or data.get('samples') or []
    if not entries:
        # maybe dict keyed by path
        entries = list(data.values())
else:
    entries = data
print('entries', len(entries))
print('keys', list(entries[0].keys()))
c = Counter(e.get('top_cat') for e in entries)
print('top_cats', len(c))
for k, v in c.most_common():
    print(v, k)
subs = {(e.get('top_cat'), e.get('sub_cat')) for e in entries}
print('pairs', len(subs))
print('subcats_unique', len({e.get('sub_cat') for e in entries}))
empty = sum(1 for e in entries if not str(e.get('caption', '')).strip())
print('no_caption', empty)
