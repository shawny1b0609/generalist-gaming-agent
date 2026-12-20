"""One-off text reading and physical key bindings. No game names or per-game strategies."""
import os,re,hashlib,json
import numpy as np
from pathlib import Path
from .fast_text import embed
ARROWS=('ArrowLeft','ArrowRight','ArrowDown','ArrowUp')
WASD=('a','d','s','w')
NKEY=15
def layout(brief):
    s=brief['controls']
    low=s.lower()
    directions=WASD if re.search(r'\bwasd\b|w\s*[/,]\s*a\s*[/,]\s*s\s*[/,]\s*d\b',low) else ARROWS if 'arrow' in low else (None,)*4
    # Accept an explicit physical key -> movement direction map in any order.
    # Require all four directions to avoid interpreting "fire left" as "move left".
    pairs=re.findall(r"\b([a-z])\s+(?:key\s+)?(?:moves?|steers?|walks?|flies?|goes|go)\s+(?:to\s+the\s+)?(left|right|down|up)\b",low)
    mapped={where:key for key,where in pairs}
    if len(pairs)==len(mapped)==len(set(mapped.values()))==4:
        directions=tuple(mapped[k] for k in ('left','right','down','up'))
    specials=[]
    for m in re.finditer(r"\b(?:[A-Z]|[Ss]pace|[Ee]nter|[Ee]scape|[Ss]hift)\b",s):
        k=m.group()
        if k in ('A','I') and re.search(r'(?:^|[.?!])\s*$',s[:m.start()]) and not s[m.end():].lstrip().lower().startswith(('to ','key ','moves ','fires ')):continue
        k=k.lower() if len(k)==1 else k.title()
        if k not in specials and k not in directions:specials.append(k)
    if 'any key' in low and 'Space' not in specials:specials.insert(0,'Space')
    if len(specials)>6:raise ValueError('too many function keys '+str(specials))
    mouse=bool(re.search(r'\b(?:click|mouse|hover|pointer)',low))
    mask=[1]*9+[int(i<len(specials))for i in range(6)]
    horizontal=bool(re.search(r'\b(horizontal (?:movement )?only|left (?:or|and) right only|only (?:move )?(?:left and right|horizontally))\b',low))
    no_down=bool(re.search(r'\bleft,\s*right(?:,)?\s+and up only\b',low))
    for i in range(9):
        if no_down and i%3==0:mask[i]=0
        if horizontal and i%3!=1:mask[i]=0
        if (not directions[0] and i!=4) or (('four directions' in low or 'grid step' in low) and i in (0,2,6,8)):mask[i]=0
    return dict(direction=list(directions),special=specials,mask=mask,mouse=[1,int(mouse),int(mouse and 'right' in low)])
def decode(lay,index):
    if index>=9:return [lay['special'][index-9]]
    x,y=divmod(index,3)
    return [k for k in (lay['direction'][x//2] if x!=1 else None,lay['direction'][2+y//2]if y!=1 else None)if k]
def identity(b):
    return hashlib.sha256((b['description'].strip()+'\n'+b['controls'].strip()).encode()).hexdigest()
def encode(briefs):
    return embed(Path(__file__).resolve().parent,briefs)
def frozen(b):
    return encode([b])[0]
def features(b,ablate=False):
    l=layout(b)
    x=frozen(b) if not ablate else np.zeros(768,dtype=np.float32)
    return np.concatenate((x*10,np.asarray(l['mask']+l['mouse'],dtype=np.float32)))
