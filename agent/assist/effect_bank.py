"""One short description for each *effect*, computed once from a player's own instructions.
The key names are intentionally discarded after the interpreter binds the effects.
"""
import re,os,hashlib
from functools import lru_cache
from pathlib import Path
import numpy as np
from .contract import has,read_book,without_keys,HOLD,RESTART,ADMIN,START
from .briefing import encode,identity,decode
WIDTH=384
SLOTS=18

DIRECTIONS=('left','right','down','up')
FUNCTIONS=r'\b(?:thrust|throw|fire|shoot|jump|leap|dash|dive|drop|dig|attack|build|place|accelerate|brake|reverse|charge|release|run|walk|rotate|turn|fly|swim|punch|climb|defend|fire|tap|stop|kick|explode|push|flip|aim|strike|shoots|fires|throws|jumps|boost|steer|throttle)(?:s|es|ing)?\b'
def pieces(controls):
    controls=re.sub(r'\b(?:[A-Z],\s*)+[A-Z] (?:and|or) [A-Z](?= to )',lambda m:m[0].replace(',', ' or'),controls)
    controls=re.sub(r' and (?=(?:Up|Down|Left|Right) (?:reverse|thrust|jump|drop|charge|brake|accelerate))','; ',controls)
    return [v.strip()for v in re.split(r'[.;!\n]+|\s*,\s*(?=(?:or |and )?(?:press |hold |use )?(?:[A-Z]\b|[Uu]p\b|[Dd]own\b|[Ll]eft\b|[Rr]ight\b|[Ss]pace\b))',controls) if v.strip()]
def named(s,k):
    return re.search(r'\b'+re.escape(k.upper()if len(k)==1 else k)+r'\b',s,0 if len(k)==1 else re.I)
def readable(s,book):
    s=re.sub(r'\ba key (?=at|toward|in|on|to open)','a token ',s,flags=re.I)
    s=without_keys(s,book.physical)
    s=re.sub(r'\b(?:and )?or(?: or)+\b',' ',s)
    s=' '.join(s.split())
    return ' '.join(re.sub(r'\b(?:or the|in play)\b',' ',s).split()).strip(':- .')
def per_control(parts,book):
    """Split 'X fires right and Y fires left'. Preserve shared lists like 'X or Y to fire'."""
    special=book.active['special']
    if not special:return parts
    binding='|'.join(re.escape(k.upper())if len(k)==1 else '(?i:'+re.escape(k)+')' for k in special)
    slot=r'\b(?:'+binding+r')\b'
    edge=r'(?:\s+(?i:or|and|while|but)\s+|\s*/\s*)(?=(?:(?i:press|tap|hold|use|the)\s+)*'+slot+r')'
    def does_something(s):
        found=list(re.finditer(slot,s))
        if not found:return False
        remainder=s[found[-1].end():]
        # The first half of a list has no separate action.
        return bool(re.search(r'\b(?!(?:and|or|but|the|press|key|hold|while|tap|use|to|for|with)\b)[a-z]{2,}',remainder,re.I))
    out=[]
    for piece in parts:
        pos=0
        for sep in re.finditer(edge,piece):
            before=piece[pos:sep.start()]
            if does_something(before) and does_something(piece[sep.end():]):
                out.append(before.strip())
                pos=sep.end()
        out.append(piece[pos:].strip())
    return out

def disambiguate(effects):
    # If instructions assign several controls one shared phrase, the only
    # observable distinction is their order in that phrase. Do not invent roles.
    labels=effects[9:15]
    for i,phrase in enumerate(labels):
        n=labels.count(phrase)
        if phrase and n>1:
            effects[i+9]=phrase+'. Listed option '+str(labels[:i].count(phrase)+1)+' of '+str(n)
    return effects

def describe_axes(book):
    """Make the shared description agree with a restricted directional mask."""
    from dataclasses import replace
    axes=tuple(i for i in range(9) if book.key_permission(i))
    if axes in ((4,), (1,4,7), (3,4,5), (1,3,4,5,7), tuple(range(9))):return book
    names=[DIRECTIONS[i]for i,j in enumerate((1,7,3,5)) if j in axes]
    if not names:return book
    desc='Move '+', '.join(names)
    if any(i in axes for i in (0,2,6,8)):desc+=' or combine those directions'
    effects=re.sub(r'^Move (?:one step )?in (?:four|eight) directions',desc,book.effects)
    return replace(book,effects=effects)
def chart(info,book=None,separate=False):
    if book is None:book=read_book(info)
    s=info['controls']
    parts=pieces(s)
    if separate:parts=per_control(parts,book)
    k=book.active
    valid=book.mask()
    effects=['']*SLOTS
    # Direction is a semantic coordinate. In a racing game, for example, the same
    # reverse direction may have been explicitly assigned to the accelerator.
    direction=[]
    for name in DIRECTIONS:
        phrases=[]
        for part in parts:
            if not has(r'\b'+name+r'\b(?![- ]*(?:mouse|button|click))',part):continue
            # An inactive letter may be an alternative binding for the same arrow.
            # Do not discard the effect just because both names were in the clause.
            named_keys=[(i,key) for i,key in enumerate(k['special'],9)if named(part,key)]
            if named_keys:
                if any(valid[i] for i,key in named_keys):continue
                if not has(r'\bor\b.*\barrows?\b',part):continue
            if has(FUNCTIONS,part):
                phrase=readable(part,book)
                if named_keys and phrase:
                    phrase=phrase.partition(',')[0].strip()
                    phrase=re.sub(r'^(?:(?:and|or|the)\s+|[a-z]\s*/\s*)+','',phrase)
                    if has(HOLD,part):phrase='Hold '+phrase
                if phrase and phrase not in phrases:phrases.append(phrase)
        direction.append(' '.join(phrases)[:115])
    for i in range(9):
        if not valid[i]:continue
        if i==4:
            effects[i]='Wait without pressing a key'
            continue
        x,y=divmod(i,3)
        ids=([x//2]if x!=1 else [])+([2+y//2]if y!=1 else [])
        op='Move one step 'if book.discrete else 'Move '
        effect=' and '.join(DIRECTIONS[n]for n in ids)
        more='. '.join(dict.fromkeys(direction[n]for n in ids if direction[n]))
        effects[i]=op+effect+('. '+more if more else '')
    for i,name in enumerate(k['special'],9):
        if not valid[i]:continue
        fragments=[]
        for n,part in enumerate(parts):
            if not named(part,name):continue
            if has(ADMIN+'|'+START+'|'+RESTART,part) and not has(FUNCTIONS,part):continue
            clean=readable(part,book)
            if n>0 and not has(FUNCTIONS,part) and not has(r'\b(?:first|cooldown|ready)\b',part) and not (separate and has(r'\b(?:toggle|activate|select|switch|use)\w*\s',part)):
                for earlier in reversed(parts[max(0,n-4):n]):
                    verb=re.search(FUNCTIONS,earlier,re.I)
                    if verb:
                        clean=verb[0].lower()+' '+clean
                        break
            if clean and clean not in fragments:fragments.append(clean)
        held=i in book.held_functions and any(named(p,name)and has(HOLD,p)for p in parts)
        effects[i]=('Hold ' if held else 'Tap ')+('. '.join(fragments)[:150] or 'action')
    effects[15]='Release mouse buttons'
    for b in (1,2):
        if not valid[15+b]:continue
        text=[]
        for part in parts:
            right=has(r'\bright[- ](?:mouse|click|button)|\brmb\b',part)
            if b==1 and right and not has(r'\bleft\b',part):continue
            if b==2 and not right:continue
            if has(r'\b(?:click|mouse|pointer|drag|cursor|lmb|rmb|tap|clicking)\b',part):
                if not has(START+'|'+RESTART,part)or has(FUNCTIONS,part):
                    item=readable(part,book)
                    if item:text.append(item)
        effects[15+b]=('Hold 'if b in book.held_buttons else 'Click ')+('primary'if b==1 else 'secondary')+' button. '+'. '.join(text)[:148]
    assert (np.array(effects,dtype=str)!='').tolist()==valid.tolist()
    return tuple(disambiguate(effects) if separate else effects)

@lru_cache(maxsize=512)
def table(row):
    # No disk writes at play time. Encode unseen action text in one batch on opening.
    codes=np.zeros((SLOTS,WIDTH),np.float32)
    missing=[]
    for i,text in enumerate(row):
        if not text:continue
        missing.append(i)
    if missing:
        if len(missing)%2:missing.append(missing[-1])
        paired=[dict(description=row[a],controls=row[b])for a,b in zip(missing[::2],missing[1::2])]
        codes[missing]=encode(paired).reshape(-1,WIDTH)
    return codes
def vector(info,book=None,zero=False,separate=False):
    if book is None:book=read_book(info)
    if separate:book=describe_axes(book)
    base=book.vector(zero)
    per_key=table(chart(info,book,separate))if not zero else np.zeros((SLOTS,WIDTH),np.float32)
    return np.concatenate([base[:768],per_key.reshape(-1),base[768:]])
