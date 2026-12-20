"""Use an explicit instruction to consult the opening image for missing keys.
This module sees only the short brief and high-confidence lines in the image.
"""
import re
from .bindings import listed_keys
from .motion_alternatives import shared_motion

START=re.compile(r'(?m)(^|[.;!\n]\s*)(Space(?:bar)?|Enter|Return|[A-Z])\s+(starts|begins|restarts)(?:\s+(?:the\s+)?game)?(?=\s*(?:[.;!\n]|$))')
READ=re.compile(r'\b(?:see|look at|shown on|listed on|given on|check|read)\s+(?:the )?(?:opening |start |title |first |main )?(?:screen|menu)\b',re.I)

def declared(text):
    def start(m):
        return m[1]+'Press '+m[2]+' to '+m[3][:-1]
    return START.sub(start,text)

def supplement(info,rows):
    text=declared(info['controls'])
    original=dict(info,controls=text)
    if not READ.search(text) or not rows:return original
    lines=[str(line).strip() for line,conf,*_ in rows if float(conf)>=.92]
    if not lines:return original
    # Require a keyboard instruction *and* an independent label on that screen.
    # Avoid reading ordinary prose, commands or names as additional controls.
    names={}
    for line in lines:
        for token in re.finditer(r'(?<![A-Za-z])([A-Za-z]{0,12})\[([A-Z])\]([a-z]{1,12})\b',line):
            label=''.join(token.groups()).lower()
            names.setdefault(token[2],set()).add(label)
    extra={}
    for line in lines:
        m=re.fullmatch(r'(?i:(toggle|activate|select|switch|use)\s+[a-z ]{2,32}\s+(?:with|using)\s+)([A-Z]{2,6})[.!]?',line)
        if not m:continue
        if not re.search(r'\b'+m[1]+r'\w*\b',text,re.I):continue
        group=m[2]
        if len(set(group))!=len(group) or not all(len(names.get(k,()))==1 for k in group):continue
        for k in group:
            label=next(iter(names[k]))
            if re.search(r'pause|mute|music|quit|exit|restart|reset|sound|cheat|menu|debug|help|save|load',label):return original
            extra.setdefault(k,set()).add(m[1].lower()+' '+label)
    if not extra or any(len(v)>1 for v in extra.values()):return original
    existing=listed_keys(text)
    if any(k.lower() in existing for k in extra):return original
    out=text.rstrip(' .')+'. '+' '.join('Press '+k+' to '+next(iter(words))+'.' for k,words in extra.items())
    trial=dict(info,controls=out)
    try:base=shared_motion(original);book=shared_motion(trial)
    except (KeyError,ValueError,IndexError,AssertionError):return original
    # Never overrule the movement/menu contract, or retire an existing action.
    if (base.begin,base.retry,base.active['direction'],base.pointer)!=(book.begin,book.retry,book.active['direction'],book.pointer):return original
    def functional(b):return {k.lower()for j,k in enumerate(b.active['special'],9)if b.key_permission(j)}
    if functional(book)!=functional(base)|{k.lower()for k in extra}:return original
    return trial
