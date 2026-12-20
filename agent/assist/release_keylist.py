"""Limit keyboard inputs to the player's brief. Never infer a keyboard shortcut from a game title."""
import re as _key_re
from functools import lru_cache as _cache_keys


def listed_name(raw):
    if raw==' ':return 'space'
    x=str(raw).strip().lower()
    t=_key_re.fullmatch(r'(?:key([a-z])|(?:digit|numpad)([0-9]))',x)
    if t:return t[1]or t[2]
    return {'ctrl':'control','spacebar':'space','esc':'escape','return':'enter','equal':'=',
            'minus':'-','comma':',','period':'.','bracketleft':'[','bracketright':']',
            'semicolon':';','slash':'/','backslash':'\\','quote':"'",'backquote':'\x60'}.get(x,x)

@_cache_keys(maxsize=64)
def listed_keys(controls):
    raw=controls.replace('–','-').replace('—','-').replace('−','-')
    t=raw.lower()
    keys=set()
    if _key_re.search(r'\b(?:mouse|pointer)[- ]only\b|\bonly (?:the )?mouse\b',t):return frozenset()
    for m in _key_re.finditer(r'\b(?:wasd|zqsd|esdf|ijkl|hjkl|ad|ws|dfjk|asdf|zx|zxc)\b',t):
        if m[0] not in ('ad','ws') or raw[m.start():m.end()].isupper():keys.update(m[0])
    if _key_re.search(r'\b(?:arrow(?:\s+keys?|s)|cursor keys?)\b',t) and not _key_re.search(r'\b(?:left\s*(?:/|and|or)\s*right|up\s*(?:/|and|or)\s*down)\s+arrow',t):
        keys.update(('arrowup','arrowdown','arrowleft','arrowright'))
    for direction,symbol in zip(('left','right','up','down'),'←→↑↓'):
        if (symbol in raw or _key_re.search(r'\barrow[ _-]?'+direction+r'\b|\b'+direction+r'[ _-]+(?:arrow|key)\b',t)
            or _key_re.search(r'\b'+direction.capitalize()+r'\b(?![ -]*(?:click|mouse|button|drag))',raw)
            or _key_re.search(r'\b(?:press|tap|hold|use)\s+'+direction+r'\b(?![- ]*(?:mouse|click|button))',t)):
            keys.add('arrow'+direction)
    for pair in [('up','down'),('left','right')]:
        if any(_key_re.search(r'\b'+u+r'\s*(?:/|\+|and|or)\s*'+v+r'\b(?![ -]*(?:mouse|click|button))',t)for u,v in (pair,pair[::-1])):
            keys.update('arrow'+u for u in pair)
    for m in _key_re.finditer(r'\b(?:space(?:bar)?|enter|return|escape|esc|shift|tab|backspace|delete|control|ctrl|alt|home|end|pageup|pagedown|insert|f[1-9]|f1[0-2])\b',t):
        name=m[0]
        if _key_re.search(r'\b(?:click|select|choose|click on)\s*$',t[:m.start()]):continue
        if name=='return' and raw[m.start()].islower() and not _key_re.search(r'\b(?:tap|press|hit|hold|use)\s*$',t[:m.start()]):continue
        if name in ('control','space','enter','tab','home','end','return','alt') and not (
            raw[m.start()].isupper() or _key_re.search(r'\b(?:press|hit|tap|use|hold|key)[ :\x60\'"]*$',t[:m.start()])
            or _key_re.match(r'[\s-]+(?:key|to|starts|jumps|fires|shoots|dashes|restarts)\b',t[m.end():])): continue
        keys.add(listed_name(name))
    if _key_re.search(r'\b(?:press|hit|tap)\s+any\s+key\b',t):keys.update(('space','enter'))
    for m in _key_re.finditer(r'\b([0-9])\s*(?:-|through|to)\s*([0-9])\b',t):
        if int(m[1])<=int(m[2]):keys.update(str(n)for n in range(int(m[1]),int(m[2])+1))
    for m in _key_re.finditer(r'\b(?:Key([a-zA-Z])|Digit([0-9]))\b',raw):
        keys.add((m[1]or m[2]).lower())
    for m in _key_re.finditer(r'(?<!\w)[A-Za-z0-9](?!\w)',raw):
        c=m[0]
        if c=='a'and _key_re.match(r'\s+(?!or\b|to\b|and\b|moves?\b|fires?\b|jumps?\b|key\b)[a-z]',t[m.end():]):continue
        if c.isdigit()and not (_key_re.search(r'\b(?:keys?|press|hold|hit|tap|use|or|and|select|numbers?|digits?)\s*[:=]?\s*$|[,\[\(\x60\'"/]\s*$',t[:m.start()]) or
              _key_re.match(r'(?:[,+/\x60\]"\']|\s+(?:selects|to|keys?|for|activates|starts|triggers)\b)',t[m.end():])):continue
        if c in ('a','A') and not (_key_re.search(r'(?:\b(?:press|key|hold|use|tap|hit|or|and)\s+|[/\x60\'"\[\(,+])\s*$',t[:m.start()])or
              _key_re.match(r'(?:[,/+\'"\x60\]]|\s+(?:and|or|moves|fires|attacks|jumps|to|key|button)\b)',t[m.end():])):continue
        if c.islower() and not (_key_re.search(r'(?:\b(?:press|key|hold|use|tap|hit)\s+|[/\x60\'"\[\(,+])\s*$',t[:m.start()])or
              _key_re.match(r'[,/+\'"\x60\]]',t[m.end():])):continue
        keys.add(c.lower())
    if _key_re.search(r'(?<![=])=(?![=])',raw):keys.add('=')
    keys.update(_key_re.findall(r'\b(?:press|keys?|hit|hold|tap|use)\s+([-\+;.,/])(?=\s|[.,\]]|$)',t))
    keys.update(_key_re.findall(r"""['"\x60]([-\+;.,/])['"\x60]""",raw))
    if _key_re.search(r'\b(?:type|typing|spell|enter)\s+(?:(?:the|a|each|these)\s+)?(?:words?|letters?|text|characters?|answers?|names?|sentences?)\b',t):
        keys.update('abcdefghijklmnopqrstuvwxyz0123456789')
        keys.update(('space','enter','backspace','delete'))
    return frozenset(keys)
