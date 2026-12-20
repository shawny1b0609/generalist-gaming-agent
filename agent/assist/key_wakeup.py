"""Only confirm a supplied start key. Never infer a key from distorted text."""
import re
def matches(lines,key):
    if not key:return False
    def words(s):
        return re.sub(r'[^A-Z0-9]','',s.upper()).translate(str.maketrans('501','SOI'))
    name=words(key)
    if not name:return False
    if name=='SPACE':name=r'SPACE(?:BAR)?'
    elif name=='ENTER':name=r'(?:ENTER|RETURN)'
    pattern=r'(?:PRESS|HIT|TAP)(?:THE)?'+name+r'(?:KEY)?TO(?:S{1,2}TART|BEGIN|PLAY)(?:GAME|AGAIN)?'
    for line in lines:
        if line.get('conf',0)<.55:continue
        t=words(line['text'])
        if re.fullmatch(pattern,t):return True
    return False
