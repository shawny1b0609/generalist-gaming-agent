"""Link a tutorial's explicit control descriptions to later status warnings.
Retain these associations for one game only. Do not invent new keys."""
from collections import defaultdict
import re
from .visible_totals import locate

def notice(lines):
    v=' '.join(s['text'].lower()for s in lines if s['conf']>.60)
    for glyph,letter in zip('501','soi'):
        v=re.sub(r'(?<=[a-z])'+glyph+'|'+glyph+'(?=[a-z])',letter,v)
    v=re.sub(r'(?<=[a-z])55','ss',v)
    return v

class Effects:
    def __init__(self):
        self.keys={}
        self.times={}
        self.hidden=0
        self.last=-999
        self.alarm=False
        self.observed=False
        self.attempts=0
    def read(self,lines,t,stage,key):
        words=notice(lines)
        if stage in ('repeat','single') and key:
            found=re.search(r'\b(?:[pf]ress|tap|push|hit)\s+(?:key\s+)?\w\b\s*'
                            r'(?:(?:multiple times|several times|rapidly|repeatedly)\b\s*)?'
                            r'(?:to\b\s*)?((?:boost|charge|activate|raise|balance|restore|refill|reset)\b.{0,56})',words)
            if found:
                phrase=found[1]
                role=None
                if re.search(r'\b(?:balance|restore|refill|reset)\b',phrase):role='restore'
                elif re.search(r'\b(?:boost|charge|activate|raise)\b',phrase):
                    if re.search(r'\b(?:shield|armor|regeneration|defence|defense)',phrase):role='protect'
                    elif re.search(r'\b(?:missile|rocket|bomb|torpedo)',phrase):role='secondary'
                    elif re.search(r'\b(?:machine|gun|fire|shot|laser)\b',phrase):role='fire'
                if role:self.keys[role]=key
            return
        self.observed=bool(re.search(r'\b(?:shield|armor|defen[cs]e)\W+(?:of[fet]?\w{2,6}|down|depleted|empty|low)\b',words))
        if self.observed:
            self.alarm=True
            self.hidden=0
        else:
            self.hidden+=1
            if self.hidden>=2:
                self.alarm=False
                self.attempts=0
    def pick(self,t,targets,urgent):
        if self.alarm and t-self.last>22:
            roles=['restore','protect'] if self.attempts%2==0 else ['protect','restore']
            name=next((r for r in roles if r in self.keys),None)
            if name:
                self.attempts+=1
                self.last=t
                return [self.keys[name]]*(1 if name=='restore' else 3),name
        if not self.alarm and targets>=3 and not urgent and 'secondary' in self.keys and t-self.times.get('secondary',-999)>48:
            self.times['secondary']=t
            return [self.keys['secondary']]*2,'secondary'
        return [],None

class Trial:
    """Compare a few lateral safety margins by their actual end cards."""
    def __init__(self):
        self.values=defaultdict(list)
        self.active=0
        self.last=-100
        self.attempts=0
        self.last_score=None
    def end(self,t,lines,info):
        if t-self.last<45:return
        row=locate(lines,info.get('description',''))
        if not row or row[2] not in ('point','score'):return
        self.last=t
        self.last_score=row[1]
        self.values[self.active].append(row[1])
        self.attempts+=1
        if self.attempts<=9 or self.attempts%5==0:
            self.active=min(range(3),key=lambda a:(len(self.values[a]),a))
        else:
            self.active=max(range(3),key=lambda a:(max(self.values[a])+.6*sum(self.values[a])/len(self.values[a]),-a))
    def tune(self):
        # target height, collision avoidance gain, camera reveal interval
        return [(None,2.8,26),(.87,5.1,20),(.69,1.8,14)][self.active]
