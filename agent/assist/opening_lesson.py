"""Keep opening play clues available even when the first action hides them."""
from concurrent.futures import ThreadPoolExecutor
from .screen_text import ScreenText
from .lesson_text import recognize,clues,compose
import time

class Guide:
    def __init__(self,obs,path):
        info={k:obs.info.get(k,'')for k in ('controls','description')}
        self.tag=(info['controls'],info['description'])
        self.content=None
        self.error=None
        self.future=None
        self.worker=ThreadPoolExecutor(1,thread_name_prefix='intro')
        self.future=self.worker.submit(self.read,path,obs.image,info)
    @staticmethod
    def read(path,frame,info):
        t=time.monotonic()
        reader=ScreenText(path,0,1)
        lines=recognize(reader,frame)
        hints,keys=clues(lines,info)
        return (compose(hints,keys,info),keys,len(hints),round(time.monotonic()-t,3))
    def close(self):
        if self.worker is not None:self.worker.shutdown(wait=False,cancel_futures=True)
        self.worker=self.future=None
    def get(self,stats):
        if self.future is not None and self.future.done():
            try:self.content=self.future.result()
            except Exception as exc:self.error=type(exc).__name__
            finally:self.close()
        if self.error:stats['lesson_failure']=self.error
        if self.content is None:return ''
        text,keys,n,seconds=self.content
        stats.update(entry_lines=n,entry_cost=seconds)
        if keys:stats['legend']=keys
        return text

def capture(base,path):
    class Watch(base):
        def reset_game(self):
            if getattr(self,'_lesson',None):self._lesson.close()
            self._lesson=None
            self._lesson_frame=-1
            return super().reset_game()
        def step(self,obs,tools):
            if getattr(self,'_lesson_frame',-1)<0 or obs.frame<=self._lesson_frame:
                try:
                    if getattr(self,'_lesson',None):self._lesson.close()
                    target=self.controller.main.main.gemma
                    self._lesson=Guide(obs,path)
                    target._guide=self._lesson
                except Exception as exc:
                    print('Intro reader unavailable',type(exc).__name__,flush=True)
            self._lesson_frame=obs.frame
            return super().step(obs,tools)
    return Watch

def inform(base):
    class Informed(base):
        def _lesson_summary(self,info):
            guide=getattr(self,'_guide',None)
            if guide and guide.tag==(info.get('controls',''),info.get('description','')):
                return guide.get(self.reaction.stats)
            return ''
        def _brief(self,info):
            text=super()._brief(info)
            hints=self._lesson_summary(info)
            if hints:
                self.reaction.stats['brief_reads']=self.reaction.stats.get('brief_reads',0)+1
                text+='\n'+hints
            return text
        def _plan_request(self,info,el,refused):
            base=super()._plan_request(info,el,refused)
            hints=self._lesson_summary(info)
            if hints and getattr(self,'_sent_lesson',None) is not self._guide:
                self._sent_lesson=self._guide
                self.reaction.stats['plan_read']=1
                if hints not in base[2]:
                    base=(*base[:2],base[2]+'\n'+hints,*base[3:])
            return base
    return Informed
