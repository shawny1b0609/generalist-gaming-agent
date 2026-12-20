"""Recheck an absent pickup with its own appearance in the current game.
Do not treat a carried copy attached to the avatar as a new destination.
Keep established self and hazard detections unchanged.
"""
import numpy as np
from .patch_centres import Restore,norm
class Find(Restore):
    def __init__(self,roles):
        super().__init__(roles,('self','avoid','collect'),True,True)
        self.gain.update(recovered_target=0)
    def repair(self,image,box,pieces,unit):
        known=pieces.get('collect')
        result=super().repair(image,box,pieces,unit)
        if known is not None and len(known):
            result['collect']=known
            return result
        extra=result.pop('collect',None)
        if extra is None or 'self'not in result:return result
        me=result['self'][0]
        free=norm(extra[:,:2]-me[:2])>(extra[:,2]+me[2])*.87
        valid=(extra[:,3]<.36)&free
        if valid.any():
            result['collect']=extra[valid]
            self.gain['recovered_target']+=1
        return result
