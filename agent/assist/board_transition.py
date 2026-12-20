"""Fuse a one-step tile model with visual measurements.

The hole, the tile and every unaffected cell must agree with the selected
hypothesis. Revert to an unconstrained assignment on a new layout. This
cannot move more than a single cell or assume an unacknowledged press worked.
"""
import numpy as np

def reconcile(features,original,observed,previous,requested):
    if not previous or not requested or not observed:return observed
    if len(features)!=len(requested):return observed
    gap=observed.index(0)
    guess=next((x for x in [requested,previous] if x.index(0)==gap),None)
    if not guess or observed==guess:return observed
    def unit(x):
        return (x-x.mean(axis=1,keepdims=True))/np.maximum(4.,x.std(axis=1,keepdims=True))
    v=unit(features)
    bank=unit(original)
    alt=np.abs(v-bank[list(guess)]).mean(axis=1)
    direct=np.abs(v-bank[list(observed)]).mean(axis=1)
    if float(alt.max())>.45 or float(np.max(alt-direct))>.18:return observed
    if float((alt-direct).sum())>.50:return observed
    return guess
