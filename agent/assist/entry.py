from pathlib import Path
from .shared_response import install as init
def install(e):
    init(e,Path(__file__).resolve().parent,'lit_target')
