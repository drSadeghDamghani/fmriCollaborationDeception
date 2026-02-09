import numpy as np
import os
from glob import glob

def get_subj_names(dataAddress):
    names = glob(os.path.join(dataAddress, "s*"))
    names = [f.split("\\")[-1] for f in names]
    return names
