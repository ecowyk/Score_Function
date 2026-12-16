# Adapted for Plan-R1 pre-training inference only. See NOTICE.md and LICENSE.
import os
import yaml

def load_config(path):
    """ load config file"""
    with open(path, 'r') as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    return cfg
