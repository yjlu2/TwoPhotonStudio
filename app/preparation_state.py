"""Completed preparation metadata is authoritative when reopening a session."""
from pathlib import Path
import json
import os
import numpy as np


METHOD_NAMES={'suite2p':'Suite2p nonrigid','matlab':'MATLAB reg_stacks (DFT)',
              'already':'Already registered'}
LABELS=dict(registration='Registration method',support='SUPPORT after registration',
            continuous_files='TIFFs are continuous segments',block_size='Nonrigid block size',
            maxregshift='Maximum rigid shift',maxregshiftNR='Maximum nonrigid shift',
            support_checkpoint='SUPPORT checkpoint',support_bs='SUPPORT blind-spot size',
            reg_code='MATLAB registration code folder')


def completed_preparation(ops_file,defaults,relocate):
    path=Path(ops_file)
    metadata=json.loads((path.parent/'preparation.json').read_text(encoding='utf-8'))
    stored=metadata['cfg']
    if not isinstance(stored,dict):raise ValueError('Saved preparation settings are not a valid configuration.')
    cfg=relocate({**defaults,**stored})
    ops=np.load(path,allow_pickle=True).item()
    if ops.get('registration_method') in METHOD_NAMES:
        cfg['registration']=ops['registration_method']
    # Recover actual legacy parameters when the old JSON omitted a newer key.
    for key in ('maxregshift','maxregshiftNR'):
        if key not in stored and key in ops:cfg[key]=ops[key]
    if 'block_size' not in stored and 'block_size' in ops:
        block=np.asarray(ops['block_size']).reshape(-1)
        if len(block) and np.all(block==block[0]):cfg['block_size']=int(block[0])
    if 'continuous_files' not in stored and 'session_intervals' in ops:
        cfg['continuous_files']=len(np.asarray(ops['session_intervals']).reshape(-1,2))<=1
    return cfg


def used_keys(cfg):
    keys=['registration','support','continuous_files']
    if cfg['registration']=='suite2p':keys+=['block_size','maxregshift','maxregshiftNR']
    elif cfg['registration']=='matlab':keys+=['reg_code']
    if cfg.get('support'):keys+=['support_checkpoint','support_bs']
    return keys


def equivalent(key,a,b):
    if key in ('reg_code','support_checkpoint') and a is not None and b is not None:
        return os.path.normcase(os.path.normpath(str(a)))==os.path.normcase(os.path.normpath(str(b)))
    return np.array_equal(a,b)


def preparation_differences(prepared,current):
    keys=['registration','support','continuous_files']
    if prepared['registration']==current.get('registration'):
        keys.extend(k for k in used_keys(prepared) if k not in keys and not k.startswith('support_'))
    if prepared.get('support') and current.get('support'):keys+=['support_checkpoint','support_bs']
    return [(key,prepared.get(key),current.get(key)) for key in keys
            if not equivalent(key,prepared.get(key),current.get(key))]


def restore_preparation(current,prepared):
    return {**current,**{key:prepared[key] for key in used_keys(prepared) if key in prepared}}


def describe_differences(changes):
    def value(key,item):
        if key=='registration':return METHOD_NAMES.get(item,str(item))
        if isinstance(item,(bool,np.bool_)):return 'On' if item else 'Off'
        return str(item)
    return '\n'.join(f'{LABELS[key]}: prepared = {value(key,old)}; selected = {value(key,new)}'
                     for key,old,new in changes)
