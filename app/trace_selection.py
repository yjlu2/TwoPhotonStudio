"""Map curated ROIs to immutable extraction rows without copying trace matrices."""
from pathlib import Path
import json
import os
import numpy as np


TRACE_SETTINGS=('fs','tau','neucoeff','inner_neuropil_radius','min_neuropil_pixels',
                'circular_neuropil','win_baseline','sig_baseline')


def match_trace_rows(current, extracted):
    ids=[str(s.get('roi_id','')) for s in extracted]
    wanted=[str(s.get('roi_id','')) for s in current]
    if any(not value for value in ids+wanted) or len(set(ids))!=len(ids) or len(set(wanted))!=len(wanted):
        raise ValueError('ROI identities are missing or duplicated. Compute traces for the current ROIs.')
    lookup={value:i for i,value in enumerate(ids)}
    rows=[]
    for s,value in zip(current,wanted):
        if value not in lookup:
            raise ValueError('An ROI has no computed trace. Compute traces for the current ROIs.')
        row=lookup[value]; original=extracted[row]
        # Labels may change; pixel coordinates and extraction weights may not.
        if any(not np.array_equal(np.asarray(s.get(key,[])),np.asarray(original.get(key,[])))
               for key in ('ypix','xpix','lam')):
            raise ValueError('An ROI mask changed after extraction. Compute traces for the current ROIs.')
        rows.append(row)
    return np.asarray(rows,dtype=np.intp)


def select_trace_rows(session):
    extracted=list(np.load(Path(session['result'])/'stat.npy',allow_pickle=True))
    current=session['stat']; rows=match_trace_rows(current,extracted)
    selected=[]
    for s,row in zip(current,rows):
        item=dict(extracted[row])
        for key in ('accepted','reviewed'):
            if key in s:item[key]=s[key]
        selected.append(item)
    return np.asarray(selected,dtype=object),rows,extracted


def load_trace_arrays(result,names,expected_count):
    arrays={}
    for name in names:
        array=np.load(Path(result)/(name+'.npy'),mmap_mode='r')
        if array.ndim!=2 or array.shape[0]!=expected_count:
            raise ValueError('Saved '+name+' rows do not match the extracted ROI identities.')
        arrays[name]=array
    return arrays


def take_trace_rows(array,rows):
    """Keep the mmap for an unchanged selection; allocate only for actual exports."""
    if len(rows)==len(array) and np.array_equal(rows,np.arange(len(array))):return array
    return array[rows]


def can_restore_deleted_traces(session,cfg):
    """Recover old sessions invalidated solely by deletion, conservatively."""
    if session.get('traces_invalidated') or not session.get('result'):return False
    try:
        _,rows,extracted=select_trace_rows(session)
        if len(rows)>=len(extracted):return False
        result=Path(session['result'])
        settings=json.loads((result/'settings.json').read_text(encoding='utf-8'))
        for key in TRACE_SETTINGS:
            default=False if key=='circular_neuropil' else None
            if settings.get(key,default)!=cfg.get(key,default):return False
        previous=np.load(result/'ops.npy',allow_pickle=True).item()
        current=np.load(session['ops_file'],allow_pickle=True).item()
        for key in ('Ly','Lx','nframes','yrange','xrange','session_intervals'):
            if not np.array_equal(np.asarray(previous.get(key,[])),np.asarray(current.get(key,[]))):return False
        if os.path.normcase(os.path.abspath(previous['reg_file']))!=os.path.normcase(os.path.abspath(current['reg_file'])):
            return False
        return True
    except (OSError,ValueError,KeyError,TypeError):
        return False
