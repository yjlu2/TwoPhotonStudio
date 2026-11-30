"""Versioned algorithm recipes; never record specimen-specific ROI coordinates."""
import copy
from datetime import datetime
import json
from pathlib import Path
import uuid
import backend as B

FORMAT='twophoton-workflow-v1'
PREP_KEYS=('registration','support','continuous_files','block_size','maxregshift','maxregshiftNR',
           'support_checkpoint','support_bs','reg_code')


def save_json(path,value):
    path=Path(path)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex[:8]+'.partial')
    try:
        temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
        temporary.replace(path)
    finally: temporary.unlink(missing_ok=True)


def capture_config(cfg,method=None):
    event=dict(cfg=copy.deepcopy(cfg))
    if method=='profile':
        from profile_config import resolve_profile_config
        event['profile_model']=resolve_profile_config(cfg)
    return event


def validate_recipe(recipe):
    if not isinstance(recipe,dict) or recipe.get('format')!=FORMAT or not isinstance(recipe.get('steps'),list):
        raise ValueError('Batch workflow: choose a valid TwoPhoton workflow JSON.')
    prepared=None; detected=False; clean=False
    for step in recipe['steps']:
        if not isinstance(step,dict): raise ValueError('Batch workflow: invalid step.')
        kind=step.get('kind')
        if kind not in ('prepare','detect','extract','export'):
            raise ValueError('Batch workflow: unsupported step '+str(kind))
        if kind!='export' and not isinstance(step.get('cfg'),dict):
            raise ValueError('Batch workflow: missing step settings.')
        if kind=='prepare':
            prepared={**B.defaults(),**step['cfg']};detected=False;clean=False
        elif prepared is None:
            raise ValueError('Batch workflow: record Register / Denoise before other steps.')
        elif kind in ('detect','extract'):
            cfg={**B.defaults(),**step['cfg']}
            if any(cfg.get(k)!=prepared.get(k) for k in PREP_KEYS):
                raise ValueError('Batch workflow: preparation settings changed; record registration again.')
            if kind=='detect':
                if step.get('method') not in ('suite2p','cellpose','profile'):
                    raise ValueError('Batch workflow: unsupported ROI detector.')
                detected=True;clean=False
            else:
                if not detected: raise ValueError('Batch workflow: record automatic ROI detection before Compute traces.')
                clean=True
        elif kind=='export' and not clean:
            raise ValueError('Batch workflow: compute current ROI traces before Export Fall.mat.')
    if not recipe['steps'] or recipe['steps'][-1].get('kind')!='export':
        raise ValueError('Batch workflow: finish the recording with a successful Export Fall.mat.')
    return recipe


def current_recipe(cfg,method):
    recipe=dict(format=FORMAT,created=datetime.now().isoformat(),notes=[],
                steps=[dict(kind='prepare',**capture_config(cfg)),
                       dict(kind='detect',method=method,replace=False,**capture_config(cfg,method)),
                       dict(kind='extract',**capture_config(cfg)),dict(kind='export')])
    return validate_recipe(recipe)


def describe_recipe(recipe):
    rows=[]
    for i,step in enumerate(recipe['steps'],1):
        cfg=step.get('cfg',{})
        if step['kind']=='prepare':
            text=f"Register / Denoise: {cfg.get('registration')}, {cfg.get('suite2p_backend')}, SUPPORT={cfg.get('support')}"
        elif step['kind']=='detect':
            text=f"Detect / Merge: {step['method']}, replace previous={step.get('replace',False)}"
        elif step['kind']=='extract':
            text=f"Compute traces: fs={cfg.get('fs')} Hz, tau={cfg.get('tau')} s, neuropil={cfg.get('neucoeff')}"
        else: text='Export Fall.mat and save session.npy'
        rows.append(f'{i}. {text}')
    if recipe.get('notes'): rows.extend(['','Manual actions excluded from replay:']+recipe['notes'])
    return '\n'.join(rows)


class WorkflowRecorder:
    def __init__(self):
        self.active=False;self.steps=[];self.notes=[]

    def start(self):
        self.active=True;self.steps=[];self.notes=[]

    def note(self,text):
        if self.active and text not in self.notes:self.notes.append(text)

    def describe_task(self,task,replace=False):
        if not self.active:return None
        fn=getattr(task,'func',None);args=getattr(task,'args',())
        if fn is B.import_tiffs:return dict(kind='new_import')
        if fn is B.prepare:return dict(kind='prepare',**capture_config(args[1]))
        if fn is B.detect:
            return dict(kind='detect',method=args[2],replace=bool(replace),**capture_config(args[1],args[2]))
        if fn is B.extract:return dict(kind='extract',**capture_config(args[2]))
        if fn is B.export_mat:return dict(kind='export')
        if fn is not None and fn.__name__=='reextract_manual_neuropil':
            return dict(kind='manual',note='Manual neuropil masks are specimen-specific and are not replayed.')
        return None

    def commit(self,event):
        if not self.active or event is None:return
        if event['kind']=='new_import':
            self.steps=[]
        elif event['kind']=='manual':
            self.note(event['note'])
        elif event['kind']=='prepare':
            # A new successful registration supersedes earlier attempted settings.
            self.steps=[event]
        elif event['kind']=='export' and self.steps and self.steps[-1]['kind']=='export':
            self.steps[-1]=event
        else:self.steps.append(event)

    def build(self):
        return validate_recipe(dict(format=FORMAT,created=datetime.now().isoformat(),
                                    notes=copy.deepcopy(self.notes),steps=copy.deepcopy(self.steps)))
