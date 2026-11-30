"""Sequential multi-folder FOV batches using the existing analysis backend."""
import contextlib
import copy
import csv
from functools import partial
import json
from pathlib import Path
import re
import traceback
import uuid
import numpy as np
import backend as B
from error_catalog import error_summary,diagnose_error
from workflow_recipe import validate_recipe,save_json
from batch_process import run_isolated_dataset
from process_resources import ProcessCleanupError


def validate_jobs(jobs):
    if not isinstance(jobs,list) or not jobs:raise ValueError('Batch workflow: add at least one dataset group.')
    ids=set()
    for group in jobs:
        if not isinstance(group,dict) or not isinstance(group.get('id'),str) or not group['id'] or group['id'] in ids:
            raise ValueError('Batch workflow: dataset IDs must be unique.')
        ids.add(group['id'])
        if not isinstance(group.get('files'),list) or not group['files']:
            raise ValueError('Batch workflow: each dataset group needs TIFF stacks.')
        if not all(isinstance(p,str) and p for p in group['files']):
            raise ValueError('Batch workflow: TIFF paths must be nonempty strings.')
        normalized=[str(Path(p).resolve()).casefold() for p in group['files']]
        if len(set(normalized))!=len(normalized):
            raise ValueError('Batch workflow: a TIFF is repeated within the same group.')
        if not str(group.get('name','')).strip():raise ValueError('Batch workflow: enter a name for each dataset group.')
    return jobs


def save_state(session,cfg,dirty):
    path=Path(session['root'])/'session.npy'
    temp=path.with_name(path.stem+'.partial.npy')
    try:
        with temp.open('wb') as handle:np.save(handle,dict(session=session,cfg=cfg,dirty=dirty))
        temp.replace(path)
    finally:temp.unlink(missing_ok=True)


def write_report(folder,rows):
    save_json(folder/'batch_report.json',dict(format='twophoton-batch-report-v1',datasets=rows))
    path=folder/'batch_report.csv';temp=path.with_suffix('.partial.csv')
    fields=['name','status','step','frames','rois','cells','output','log','error','review_required',
            'worker_pid','worker_exited','peak_tree_commit_mib',
            'coordinator_private_before_mib','coordinator_private_after_mib']
    try:
        with temp.open('w',encoding='utf-8-sig',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore')
            writer.writeheader();writer.writerows(rows)
        temp.replace(path)
    finally:temp.unlink(missing_ok=True)


class DatasetLog:
    def __init__(self,handle,upstream):
        self.handle=handle;self.upstream=upstream
    def __call__(self,text):
        if str(text).strip():
            self.handle.write(str(text).rstrip()+'\n');self.handle.flush();self.upstream(str(text).rstrip())
    write=__call__
    def flush(self):self.handle.flush()
    def temporary(self,path):
        if hasattr(self.upstream,'temporary'):self.upstream.temporary(path)


def run_dataset(group,recipe,root,row,notify,upstream):
    session=dict(root=str(root),ops_file='',stat=[],result='',frame_times=None,sync=None)
    cfg={**B.defaults(),**recipe['steps'][0]['cfg']};dirty=True
    meta=B.import_tiffs(group['files'],root,upstream,preserve_order=True)
    row['frames']=meta['shape'][0];row['log']=str(root/'batch.log')
    save_state(session,cfg,dirty)
    with (root/'batch.log').open('w',encoding='utf-8',buffering=1) as handle:
        log=DatasetLog(handle,upstream)
        with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            try:
                save_json(root/'workflow.json',recipe)
                save_json(root/'review_required.json',dict(required=True,
                           reason='Automatic masks and labels require manual review.',excluded_manual_actions=recipe.get('notes',[])))
                for number,step in enumerate(recipe['steps'],1):
                    kind=step['kind'];row['step']=f'{number}/{len(recipe["steps"])} {kind}';notify()
                    log(f'Batch step {row["step"]}: {group["name"]}')
                    if kind!='export':cfg=B.relocate_config({**B.defaults(),**step['cfg']})
                    if kind=='prepare':
                        session.update(ops_file=B.prepare(root,cfg,log),stat=[],result='',frame_times=None,sync=None)
                        dirty=True
                    elif kind=='detect':
                        if step['method']=='profile' and step.get('profile_model'):
                            profile_model=copy.deepcopy(step['profile_model'])
                            checkpoint=Path(profile_model['checkpoint'])
                            candidate=Path(cfg['profile_root'])/'models'/checkpoint.name
                            if not checkpoint.is_file() and candidate.is_file():
                                profile_model['checkpoint']=str(candidate)
                            config_file=root/f'profile_step_{number}.json';save_json(config_file,profile_model)
                            cfg.update(profile_config=str(config_file),profile_checkpoint='')
                        incoming=B.detect(session['ops_file'],cfg,step['method'],log)
                        existing=[s for s in session['stat'] if not(step.get('replace') and s['source']==step['method'])]
                        session['stat'],_=B.merge_candidates(existing,incoming,meta['shape'][2],cfg['merge_iou'])
                        del incoming,existing
                        dirty=True
                    elif kind=='extract':
                        destination=root/('traces_'+uuid.uuid4().hex[:8])
                        session['result']=B.extract(session['ops_file'],session['stat'],cfg,destination,log)
                        session['stat']=list(np.load(Path(session['result'])/'stat.npy',allow_pickle=True))
                        dirty=False
                    elif kind=='export':
                        B.export_mat(session,root/'Fall.mat',replace=True,log=log)
                    row['rois']=len(session['stat'])
                    row['cells']=sum(bool(s.get('accepted',True)) for s in session['stat'])
                    save_state(session,cfg,dirty)
                return row
            except BaseException:
                handle.write(traceback.format_exc());handle.flush();raise


def run_dataset_process(group,recipe,root,row,log):
    def notify():log.progress(dict(row=row))
    return run_dataset(group,recipe,root,row,notify,log)


def run_batch(recipe,jobs,folder,log=print):
    validate_recipe(recipe);validate_jobs(jobs)
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=False)
    save_json(folder/'workflow.json',recipe);save_json(folder/'jobs.json',dict(format='twophoton-batch-jobs-v1',groups=jobs))
    rows=[dict(id=g['id'],name=g['name'],status='pending',step='',frames='',rois='',cells='',
               output='',log='',error='',review_required=True) for g in jobs]
    def notify():
        write_report(folder,rows)
        if hasattr(log,'progress'):log.progress(dict(rows=copy.deepcopy(rows),folder=str(folder)))
    notify()
    for index,(group,row) in enumerate(zip(jobs,rows),1):
        name=re.sub(r'[<>:"/\\|?*\x00-\x1f]','_',group['name']).strip().rstrip('. ')[:60] or 'Dataset'
        output=folder/(name+'__'+uuid.uuid4().hex[:8])
        row.update(status='running',output=str(output),step='import');notify()
        log(f'Batch dataset {index}/{len(jobs)}: {group["name"]}')
        try:
            task=partial(run_dataset_process,group,recipe,output,dict(row))
            run_isolated_dataset(task,row,notify,log)
            row.update(status='complete',step='complete')
        except Exception as exc:
            detail=traceback.format_exc()
            row.update(status='failed',error=error_summary(detail))
            # Import can fail before the dataset logger is available.
            error_path=folder/(f'dataset_{index:03d}_error.log')
            error_path.write_text(detail,encoding='utf-8');row['log']=str(error_path)
            log(f'Batch dataset failed: {group["name"]}\n{row["error"]}\nLog: {error_path}')
            notify()
            if isinstance(exc,ProcessCleanupError) or diagnose_error(detail)['code']=='IO-01':raise
        notify()
    return dict(folder=str(folder),rows=rows,complete=sum(r['status']=='complete' for r in rows),
                failed=sum(r['status']=='failed' for r in rows))


def mark_interrupted(folder):
    folder=Path(folder);path=folder/'batch_report.json'
    if not path.is_file():return
    rows=json.loads(path.read_text(encoding='utf-8'))['datasets']
    for row in rows:
        if row['status']=='running':row['status']='stopped';row['error']='Stopped by user. Earlier completed datasets are retained.'
    write_report(folder,rows)
