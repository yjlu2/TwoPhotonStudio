"""One dataset per fresh process. Only small status records cross the pipe."""
import multiprocessing as mp
from pathlib import Path
from process_resources import ProcessJob,ProcessCleanupError,process_memory
from step_worker import run_task


class DatasetProcessError(RuntimeError):
    pass


def run_isolated_dataset(task,row,notify,log):
    ctx=mp.get_context('spawn')
    reader,writer=ctx.Pipe(duplex=False);start=ctx.Event()
    process=ctx.Process(target=run_task,args=(task,writer,start))
    job=None;detail=None;result=None;temporary=set();temporary_trees=[]
    row['coordinator_private_before_mib']=process_memory()['private_mib']
    try:
        process.start();writer.close()
        row['worker_pid']=process.pid;row['worker_exited']=False
        job=ProcessJob(process.pid)
        log(f'Memory isolation: dataset worker PID {process.pid}; previous dataset processes are closed.')
        start.set()
        while True:
            if reader.poll(.1):
                try:kind,value=reader.recv()
                except EOFError:break
                if kind=='log':log(value)
                elif kind=='progress':row.update(value['row']);notify()
                elif kind=='temporary':
                    temporary.add(Path(value))
                    if hasattr(log,'temporary'):log.temporary(value)
                elif kind=='temporary_tree':
                    temporary_trees.append(value)
                    if hasattr(log,'temporary_tree'):log.temporary_tree(*value)
                elif kind=='done':result=value;break
                elif kind=='error':detail=value;break
            elif not process.is_alive():break
        if result is None and detail is None:
            process.join(timeout=.5)
            code=process.exitcode
            memory_note=' Memory allocation failed.' if code is not None and code&0xffffffff in (
                0xC0000017,0xC000009A,0xC000012D) else ''
            detail=f'Dataset worker exited unexpectedly (exit code {code}).{memory_note}'
    finally:
        try:
            if process.pid is not None:
                if result is not None:process.join(timeout=2)
                if job is not None:
                    try:row['peak_tree_commit_mib']=job.peak_commit_mib()
                    finally:job.close()
                elif process.is_alive():process.terminate()
                process.join(timeout=10)
                if process.is_alive():
                    raise ProcessCleanupError('Worker process-tree cleanup timed out; processing has stopped.')
                row['worker_exited']=True
        finally:
            if process.pid is not None and not process.is_alive():process.close()
            reader.close();writer.close()
            for path in temporary:
                try:path.unlink(missing_ok=True)
                except OSError:pass
            for path,token in temporary_trees:
                from output_location import cleanup_owned_copy
                cleanup_owned_copy(path,token)
            row['coordinator_private_after_mib']=process_memory()['private_mib']
    # Result contains only status metadata. Keep the parent's cleanup measurements.
    if result is not None:
        for key in ('frames','rois','cells','step','log'):row[key]=result[key]
    summary=(f'Memory released: worker {row["worker_pid"]} and its subprocesses exited; '
             f'peak process-tree CPU commit {row.get("peak_tree_commit_mib",0):.1f} MiB; '
             f'coordinator private {row["coordinator_private_before_mib"]:.1f} -> '
             f'{row["coordinator_private_after_mib"]:.1f} MiB.')
    log(summary)
    if Path(row['output']).is_dir():
        with (Path(row['output'])/'batch.log').open('a',encoding='utf-8') as handle:handle.write(summary+'\n')
    if detail:raise DatasetProcessError(detail)
    return row
