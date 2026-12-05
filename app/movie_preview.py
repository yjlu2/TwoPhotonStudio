"""Bounded, latest-request movie preview; no changes to analysis data."""
import threading
import traceback
import os
import numpy as np
from PyQt5 import QtCore


class PreviewCancelled(Exception):
    pass


class BinaryFrameReader:
    """Read one frame at a time without mapping a whole movie into the GUI process."""
    def __init__(self,source):
        path,shape,dtype,offset=source
        self.shape=tuple(shape);self.dtype=np.dtype(dtype);self.offset=int(offset)
        if len(self.shape)!=3 or self.dtype!=np.dtype('int16'):
            raise ValueError('Movie preview requires the registered int16 binary.')
        self.pixels=int(np.prod(self.shape[1:]));self.frame_bytes=self.pixels*self.dtype.itemsize
        self.file=open(path,'rb',buffering=0)
        if os.fstat(self.file.fileno()).st_size<self.offset+len(self)*self.frame_bytes:
            self.close();raise ValueError('Registered movie is shorter than the recorded frame count.')

    def __len__(self):return self.shape[0]

    def __getitem__(self,index):
        if not 0<=index<len(self):raise IndexError('Movie preview frame is outside the registered movie.')
        self.file.seek(self.offset+int(index)*self.frame_bytes)
        frame=np.fromfile(self.file,dtype=self.dtype,count=self.pixels)
        if frame.size!=self.pixels:raise ValueError('Registered movie frame could not be read completely.')
        return frame.reshape(self.shape[1:])

    def close(self):self.file.close()


class RollingMean:
    """Two frame-sized buffers; adjacent windows only read entering/leaving frames.

    Registered int16 pixels summed over at most 15 frames are exactly representable
    in float32. Incremental updates therefore retain the original float32 mean.
    """
    def __init__(self,movie):
        self.movie=movie;self.start=self.end=0;self.total=None;self.output=None
        self.frames_read=0

    def reset(self):
        self.start=self.end=0;self.total=None;self.output=None

    def frame(self,index,window,cancelled=lambda:False):
        index=int(index);window=int(window)
        if not 0<=index<len(self.movie):raise IndexError('Movie preview frame is outside the registered movie.')
        if window not in (1,3,5,9,15):raise ValueError('Unsupported movie preview averaging window.')
        start=max(0,index-window//2);end=min(len(self.movie),index+window//2+1)
        if cancelled():raise PreviewCancelled()
        if self.total is not None and (start,end)==(self.start,self.end):return self.output
        overlap=max(0,min(end,self.end)-max(start,self.start))
        changes=(end-start)+(self.end-self.start)-2*overlap
        try:
            if self.total is None or changes>=end-start:
                self.total=np.zeros(self.movie.shape[1:],dtype='float32')
                for i in range(start,end):
                    if cancelled():raise PreviewCancelled()
                    np.add(self.total,self.movie[i],out=self.total);self.frames_read+=1
            else:
                for i in range(self.start,self.end):
                    if not start<=i<end:
                        if cancelled():raise PreviewCancelled()
                        np.subtract(self.total,self.movie[i],out=self.total);self.frames_read+=1
                for i in range(start,end):
                    if not self.start<=i<self.end:
                        if cancelled():raise PreviewCancelled()
                        np.add(self.total,self.movie[i],out=self.total);self.frames_read+=1
            if cancelled():raise PreviewCancelled()
            self.output=np.divide(self.total,np.float32(end-start))
            self.output.setflags(write=False)
            self.start,self.end=start,end
            return self.output
        except BaseException:
            # A cancelled partial sum must never be reused for another frame.
            self.reset();raise


def auto_levels(frame,percentile):
    # Registered movies contain finite int16 pixels. Avoid another full-frame
    # boolean mask and copy; numpy's percentile already owns its work buffer.
    low,high=np.percentile(frame,[1,float(percentile)])
    return float(low),float(max(high,low+max(abs(low)*1e-8,1e-7)))


class MoviePreviewWorker(QtCore.QThread):
    """One in-flight request, one replaceable pending request, one result slot.

    The GUI polls the result slot, so large frames never accumulate in Qt's
    signal queue. The worker owns a read-only file and reads bounded frame buffers.
    """
    def __init__(self,parent=None):
        super().__init__(parent)
        self.condition=threading.Condition()
        self.pending=None;self.result=None;self.epoch=0;self.sequence=0
        self.reset_requested=False;self.stopping=False;self.started_once=False
        self.completed=0

    def submit(self,source,index,window,percentile,need_levels=True):
        with self.condition:
            if self.stopping:return
            self.sequence+=1
            # source is (absolute path, frame shape, dtype string, byte offset).
            self.pending=(self.epoch,self.sequence,source,int(index),int(window),float(percentile),bool(need_levels))
            if not self.started_once:
                self.started_once=True;self.start()
            self.condition.notify()

    def clear(self):
        with self.condition:
            self.epoch+=1;self.pending=None;self.result=None;self.reset_requested=True
            self.condition.notify()
            return self.epoch

    def take_result(self):
        with self.condition:
            result=self.result;self.result=None
            return result

    def shutdown(self):
        with self.condition:
            self.stopping=True;self.epoch+=1;self.pending=None;self.result=None
            self.condition.notify()

    def run(self):
        movie=cache=source_key=None
        def close_source():
            nonlocal movie,cache,source_key
            cache=None
            if movie is not None:movie.close()
            movie=None;source_key=None
        try:
            while True:
                with self.condition:
                    while self.pending is None and not self.reset_requested and not self.stopping:
                        self.condition.wait()
                    if self.stopping:break
                    reset=self.reset_requested;self.reset_requested=False
                    request=self.pending;self.pending=None
                if reset:close_source()
                if request is None:continue
                epoch,sequence,source,index,window,percentile,need_levels=request
                cancelled=lambda:self.stopping or epoch!=self.epoch
                try:
                    if cancelled():continue
                    if source_key!=source:
                        close_source()
                        movie=BinaryFrameReader(source)
                        source_key=source;cache=RollingMean(movie)
                    frame=cache.frame(index,window,cancelled)
                    if cancelled():
                        frame=None;continue
                    levels=auto_levels(frame,percentile) if need_levels else None
                    result=dict(epoch=epoch,sequence=sequence,index=index,window=window,
                                percentile=percentile,frame=frame,levels=levels)
                except PreviewCancelled:
                    frame=None
                    continue
                except Exception:
                    result=dict(epoch=epoch,error=traceback.format_exc())
                    close_source()
                with self.condition:
                    if not cancelled():
                        self.result=result;self.completed+=1
                # Do not retain an extra obsolete frame or request while idle.
                result=None;frame=None;request=None
        finally:
            close_source()
