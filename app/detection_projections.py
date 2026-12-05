"""Bounded-memory mean projections shared by Cellpose and PROFILE."""
from pathlib import Path
import os
import numpy as np


TEMPORAL_SEGMENTS=10


class BinaryMovieReader:
    """Read contiguous frame blocks without retaining mapped movie pages."""
    def __init__(self,path,shape):
        self.shape=tuple(int(v) for v in shape);self.dtype=np.dtype('int16')
        if len(self.shape)!=3 or min(self.shape)<1:
            raise ValueError('Detection movie must contain nonempty 2D frames.')
        self.pixels=int(np.prod(self.shape[1:]));self.frame_bytes=self.pixels*self.dtype.itemsize
        self.file=open(path,'rb',buffering=0)
        if os.fstat(self.file.fileno()).st_size<self.shape[0]*self.frame_bytes:
            self.file.close();raise ValueError('Detection movie is shorter than its recorded frame count.')

    def __len__(self):return self.shape[0]

    def __getitem__(self,selection):
        if not isinstance(selection,slice):raise TypeError('Expected a contiguous frame slice.')
        start,end,step=selection.indices(len(self))
        if step!=1 or end<=start:raise ValueError('Expected a nonempty contiguous frame slice.')
        self.file.seek(start*self.frame_bytes)
        count=(end-start)*self.pixels
        frames=np.fromfile(self.file,dtype=self.dtype,count=count)
        if frames.size!=count:raise ValueError('Detection movie frame block could not be read completely.')
        return frames.reshape(end-start,*self.shape[1:])

    def __enter__(self):return self
    def __exit__(self,*exc):self.file.close()


def projection_intervals(nframes,segments=TEMPORAL_SEGMENTS):
    """Nonempty contiguous intervals, matching numpy.array_split frame order."""
    nframes=int(nframes);segments=int(segments)
    if nframes<1 or segments<1:
        raise ValueError('Mean projections require at least one frame and one segment.')
    segments=min(segments,nframes)
    size,remainder=divmod(nframes,segments)
    intervals=[];start=0
    for index in range(segments):
        end=start+size+int(index<remainder)
        intervals.append((start,end));start=end
    return intervals


def save_mean_projections(movie,global_mean,destination,log=print):
    """Write the cached global mean followed by up to ten time-window means.

    Read at most 64 MiB of float64 pixels at once and retain one accumulator.
    The output is disk-backed, so projection images are never collected in a list.
    """
    intervals=projection_intervals(len(movie))
    shape=tuple(movie.shape[1:])
    if len(shape)!=2 or np.shape(global_mean)!=shape:
        raise ValueError('Mean projection image dimensions do not match the registered movie.')
    count=len(intervals)+1
    # Account for both the source block and its float64 conversion.
    bytes_per_pixel=np.dtype(movie.dtype).itemsize+8
    chunk_size=max(1,min(100,(64*2**20)//(int(np.prod(shape))*bytes_per_pixel)))
    output=np.lib.format.open_memmap(Path(destination),mode='w+',dtype='float32',shape=(count,*shape))
    metadata=[]
    try:
        output[0]=global_mean
        metadata.append(dict(projection=1,kind='global_mean',start_frame=1,end_frame=len(movie),frames=len(movie)))
        log(f'Mean projection 1/{count}: global mean, frames 1-{len(movie)}')
        for index,(start,end) in enumerate(intervals,2):
            total=np.zeros(shape,dtype='float64')
            for first in range(start,end,chunk_size):
                chunk=np.asarray(movie[first:min(first+chunk_size,end)],dtype='float64')
                total+=chunk.sum(axis=0)
                del chunk
            total/=end-start
            output[index-1]=total
            del total
            metadata.append(dict(projection=index,kind='segment_mean',start_frame=start+1,
                                 end_frame=end,frames=end-start))
            log(f'Mean projection {index}/{count}: segment {index-1}/{len(intervals)}, frames {start+1}-{end}')
        output.flush()
    finally:
        output._mmap.close()
    return metadata
