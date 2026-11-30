"""Windows process-tree cleanup and native memory counters; no psutil dependency."""
import ctypes
from ctypes import wintypes as W
import os
import time


class _BasicLimits(ctypes.Structure):
    _fields_=[('PerProcessUserTimeLimit',ctypes.c_int64),('PerJobUserTimeLimit',ctypes.c_int64),
              ('LimitFlags',W.DWORD),('MinimumWorkingSetSize',ctypes.c_size_t),
              ('MaximumWorkingSetSize',ctypes.c_size_t),('ActiveProcessLimit',W.DWORD),
              ('Affinity',ctypes.c_size_t),('PriorityClass',W.DWORD),('SchedulingClass',W.DWORD)]


class _IoCounters(ctypes.Structure):
    _fields_=[(name,ctypes.c_uint64) for name in ('ReadOperationCount','WriteOperationCount',
              'OtherOperationCount','ReadTransferCount','WriteTransferCount','OtherTransferCount')]


class _ExtendedLimits(ctypes.Structure):
    _fields_=[('BasicLimitInformation',_BasicLimits),('IoInfo',_IoCounters),
              ('ProcessMemoryLimit',ctypes.c_size_t),('JobMemoryLimit',ctypes.c_size_t),
              ('PeakProcessMemoryUsed',ctypes.c_size_t),('PeakJobMemoryUsed',ctypes.c_size_t)]


class _Accounting(ctypes.Structure):
    _fields_=[(name,ctypes.c_int64) for name in ('TotalUserTime','TotalKernelTime',
              'ThisPeriodTotalUserTime','ThisPeriodTotalKernelTime')]+[
              (name,W.DWORD) for name in ('TotalPageFaultCount','TotalProcesses',
              'ActiveProcesses','TotalTerminatedProcesses')]


class _MemoryCounters(ctypes.Structure):
    _fields_=[('cb',W.DWORD),('PageFaultCount',W.DWORD)]+[(name,ctypes.c_size_t) for name in (
              'PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
              'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage',
              'PeakPagefileUsage','PrivateUsage')]


def process_memory(pid=None):
    """Process private commit and resident pages in MiB (not GPU memory)."""
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[W.DWORD,W.BOOL,W.DWORD];kernel.OpenProcess.restype=W.HANDLE
    kernel.CloseHandle.argtypes=[W.HANDLE];kernel.CloseHandle.restype=W.BOOL
    psapi=ctypes.WinDLL('psapi',use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes=[W.HANDLE,ctypes.POINTER(_MemoryCounters),W.DWORD]
    psapi.GetProcessMemoryInfo.restype=W.BOOL
    pid=os.getpid() if pid is None else int(pid)
    handle=kernel.OpenProcess(0x1000,False,pid)
    if not handle:raise ctypes.WinError(ctypes.get_last_error())
    try:
        info=_MemoryCounters();info.cb=ctypes.sizeof(info)
        if not psapi.GetProcessMemoryInfo(handle,ctypes.byref(info),info.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return dict(pid=pid,private_mib=round(info.PrivateUsage/2**20,2),
                    resident_mib=round(info.WorkingSetSize/2**20,2),
                    peak_private_mib=round(info.PeakPagefileUsage/2**20,2))
    finally:kernel.CloseHandle(handle)


class ProcessCleanupError(RuntimeError):
    pass


class ProcessJob:
    """A nested job owns only this worker and its descendants, never other apps."""
    def __init__(self,pid):
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        signatures={
            'CreateJobObjectW':([ctypes.c_void_p,W.LPCWSTR],W.HANDLE),
            'OpenProcess':([W.DWORD,W.BOOL,W.DWORD],W.HANDLE),
            'AssignProcessToJobObject':([W.HANDLE,W.HANDLE],W.BOOL),
            'SetInformationJobObject':([W.HANDLE,ctypes.c_int,ctypes.c_void_p,W.DWORD],W.BOOL),
            'QueryInformationJobObject':([W.HANDLE,ctypes.c_int,ctypes.c_void_p,W.DWORD,ctypes.c_void_p],W.BOOL),
            'TerminateJobObject':([W.HANDLE,W.UINT],W.BOOL),
            'CloseHandle':([W.HANDLE],W.BOOL),
        }
        for name,(args,result) in signatures.items():
            fn=getattr(kernel,name);fn.argtypes=args;fn.restype=result
        self.kernel=kernel;self.handle=kernel.CreateJobObjectW(None,None)
        if not self.handle:raise ctypes.WinError(ctypes.get_last_error())
        process=None
        try:
            limits=_ExtendedLimits()
            # Also clean up if the coordinator crashes or is stopped before finally.
            limits.BasicLimitInformation.LimitFlags=0x2000  # KILL_ON_JOB_CLOSE
            if not kernel.SetInformationJobObject(self.handle,9,ctypes.byref(limits),ctypes.sizeof(limits)):
                raise ctypes.WinError(ctypes.get_last_error())
            process=kernel.OpenProcess(0x0101,False,pid)
            if not process or not kernel.AssignProcessToJobObject(self.handle,process):
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            kernel.CloseHandle(self.handle);self.handle=None;raise
        finally:
            if process:kernel.CloseHandle(process)

    def _query(self,kind,info):
        if not self.kernel.QueryInformationJobObject(self.handle,kind,ctypes.byref(info),ctypes.sizeof(info),None):
            raise ctypes.WinError(ctypes.get_last_error())
        return info

    def peak_commit_mib(self):
        return round(self._query(9,_ExtendedLimits()).PeakJobMemoryUsed/2**20,2)

    def active_processes(self):
        return int(self._query(1,_Accounting()).ActiveProcesses)

    def close(self):
        if not self.handle:return
        try:
            if not self.kernel.TerminateJobObject(self.handle,1):
                raise ctypes.WinError(ctypes.get_last_error())
            deadline=time.monotonic()+10
            while self.active_processes():
                if time.monotonic()>deadline:
                    raise ProcessCleanupError('Worker process-tree cleanup timed out; processing has stopped.')
                time.sleep(.025)
        except OSError as exc:
            raise ProcessCleanupError('Worker process-tree cleanup could not be verified; processing has stopped.') from exc
        finally:
            self.kernel.CloseHandle(self.handle);self.handle=None
