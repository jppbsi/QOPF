"""Optional compiled execution of the existing reversible distance gate list.

This experimental CPU backend uses bit-sliced batches, not a distance formula
or a table of improvements. Core classifier defaults remain unchanged. Use
native_distance_backend(build_dir) as a context manager; it compiles the
bundled C++ source with g++ and temporarily replaces only kernel.distance.
The backend supports the register widths selected by the existing simulator.
"""
import ctypes
import hashlib
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
import subprocess
import numpy as np


class NativeDistanceProgram:
    def __init__(self, library, circuit):
        self.library=library
        self.qubits=circuit.num_qubits
        self.targets=np.array([g.target for g in circuit.gates],dtype=np.int32)
        flat=[];offsets=[0]
        for gate in circuit.gates:
            if gate.kind!='x':raise ValueError('Distance backend supports X/MCX gates only')
            flat.extend(gate.controls);offsets.append(len(flat))
        self.offsets=np.asarray(offsets,dtype=np.int32)
        self.controls=np.asarray(flat,dtype=np.int32)

    def apply(self,basis,inverse=False):
        limbs=(self.qubits+63)//64
        packed=np.empty((len(basis),limbs),dtype=np.uint64)
        if basis.dtype==np.uint64:
            packed[:,0]=basis
            for i in range(1,limbs):packed[:,i]=0
        else:
            mask=(1<<64)-1
            for i in range(limbs):packed[:,i]=np.asarray((basis>>(64*i))&mask,dtype=np.uint64)
        self.library.qopf_distance_gates(packed,len(basis),limbs,self.qubits,
                                        self.targets,self.offsets,self.controls,len(self.targets),int(inverse))
        if basis.dtype==np.uint64:basis[:]=packed[:,0]
        else:
            basis[:]=0
            for i in range(limbs):basis[:]|=packed[:,i].astype(object)<<(64*i)


def compile_library(build_dir):
    build_dir=Path(build_dir);build_dir.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).with_suffix('.cpp')
    # Never overwrite an already loaded shared-library inode. Reuse an exact
    # source-keyed build, and atomically publish newly compiled libraries.
    digest=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    library=build_dir/f'qopf_native_distance_{digest}.so'
    if not library.exists():
        fd,name=tempfile.mkstemp(prefix='qopf_native_',suffix='.so',dir=build_dir)
        os.close(fd)
        temporary=Path(name)
        try:
            subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(source),'-o',str(temporary)],check=True)
            temporary.replace(library)
        finally:
            temporary.unlink(missing_ok=True)
    lib=ctypes.CDLL(str(library.resolve()))
    ints=np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags='C_CONTIGUOUS')
    packed=np.ctypeslib.ndpointer(dtype=np.uint64,ndim=2,flags='C_CONTIGUOUS')
    lib.qopf_distance_gates.argtypes=[packed,ctypes.c_int,ctypes.c_int,ctypes.c_int,ints,ints,ints,ctypes.c_int,ctypes.c_int]
    lib.qopf_distance_gates.restype=None
    return lib


@contextmanager
def native_distance_backend(build_dir):
    """Temporarily execute the same distance gates in compiled CPU code.

    The patch is process-wide and must not overlap with another such context.
    QRAM, comparisons, phase, Grover, measurement, verification, and updates
    are unchanged. For general Python use the default backend remains valid.
    """
    from .sparse_qram import SparseQRAMKernel
    lib=compile_library(build_dir)
    original=SparseQRAMKernel.distance
    def execute(kernel,basis,*,inverse=False):
        if kernel.distance_program is None:return
        program=getattr(kernel,'_native_distance_program',None)
        if program is None:
            program=NativeDistanceProgram(lib,kernel.distance_program)
            kernel._native_distance_program=program
        program.apply(basis,inverse=inverse)
    SparseQRAMKernel.distance=execute
    try:yield lib
    finally:SparseQRAMKernel.distance=original
