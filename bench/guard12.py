"""For a fresh, isolated T4 runtime, reserve the physical difference between this T4 and 12 GiB."""
import ctypes as ct,subprocess as sp,time,os,json
from pathlib import Path
def mem():
    return tuple(int(v.strip()) for v in sp.check_output(['nvidia-smi','--query-gpu=memory.total,memory.used,memory.free','--format=csv,noheader,nounits']).decode().split(','))
def check(x):assert not x,'cuda error '+str(x)
def start():
    total,used,free=mem();assert total==15360 and used<32,(total,used,free)
    cuda=ct.CDLL('/usr/local/cuda/lib64/libcudart.so')
    check(cuda.cudaFree(None))
    pre=mem();block=ct.c_void_p()
    need=total-12288-pre[1]
    assert need>0
    check(cuda.cudaMalloc(ct.byref(block),ct.c_size_t(need<<20)))
    check(cuda.cudaMemset(block,0,ct.c_size_t(need<<20)))
    check(cuda.cudaDeviceSynchronize())
    post=mem()
    assert 12288-12<=total-post[1]<=12288,(pre,post)
    return cuda,block,dict(initial=[total,used,free],context=pre,guard_allocation_MiB=need,after=post,cap_MiB=total-post[1],pid=os.getpid())
if __name__=='__main__':
    cuda,b,info=start()
    print(info,flush=True);Path('guard12.json').write_text(json.dumps(info,indent=1))
    try:
        while not Path('guard12.release').exists():time.sleep(1)
    finally:check(cuda.cudaFree(b))
