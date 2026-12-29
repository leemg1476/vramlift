"""Record NVML memory usage and timed job completion during the capped run."""
import json,os,time,statistics
from pathlib import Path
import pynvml as nv
def watch(proc,folder,metrics):
    nv.nvmlInit()
    device=nv.nvmlDeviceGetHandleByIndex(0)
    guard=json.loads(Path('guard12.json').read_bytes())
    assert guard['cap_MiB']<=12288
    start=time.monotonic()
    lowfree=1<<32;peak=0;samples=0;active=[]
    with (folder/'resource.csv').open('w') as out:
        print('s,free_MiB,used_MiB,process_MiB,sm_MHz,temp_C,jobs',file=out)
        while proc.poll() is None:
            mem=nv.nvmlDeviceGetMemoryInfo(device)
            rows=nv.nvmlDeviceGetComputeRunningProcesses(device)
            own=next((r.usedGpuMemory for r in rows if r.pid==proc.pid),0)
            assert any(r.pid==guard['pid'] for r in rows),'guard went missing'
            lowfree=min(lowfree,mem.free);peak=max(peak,own)
            mach=int(nv.nvmlDeviceGetClockInfo(device,nv.NVML_CLOCK_SM))
            temp=int(nv.nvmlDeviceGetTemperature(device,nv.NVML_TEMPERATURE_GPU))
            count=len(list(folder.glob('*.gen.json')))
            t=round(time.monotonic()-start,3)
            print(t,mem.free//2**20,mem.used//2**20,own//2**20,mach,temp,count,sep=',',file=out)
            if count>=1 and own>9000*2**20:active.append(int(own//2**20))
            if samples%8==0:out.flush()
            samples+=1
            time.sleep(.25)
    metrics['nvml']={'guard':guard,'samples':samples,'period_s':.25,'low_free_MiB':round(lowfree/2**20,1),'peak_process_MiB':round(peak/2**20,1),'active_process_MiB':statistics.median(active) if active else 0}
    nv.nvmlShutdown()
