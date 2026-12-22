"""Run sequentially. The inputs directory also holds large temporary tensor caches."""
from pathlib import Path
import sys,subprocess,os,time
root=Path(__file__).resolve().parent
data,out=[Path(x).resolve() for x in sys.argv[1:3]]
if out==root/'results':raise SystemExit('Choose a fresh output directory')
out.mkdir(exist_ok=False,parents=True)
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
def run(file,*args):
    t=time.perf_counter()
    subprocess.run([sys.executable,'-B',str(root/(file+'.py')),*map(str,args)],check=True,env=env)
    print('finished',file,round(time.perf_counter()-t,2),'seconds',flush=True)
run('fetch',data,'--check')
checkpoints='SmolLM2-135M SmolLM2-360M SmolLM2-1.7B Qwen2.5-0.5B Qwen2.5-1.5B'.split()
run('lm',data,*checkpoints)
if '--reference' in sys.argv:run('reference',data,*checkpoints)
keys='small-large smol smol-large mid half-large qwen qwen-large'.split()
run('features',data,*keys)
run('learn',data,out,*keys)
run('evaluate',data,out,*keys)
run('report',out)
extra='smol mid qwen smol-large qwen-large'.split()
run('controls',data,out,*extra)
run('context',data,out,*extra)
run('ceiling',data,out,*extra[:3])
run('window',out)
if '--no-timings' not in sys.argv:
    run('rollout',data,out,*extra[:3])
    run('summary',out)
