"""Run in a new, empty local work directory outside the repository. No network access required."""
from pathlib import Path
import sys, shutil, subprocess, time, os
src=Path(__file__).resolve().parent
repo,cache,w=[Path(i).resolve() for i in sys.argv[1:]]
if w==repo or repo in w.parents: raise ValueError("Use a new directory outside the repository")
w.mkdir(parents=True,exist_ok=False)
pkg=w/'tmp_package'
shutil.copytree(src,pkg,ignore=shutil.ignore_patterns('__pycache__'))
os.environ.update(PYTHONUTF8='1',MPLCONFIGDIR=str(w/'mpl'))
def run(stage,*args):
    t=time.perf_counter()
    subprocess.run([sys.executable,*args],cwd=pkg,check=True)
    print(stage,round(time.perf_counter()-t,3),flush=True)
run('test','test_check.py')
run('demo','check.py','demo')
shutil.copyfile(cache,w/'patient_representations.npz')
run('verify','audit_inputs.py',repo)
run('panel','adapt.py',repo)
run('prepare','check.py','prepare','--cache',w/'patient_representations.npz','--folds',repo/'phase-m3r/outputs/phase_m1r/fixed_patient_folds.csv','--rna',w/'shared_rsem.tsv','--genes',repo/'.worktrees/phase-m2r2/src/phase_m2/metadata/mmp_hallmarks_signatures.csv','--out',w/'paired.npz')
run('run','check.py','run',w/'paired.npz',w/'main')
run('audit','audit_results.py',repo,'audited')

