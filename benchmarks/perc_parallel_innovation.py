"""Run directly with Python and PyTorch. Timings exclude input construction."""
import runpy
from pathlib import Path
from statistics import median
from time import perf_counter
import torch


def timed(fn):
    fn()
    samples = []
    for _ in range(7):
        start = perf_counter()
        result = fn()
        samples.append(1000*(perf_counter()-start))
    return median(samples), result


if __name__ == '__main__':
    correct = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                 'tope/quantum/perc/parallel_innovation.py'))['correct']
    torch.manual_seed(27)
    torch.set_num_threads(4)
    d = 96
    eye = torch.eye(d,dtype=torch.double)
    # Two shifted graph Laplacians of complete graphs, two distinct eigenvalues.
    a = torch.stack([2*eye-1/d,3*eye-1/d])
    seed = torch.randn(2,d,128,dtype=a.dtype)
    print('rank retained fallback max_error gated_ms direct_ms')
    for k in (0, 2, 8, 96):
        b = a@seed + torch.randn(2,d,k,dtype=a.dtype) @ torch.randn(2,k,128,dtype=a.dtype)
        t, out = timed(lambda: correct(a,b,seed,tol=1e-8))
        baseline, exact = timed(lambda: torch.linalg.solve(a,b))
        torch.testing.assert_close(out.state,exact,atol=1e-8,rtol=0)
        print(k,out.ranks.tolist(),int(out.fallback.sum()),
              '%.2e %.3f %.3f' % ((out.state-exact).abs().max(),t,baseline))
