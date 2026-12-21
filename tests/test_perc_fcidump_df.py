"""Restricted FCIDUMP factorization test, using integral-pair (not Fock) oracle."""
import tempfile
import unittest
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))
from perc_physical_instruction import hydrogen_chain
from perc_fcidump_df import read_fcidump_df


class TestFCIDUMP(unittest.TestCase):
    def test_h2(self):
        h,L,c=hydrogen_chain(2,1.4);V=np.einsum('Qij,Qkl->ijkl',L,L)
        pairs=[(i,j) for i in range(2) for j in range(i+1)]
        with tempfile.NamedTemporaryFile(mode='w+') as f:
            f.write('&FCI NORB=2,NELEC=2,MS2=0,\n /\n')
            for a,(i,j) in enumerate(pairs):
                for k,l in pairs[:a+1]:f.write(f'{V[i,j,k,l]:.17g} {i+1} {j+1} {k+1} {l+1}\n')
                f.write(f'{h[i,j]:.17g} {i+1} {j+1} 0 0\n')
            f.write(f'{c} 0 0 0 0\n');f.flush()
            hh,LL,cc,occ,meta=read_fcidump_df(f.name)
            np.testing.assert_allclose(np.einsum('Qij,Qkl->ijkl',LL,LL),V,atol=1e-10)
            np.testing.assert_allclose(hh,h);self.assertEqual(meta["norb"],2)
            self.assertEqual(occ,[3,0]);self.assertAlmostEqual(c,cc)
            with self.assertRaises(ValueError):read_fcidump_df(f.name,max_rank=1)


if __name__=="__main__":unittest.main(verbosity=2)
