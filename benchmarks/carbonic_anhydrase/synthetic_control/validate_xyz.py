"""Validate published concatenated XYZ files without guessing atom IDs or charges."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def parse(path):
    raw=Path(path).read_bytes(); lines=raw.decode().splitlines(); i=0; frames=[]
    while i<len(lines):
        if not lines[i].strip():i+=1;continue
        n=int(lines[i]);comment=lines[i+1];atoms=[];xyz=[]
        for line in lines[i+2:i+n+2]:
            s=line.split();atoms.append(s[0]);xyz.append([float(x) for x in s[1:4]])
        if len(atoms)!=n or not np.isfinite(xyz).all():raise ValueError('incomplete or invalid geometry')
        frames.append((atoms,np.array(xyz),comment));i+=n+2
    if len(frames)!=10 or any(f[0]!=frames[0][0] for f in frames):raise ValueError('Expected 10 frames and identical atom ordering')
    return dict(file=str(path),sha256=hashlib.sha256(raw).hexdigest(),frames=[dict(point=i,atoms=len(a),comment=c,rms_displacement_from_frame0_angstrom=float(np.sqrt(np.mean(np.sum((x-frames[0][1])**2,axis=1))))) for i,(a,x,c) in enumerate(frames)])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('xyz',nargs='+');a=p.parse_args();print(json.dumps([parse(f) for f in a.xyz],indent=2))
