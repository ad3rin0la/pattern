"""Sampled electronic fields and standalone WebGL2 trajectory playback."""
import json
from pathlib import Path

import numpy as np


def density(phi, gamma):
    """Contract (..., orbital) values with gamma[i,j] = <a_i† a_j>."""
    phi, gamma = np.asarray(phi), np.asarray(gamma)
    if gamma.shape != (phi.shape[-1],) * 2 or not np.allclose(gamma, gamma.T.conj()):
        raise ValueError("expected a Hermitian one-particle matrix")
    rho = np.einsum("...i,ij,...j->...", phi.conj(), gamma, phi, optimize=True).real
    if not np.isfinite(rho).all() or rho.min() < -1e-7:
        raise ValueError("invalid electron density")
    return rho.clip(0)


def transport(previous, modes, coefficients, tol=1e-8):
    """Align orthonormal sampled mode columns and counterrotate amplitudes."""
    a, b, c = map(np.asarray, (previous, modes, coefficients))
    if a.ndim != 2 or a.shape != b.shape or c.shape[0] != b.shape[1]:
        raise ValueError("matching sampled modes and amplitudes required")
    for m in (a, b):
        if not np.allclose(m.conj().T @ m, np.eye(m.shape[1]), atol=tol, rtol=0):
            raise ValueError("expected orthonormal columns on a common grid")
    u, s, vh = np.linalg.svd(b.conj().T @ a)
    if s.min() <= tol:
        raise ValueError("lost mode overlap, restart reference")
    link = u @ vh
    return b @ link, link.conj().T @ c


def spectral_fields(history, shape):
    """Yield real scalar grids from successive (modes, amplitudes) pairs."""
    previous = None
    for modes, coeff in history:
        if previous is None:
            previous = modes
        previous, coeff = transport(previous, modes, coeff)
        field = np.real_if_close(previous @ coeff)
        if np.iscomplexobj(field):
            raise ValueError("expected a real observable")
        yield field.reshape(shape)


def export_volume(path, z, trajectory, fields, *, origin, spacing, dt_fs, fps=24, tolerance=0):
    """Write synchronized scalar hypervoxels (time,x,y,z) and PERCMLIP frames."""
    from .animation import _array

    origin, spacing, z = map(_array, (origin, spacing, z))
    if (origin.shape != (3,) or spacing.shape != (3,) or np.any(spacing <= 0)
            or not np.isfinite([origin, spacing]).all()
            or not np.isfinite([dt_fs, fps]).all() or min(dt_fs, fps) <= 0):
        raise ValueError("invalid grid or timing")
    if z.ndim != 1 or not z.size or not np.all((z >= 1) & (z <= 118) & (z == z.round())):
        raise ValueError("invalid atomic numbers")
    grids = np.stack([_array(g) for g in fields])
    if (grids.ndim != 4 or min(grids.shape[1:]) < 2 or not np.isfinite(grids).all()
            or grids.min() < 0):
        raise ValueError("expected nonnegative scalar grids")
    size = np.array(grids.shape[1:])
    extent = spacing * (size - 1)
    atoms = []
    for r, _, _, _ in trajectory:
        p = _array(r)
        if p.shape != (len(z), 3) or not np.isfinite(p).all():
            raise ValueError("invalid coordinates")
        q = (p - origin) / extent
        if np.any((q < -1e-8) | (q > 1 + 1e-8)):
            raise ValueError("extend grid to include atoms")
        atoms.append(((q - .5) * extent / extent.max()).tolist())
    if len(atoms) != len(grids):
        raise ValueError("one grid required per frame")
    peak = float(grids.max())
    from .hypervoxel import encode
    data = [encode(np.rint(g / (peak or 1) * 255).astype('u1'), tolerance)
            for g in grids]
    payload = dict(data=data, atoms=atoms, z=z.tolist(), size=size.tolist(),
                   extent=(extent / extent.max()).tolist(), peak=peak,
                   dt=float(dt_fs), fps=float(fps))
    Path(path).write_text(_HTML.replace('__DATA__', json.dumps(payload)), encoding='utf8')


_HTML = """<!doctype html><meta charset=utf-8><title>PERC | Density</title>
<style>body{background:#081324;color:#cfebf9;text-align:center;font:16px system-ui}
canvas{width:min(78vh,95vw);display:block;margin:auto;touch-action:none}
input{vertical-align:middle;accent-color:#49ded1}</style>
<h3>PERC &nbsp; / &nbsp; Electron density</h3><canvas width=640 height=640></canvas>
<button id=play>Pause</button> <input id=time type=range min=0 value=0>
<output></output> &nbsp; Opacity <input id=opacity type=range min=0 max=100 value=45>
<p>Drag to rotate · <span></span></p><script>
const d=__DATA__, canvas=document.querySelector('canvas'), gl=canvas.getContext('webgl2');
function fail(msg){document.querySelector('output').textContent=msg;throw Error(msg)}
if(!gl)fail('WebGL 2 required');
if(Math.max(...d.size)>gl.getParameter(gl.MAX_3D_TEXTURE_SIZE))fail('Grid exceeds GPU limit');
const program=gl.createProgram();
function shader(type,src){
 const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);
 if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))fail(gl.getShaderInfoLog(s));
 gl.attachShader(program,s);
}
shader(gl.VERTEX_SHADER,`#version 300 es
out vec2 uv;
void main(){
 uv=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);
 gl_Position=vec4(uv,0,1);
}`);
shader(gl.FRAGMENT_SHADER,`#version 300 es
precision highp float;
uniform highp sampler3D volume;
uniform vec3 extent;
uniform mat3 rot;
uniform float opacity;
in vec2 uv;
out vec4 color;
void main(){
 vec3 n=vec3(textureSize(volume,0));
 vec4 sum=vec4(0);
 for(int i=0;i<160;i++){
   vec3 q=rot*vec3(.92*uv,1.84*((float(i)+.5)/160.-.5))/extent+.5;
   if(any(lessThan(q,vec3(0)))||any(greaterThan(q,vec3(1))))continue;
   float v=texture(volume,(q*(n-1.)+.5)/n).r;
   float a=1.-exp(-v*opacity);
   sum+=(1.-sum.a)*a*vec4(mix(vec3(.08,.65,.85),vec3(.76,1.,.82),sqrt(v)),1);
   if(sum.a>.995)break;
 }
 color=vec4(sum.rgb+(1.-sum.a)*vec3(.031,.075,.14),1);
}`);
gl.linkProgram(program);
if(!gl.getProgramParameter(program,gl.LINK_STATUS))fail(gl.getProgramInfoLog(program));
gl.useProgram(program);
const loc=k=>gl.getUniformLocation(program,k);
gl.bindTexture(gl.TEXTURE_3D,gl.createTexture());
gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
gl.uniform3fv(loc('extent'),d.extent);
const slider=document.querySelector('#time'), button=document.querySelector('#play'),
alpha=document.querySelector('#opacity'), overlay=document.createElement('canvas');
overlay.width=overlay.height=640;
overlay.style.cssText='position:absolute;inset:0;pointer-events:none';
canvas.insertAdjacentHTML('beforebegin','<div style="position:relative"></div>');
canvas.previousElementSibling.append(canvas,overlay);
const ctx=overlay.getContext('2d');
slider.max=d.data.length-1;
document.querySelector('span').textContent='Grid maximum '+d.peak.toPrecision(4)+' · atoms overlaid';
let yaw=.3,pitch=.2,loaded=-1,running=true;
function unpack(bytes,size){
 const count=size[0]*size[1]*size[2];
 if(bytes.length===count)return bytes;
 const out=new Uint8Array(count);
 let cursor=0;
 function visit(offset,dims){
  const tag=bytes[cursor++];
  if(tag===1){
   const axis=dims.indexOf(Math.max(...dims));
   const left=dims.slice(),right=dims.slice();
   left[axis]=Math.floor(dims[axis]/2);
   right[axis]-=left[axis];
   visit(offset,left);
   const stride=[1,size[0],size[0]*size[1]];
   visit(offset+stride[axis]*left[axis],right);
   return;
  }
  const value=tag===0?bytes[cursor++]:null;
  for(let z=0;z<dims[2];z++)for(let y=0;y<dims[1];y++){
   const start=offset+size[0]*(y+size[1]*z);
   if(tag===0)out.fill(value,start,start+dims[0]);
   else{
    out.set(bytes.subarray(cursor,cursor+dims[0]),start);
    cursor+=dims[0];
   }
  }
 }
 visit(0,size);
 if(cursor!==bytes.length)throw Error('Invalid density frame');
 return out;
}
function draw(){
 const i=+slider.value,c=Math.cos(yaw),s=Math.sin(yaw),a=Math.cos(pitch),b=Math.sin(pitch);
 const m=[c,0,-s,s*b,a,c*b,s*a,-b,c*a];
 if(i!==loaded){
  const bytes=Uint8Array.from(atob(d.data[i]),x=>x.charCodeAt(0));
  gl.texImage3D(gl.TEXTURE_3D,0,gl.R8,...d.size,0,gl.RED,gl.UNSIGNED_BYTE,unpack(bytes,d.size));
  loaded=i;
 }
 gl.uniformMatrix3fv(loc('rot'),false,m);
 gl.uniform1f(loc('opacity'),alpha.value/100);
 gl.drawArrays(gl.TRIANGLES,0,3);
 if(gl.getError()!==gl.NO_ERROR)fail('WebGL rendering failed');
 ctx.clearRect(0,0,640,640);
 d.atoms[i].map((p,j)=>[...[0,3,6].map(k=>p.reduce((v,x,l)=>v+x*m[k+l],0)),d.z[j]])
 .sort((p,q)=>q[2]-p[2]).forEach(([x,y,depth,z])=>{
  ctx.beginPath();ctx.arc(320+x*320/.92,320-y*320/.92,z===1?5:9,0,2*Math.PI);
  ctx.fillStyle=({1:'white',6:'#64748b',7:'#759cff',8:'#ff7069'})[z]||'#ffc468';
  ctx.fill();ctx.stroke();
 });
 document.querySelector('output').textContent=(i*d.dt).toFixed(3)+' fs';
}
canvas.onpointerdown=e=>canvas.setPointerCapture(e.pointerId);
canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId)){
 yaw+=e.movementX*.01;pitch+=e.movementY*.01;draw()}};
slider.oninput=alpha.oninput=draw;
button.onclick=()=>{running=!running;button.textContent=running?'Pause':'Play'};
draw();
setInterval(()=>{if(running&&d.data.length>1){slider.value=(+slider.value+1)%d.data.length;draw()}},1000/d.fps);
</script>"""
