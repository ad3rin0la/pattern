# Adaptive PERC vibronic charts

Use a real VibrationResponse in eV, Å and proton masses. The chart columns
span the allowed displacements. Supply mass and stiffness in the same frame.
Pass kBT in eV. The quantum reference uses PERC's KINETIC convention.

```python
import torch
from tope.quantum.perc.vibration_response import VibrationResponse
from tope.quantum.perc.vibronic import adaptive_step, implicit_response

model = VibrationResponse([[1.,0.],[0.,1.]], [1.,1.], [1.,2.],
                          [[.1,0.],[0.,.01]])
I = torch.eye(2, dtype=torch.float64)
res, dx = implicit_response(model.gaps.diag(), I, .05)
result = adaptive_step(model, .025, dx, physical=0., generators=I[None],
                       resonant=res, tail=.01, weights={"rank":.01},
                       limits={"vibrational":1e-8, "vibronic":.01})
```

Stack preweighted state, operator and response columns in actions in the
excitation frame. The Gram adds the covariance-weighted electronic response.
Pass previous=result["basis"] and an isometric link for the next frame.
Inherited directions are retained until a fresh step without previous.
Resonances are explicitly returned for separate treatment. Only the
complement is inverted. Use a fixed rank region with separated singular
and eigenvalues for autograd. Threshold crossings and degenerate eigenvector
derivatives need separate handling.

The objective scores one candidate. Optimize continuous parameters with
PyTorch or compare feasible candidates externally. Supply measured scalar
norms in extra under electronic, force and cumulant. The built-in norms are
vibrational, vibronic, closure and temporal. Limits reject violations before
scoring. Residual penalties are quadratic, rank and work are linear.
Sum local scores with correctly partitioned physical energy. Override work
with a measured estimate. Use force_check against independent forces.
Trial covariance is checked against projected classical equilibrium or
the dense mass-weighted quantum reference.

Use strain for a bond Jacobian, gaussian for symmetric even derivatives,
cumulant for selected sample clusters, and normal_order with lie_basis
for small real modules. Cluster enumeration and Lie closure can be expensive.
shifted_green builds recursive off-diagonal SVD factors from a dense SPD
solve. Its setup is cubic and the tolerance controls absolute Frobenius
error in exact arithmetic. No near-linear construction guarantee.
influence supports batched PyTorch device tensors, including float32 on MPS.
The existing float64 VibrationResponse path is unsuitable for MPS.
Run python -m pytest tests/test_perc_vibronic.py tests/test_perc_vibration_response.py.
