"""Count the learned parameters in each .mar model file."""
import io, zipfile
from pathlib import Path
import torch

for mar in sorted(Path('/app/model-store').glob('*.mar')):
    with zipfile.ZipFile(mar) as z:
        name = next(n for n in z.namelist() if n.endswith('.pth'))
        state = torch.load(io.BytesIO(z.read(name)), map_location='cpu')
    state = state.get('state_dict', state)
    # Batch-norm running statistics are stored but not learned.
    n = sum(v.numel() for k, v in state.items()
            if not k.endswith(('running_mean', 'running_var', 'num_batches_tracked')))
    print(f'{mar.stem}: {n / 1e6:.1f} M parameters, file {mar.stat().st_size / 1e6:.0f} MB')
