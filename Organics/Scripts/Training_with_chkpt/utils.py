import contextlib
import torch

def _safe(x):
    """
    Replaces NaN and infinite values, if they arise, with finite values.
    Safegaurd only
    """
    return torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

def cutoff_rbf(dist, cutoff=10.0, num_rbf=16):
    """
    Constructs graph edges and RBF distance features
    """
    centers = torch.linspace(0, cutoff, num_rbf, device=dist.device)
    w = centers[1] - centers[0]
    mask = (dist > 0) & (dist <= cutoff)
    i, j = mask.nonzero(as_tuple=True)
    d = dist[i, j].unsqueeze(1)
    rbf = torch.exp(-((d - centers) ** 2) / (2 * w * w))
    return torch.stack([i, j], dim=0), rbf

def _center(X):
    """
    Center atomic coordinates at centroid.
    """
    return X - X.mean(dim=0, keepdim=True)

def _kabsch_rot(P, Q):
    """
    Computes Kabsch rotation matrix between centered structures
    """
    C = torch.matmul(P.t(), Q)
    V, S, Wt = torch.linalg.svd(C)
    d = torch.sign(torch.linalg.det(torch.matmul(V, Wt)))
    D = torch.diag(torch.tensor([1.0, 1.0, d], device=P.device, dtype=P.dtype))
    return V @ D @ Wt

def kabsch_align_and_rmsd(pred, true):
    """
    Aligns reference and predicted TSs to calculate RMSD
    """
    P, Q = _center(pred), _center(true)
    R = _kabsch_rot(P, Q)
    P_rot = P @ R
    mse = ((P_rot - Q) ** 2).mean()
    return float(torch.sqrt(mse).item())

@contextlib.contextmanager
def _cuda_sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()
    yield
    if torch.cuda.is_available(): torch.cuda.synchronize()
