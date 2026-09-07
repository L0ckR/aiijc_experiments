"""CPU source-semantics fallback for pinned PointNet2 FPS and Uni3D grouping.

FPS follows erikwijmans/Pointnet2_PyTorch b5ceb6d9ca0467ea34beb81023f96ee82228f626
(UNLICENSE): first point0, origin exclusion, strided thread candidates and tree tie order.
CPU arithmetic has NOT been proved bit-equivalent to CUDA fused arithmetic.
"""
import numpy as np
import torch


def fps_indices(xyz, count):
    values=np.asarray(xyz)
    if values.dtype!=np.float32 or values.ndim!=2 or values.shape[1]!=3 or not np.isfinite(values).all():
        raise ValueError('Finite float32 Nx3 points required')
    n=len(values)
    if n<1 or not isinstance(count,int) or not 1<=count<=n:raise ValueError('Invalid FPS size')
    threads=min(512,1<<(n.bit_length()-1));columns=(n+threads-1)//threads
    grid=np.arange(threads*columns).reshape(columns,threads).T
    valid=grid<n;safe=np.minimum(grid,n-1)
    eligible=((values[:,0]*values[:,0]+values[:,1]*values[:,1])+values[:,2]*values[:,2])>np.float32(.001)
    distance=np.full(n,1e10,np.float32);selected=np.zeros(count,np.int64);old=0
    for step in range(1,count):
        delta=values-values[old];new=(delta[:,0]*delta[:,0]+delta[:,1]*delta[:,1])+delta[:,2]*delta[:,2]
        distance[eligible]=np.minimum(distance[eligible],new[eligible])
        candidates=np.where(valid & eligible[safe],distance[safe],np.float32(-1))
        position=candidates.argmax(1);best=candidates[np.arange(threads),position];indices=np.where(best>=0,grid[np.arange(threads),position],0)
        width=threads//2
        while width:
            use_right=best[width:2*width]>best[:width]
            best= np.where(use_right,best[width:2*width],best[:width])
            indices=np.where(use_right,indices[width:2*width],indices[:width]);width//=2
        old=int(indices[0]);selected[step]=old
    return selected


def group_cpu(points,num_group=512,group_size=64):
    if points.device.type!='cpu' or points.dtype!=torch.float32 or points.ndim!=3 or points.shape[-1]!=6 or not torch.isfinite(points).all():
        raise ValueError('Finite CPU float32 BxNx6 required')
    if not 1<=group_size<=points.shape[1]:raise ValueError('Invalid neighborhood size')
    xyz=points[:,:,:3].contiguous();color=points[:,:,3:].contiguous()
    center_indices=torch.from_numpy(np.stack([fps_indices(row.detach().numpy(),num_group) for row in xyz]))
    batch=torch.arange(len(points))[:,None];center=xyz[batch,center_indices]
    distances=-2*torch.matmul(center,xyz.permute(0,2,1));distances+=torch.sum(center**2,-1).unsqueeze(-1);distances+=torch.sum(xyz**2,-1).unsqueeze(1)
    neighbor_indices=torch.topk(distances,group_size,dim=-1,largest=False,sorted=False).indices
    neighborhoods=xyz[batch.unsqueeze(-1),neighbor_indices]-center.unsqueeze(2)
    colors=color[batch.unsqueeze(-1),neighbor_indices]
    return neighborhoods,center,torch.cat((neighborhoods,colors),dim=-1),center_indices,neighbor_indices
