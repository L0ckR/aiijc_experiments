"""Vectorized shared-edge adjacency; preserves the reference set implementation."""
import numpy as np
from scipy.sparse import csr_matrix

class Neighbors:
    def __init__(self,matrix):self.matrix=matrix
    def __len__(self):return self.matrix.shape[0]
    def __getitem__(self,i):
        if not 0<=i<len(self):raise IndexError(i)
        return self.matrix.indices[self.matrix.indptr[i]:self.matrix.indptr[i+1]]


def adjacency_csr(edges, owner, starts, nfaces):
    degree=np.diff(starts);begin=starts[:-1]
    valid=edges[begin,0]!=edges[begin,1]
    boundary=np.zeros(nfaces,np.float32);nonmanifold=np.zeros(nfaces,np.float32)
    single=begin[(degree==1)&valid];np.add.at(boundary,owner[single],1)
    pair=begin[(degree==2)&valid];a=owner[pair];b=owner[pair+1]
    repeated=a==b;np.add.at(boundary,a[repeated],1)
    source=[a[~repeated],b[~repeated]];dest=[b[~repeated],a[~repeated]]
    for start,end in zip(begin[(degree>2)&valid],starts[1:][(degree>2)&valid]):
        members=np.unique(owner[start:end])
        if len(members)==1:boundary[members]+=1
        elif len(members)>2:nonmanifold[members]+=1
        rows=np.repeat(members,len(members));cols=np.tile(members,len(members));keep=rows!=cols
        source.append(rows[keep]);dest.append(cols[keep])
    source=np.concatenate(source);dest=np.concatenate(dest)
    matrix=csr_matrix((np.ones(len(source),bool),(source,dest)),shape=(nfaces,nfaces),dtype=bool)
    matrix.sum_duplicates();matrix.sort_indices()
    return Neighbors(matrix),boundary,nonmanifold
