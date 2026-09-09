import torch
from src.training_contracts import accumulation_weight,microbatch_sizes

def test_screen_update_counts():
 sizes=microbatch_sizes(1553,2)
 assert len(sizes)==777 and sizes[-1]==1 and (len(sizes)+3)//4*3==585
 assert accumulation_weight(776,sizes,4)==1
 for start in range(0,len(sizes),4):assert abs(sum(accumulation_weight(i,sizes,4) for i in range(start,min(start+4,len(sizes))))-1)<1e-12

def test_partial_sample_weighted_gradients():
 torch.manual_seed(7)
 for n in (1,5,8,9):
  x=torch.randn(n,3,dtype=torch.float64);y=torch.randn(n,1,dtype=torch.float64)
  a=torch.nn.Linear(3,1).double();b=torch.nn.Linear(3,1).double();b.load_state_dict(a.state_dict());sizes=microbatch_sizes(n,2)
  # Compare each optimizer window to its full sample-mean loss.
  for start in range(0,len(sizes),4):
   a.zero_grad();b.zero_grad();lo=2*start;hi=min(n,lo+8)
   ((a(x[lo:hi])-y[lo:hi])**2).mean().backward()
   for i in range(start,min(start+4,len(sizes))):(((b(x[2*i:2*i+sizes[i]])-y[2*i:2*i+sizes[i]])**2).mean()*accumulation_weight(i,sizes,4)).backward()
   for pa,pb in zip(a.parameters(),b.parameters()):torch.testing.assert_close(pa.grad,pb.grad,atol=1e-12,rtol=1e-12)
