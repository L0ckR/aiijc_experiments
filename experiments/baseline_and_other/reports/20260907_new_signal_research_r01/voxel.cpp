#include <cmath>
#include <algorithm>
#include <cstdint>
extern "C" int voxel(const double* v, const int64_t* f, int nf, uint8_t* out) {
 int covered=0;
 for(int t=0;t<nf;t++) {
  double tri[3][3],e[3][3],normal[3];
  for(int a=0;a<3;a++) for(int d=0;d<3;d++) tri[a][d]=v[f[t*3+a]*3+d];
  for(int a=0;a<3;a++) for(int d=0;d<3;d++) e[a][d]=tri[(a+1)%3][d]-tri[a][d];
  for(int d=0;d<3;d++) normal[d]=e[0][(d+1)%3]*e[1][(d+2)%3]-e[0][(d+2)%3]*e[1][(d+1)%3];
  double norm=0;for(int d=0;d<3;d++) norm+=normal[d]*normal[d];if(std::sqrt(norm)<=1e-14) continue;
  double axes[10][3]; for(int d=0;d<3;d++)axes[0][d]=normal[d];
  for(int a=0;a<3;a++) for(int d=0;d<3;d++){int k=1+a*3+d;for(int j=0;j<3;j++) axes[k][j]=0;axes[k][(d+1)%3]=-e[a][(d+2)%3];axes[k][(d+2)%3]=e[a][(d+1)%3];}
  double lo[3],hi[3],pmin[10],pmax[10],radius[10];int start[3],stop[3];
  for(int d=0;d<3;d++){lo[d]=std::min({tri[0][d],tri[1][d],tri[2][d]});hi[d]=std::max({tri[0][d],tri[1][d],tri[2][d]});start[d]=std::max(0,int(std::floor((lo[d]+.5)*64))-1);stop[d]=std::min(63,int(std::floor((hi[d]+.5)*64))+1);}
  for(int k=0;k<10;k++){radius[k]=0;for(int d=0;d<3;d++)radius[k]+=std::abs(axes[k][d])/128.;double p[3]={0,0,0};for(int a=0;a<3;a++)for(int d=0;d<3;d++)p[a]+=tri[a][d]*axes[k][d];pmin[k]=std::min({p[0],p[1],p[2]});pmax[k]=std::max({p[0],p[1],p[2]});}
  bool touched=false;
  for(int x=start[0];x<=stop[0];x++)for(int y=start[1];y<=stop[1];y++)for(int z=start[2];z<=stop[2];z++){
   double c[3]={-.5+(x+.5)/64.,-.5+(y+.5)/64.,-.5+(z+.5)/64.};bool ok=true;
   for(int d=0;d<3;d++)if(lo[d]-c[d]>1./128. || hi[d]-c[d]<-1./128.)ok=false;
   for(int k=0;ok&&k<10;k++){double shift=0;for(int d=0;d<3;d++)shift+=c[d]*axes[k][d];if(pmin[k]-shift>radius[k]+1e-12 || pmax[k]-shift<-radius[k]-1e-12)ok=false;}
   if(ok){out[(x*64+y)*64+z]=1;touched=true;}
  }
  covered+=touched;
 }
 return covered;
}
