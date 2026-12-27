// Somme entre 2 cartes sans lien NVLink. Petits echanges : envoi direct chez l'autre. Gros : par la memoire du serveur, les deux sens du PCIe en meme temps.
// Compatible graphes CUDA : les numeros d'echange sont lus dans la memoire de la carte, par morceau, et non passes en argument.
// Morceaux a place fixe et deux tampons alternes : finir l'echange n+1 prouve que l'autre carte a fini de lire l'echange n.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
constexpr int PETIT=8192, NP=64, GROS=16384, NG=1024, T=256;       // octets par morceau, nombre max de morceaux
struct Meta{ unsigned petit[NP*32]; unsigned gros[NG*8]; char envoi[2][NP*PETIT]; };   // drapeaux ecrits par l'autre carte + tampon recu
struct Compte{ unsigned petit[NP]; unsigned ecrit[NG]; unsigned lu[NG]; };             // memoire locale
__device__ __forceinline__ void attendre(const unsigned*f,unsigned s){ while((int)(*(const volatile unsigned*)f-s)<0); __threadfence_system(); }
__device__ __forceinline__ int4 somme(int4 a,int4 b){ int4 r; const __half2*x=(const __half2*)&a,*y=(const __half2*)&b; __half2*z=(__half2*)&r; for(int i=0;i<4;i++) z[i]=__hadd2(x[i],y[i]); return r; }
__global__ void petit(const int4*in,int4*out,int n,Meta*moi,Meta*autre,Compte*c){
  const int q=blockIdx.x,t=threadIdx.x,P=PETIT/16,a=q*P,f=min(n,a+P); const unsigned s=c->petit[q]+1; int4*w=(int4*)(autre->envoi[s&1]+q*PETIT); const int4*r=(const int4*)(moi->envoi[s&1]+q*PETIT);
  for(int i=a+t;i<f;i+=T) w[i-a]=in[i];
  __threadfence_system(); __syncthreads();
  if(t==0){ *(volatile unsigned*)(autre->petit+q*32)=s; __threadfence_system(); attendre(moi->petit+q*32,s); }
  __syncthreads();
  for(int i=a+t;i<f;i+=T) out[i]=somme(in[i],r[i-a]);
  __syncthreads(); if(t==0) c->petit[q]=s;
}
__global__ void gros(const int4*in,int4*out,int n,Meta*moi,Meta*autre,Compte*c,char*ram_moi,const char*ram_autre){
  const int t=threadIdx.x,P=GROS/16,nc=(n+P-1)/P,ng=gridDim.x>>1,lecteur=blockIdx.x&1;
  for(int q=blockIdx.x>>1;q<nc;q+=ng){ const int a=q*P,f=min(n,a+P); unsigned*k=(lecteur?c->lu:c->ecrit)+q; const unsigned s=*k+1; const size_t o=((size_t)(s&1)*NG+q)*GROS;
    if(!lecteur){ int4*w=(int4*)(ram_moi+o); for(int i=a+t;i<f;i+=T) w[i-a]=in[i]; __threadfence_system(); __syncthreads(); if(t==0) *(volatile unsigned*)(autre->gros+q*8)=s; }
    else { if(t==0) attendre(moi->gros+q*8,s); __syncthreads(); const int4*r=(const int4*)(ram_autre+o); for(int i=a+t;i<f;i+=T) out[i]=somme(in[i],r[i-a]); }
    __syncthreads(); if(t==0) *k=s; __syncthreads(); }
}
extern "C"{
size_t muse_taille_meta(){return sizeof(Meta);} size_t muse_taille_compte(){return sizeof(Compte);} size_t muse_taille_ram(){return (size_t)2*NG*GROS;}
size_t muse_max(){return (size_t)NG*GROS;}
int muse_zero(void*p,size_t n){cudaError_t e=cudaMemset(p,0,n); return e?e:cudaDeviceSynchronize();}
int muse_enregistrer(void*p,size_t n,void**d){cudaError_t e=cudaHostRegister(p,n,cudaHostRegisterMapped); return e?e:cudaHostGetDevicePointer(d,p,0);}
int muse_somme(const void*in,void*out,size_t octets,void*moi,void*autre,void*c,void*rm,void*ra,size_t seuil,void*stream){
  const int n=octets/16; cudaStream_t s=(cudaStream_t)stream;
  if(octets<=seuil) petit<<<(octets+PETIT-1)/PETIT,T,0,s>>>((const int4*)in,(int4*)out,n,(Meta*)moi,(Meta*)autre,(Compte*)c);
  else { int nc=(octets+GROS-1)/GROS; gros<<<2*min(32,nc),T,0,s>>>((const int4*)in,(int4*)out,n,(Meta*)moi,(Meta*)autre,(Compte*)c,(char*)rm,(const char*)ra); }
  return cudaGetLastError(); }
}
