#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#define CHECK(x) do { auto e=(x); if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));exit(1);} }while(0)
__global__ void add(const float* a,const float* b,float* c,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)c[i]=a[i]+b[i];}
int main(){int n=1003; size_t bytes=n*sizeof(float);float *a,*b,*c;CHECK(cudaMalloc(&a,bytes));CHECK(cudaMalloc(&b,bytes));CHECK(cudaMalloc(&c,bytes));CHECK(cudaMemset(a,0,bytes));CHECK(cudaMemset(b,0,bytes));add<<<(n+255)/256,256>>>(a,b,c,n);CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());float out[1003];CHECK(cudaMemcpy(out,c,bytes,cudaMemcpyDeviceToHost));for(float x:out)if(x!=0)return 1;CHECK(cudaFree(a));CHECK(cudaFree(b));CHECK(cudaFree(c));puts("pass");}
