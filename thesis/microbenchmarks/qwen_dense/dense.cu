#include <cuda.h>
#include <math_constants.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda/barrier>
#include <utility>
#include <cstdio>

using B = __nv_bfloat16;
using Barrier = cuda::barrier<cuda::thread_scope_block>;
namespace tma = cuda::device::experimental;
constexpr int D=128, T=32, Chunk=256, Heads=40, KV=8;
struct alignas(128) Stage { B tile[2][4][T][T]; };
static_assert(sizeof(Stage)==16384);

__device__ __forceinline__ Barrier::arrival_token issue(
    Stage& dst, const CUtensorMap* map, int row, int length, Barrier& bar) {
    #pragma unroll
    for(int i=0;i<8;i++)
        tma::cp_async_bulk_tensor_2d_global_to_shared(
            dst.tile[i/4][i%4],map,(i%4)*T,row+(i/4)*KV*length,bar);
    return cuda::device::barrier_arrive_tx(bar,1,sizeof(Stage));
}

template<int Mode> // 0 regular, 1 immediately wait, 2 prefetch into alternating stages
__global__ void attention(const B* q, const B* h, const B* g, int nh, int ng,
                           const __grid_constant__ CUtensorMap hm,
                           const __grid_constant__ CUtensorMap gm, float* partial) {
    constexpr int Stages=Mode==2 ? 2 : 1;
    __shared__ Stage buf[Stages];
    __shared__ Barrier bars[Stages];
    __shared__ float score[T], scale, maximum, denom;
    int d=threadIdx.x, head=blockIdx.y, start=blockIdx.x*Chunk;
    // Placement boundaries are chunk-aligned. Each group of five queries shares one KV head.
    bool grace=start>=nh;
    int length=grace ? ng : nh;
    int row=(head/5)*length+start-(grace ? nh : 0);
    const CUtensorMap* map=grace ? &gm : &hm;
    const B* src=grace ? g : h;
    float query=float(q[head*D+d]), acc=0;
    if(d==0) {
        maximum=-CUDART_INF_F;
        denom=0;
        if constexpr(Mode!=0) {
            for(int i=0;i<Stages;i++) init(&bars[i],1);
            tma::fence_proxy_async_shared_cta();
        }
    }
    __syncthreads();
    Barrier::arrival_token token;
    if constexpr(Mode==2)
        if(d==0) token=issue(buf[0],map,row,length,bars[0]);

    #pragma unroll 1
    for(int step=0;step<Chunk/T;step++) {
        int s=step%Stages;
        Stage& b=buf[s];
        if constexpr(Mode==0) {
            #pragma unroll
            for(int r=0;r<T;r++) {
                int offset=(row+step*T+r)*D+d;
                b.tile[0][d/T][r][d%T]=src[offset];
                b.tile[1][d/T][r][d%T]=src[offset+KV*length*D];
            }
        } else if(d==0) {
            if constexpr(Mode==1) token=issue(b,map,row+step*T,length,bars[s]);
            bars[s].wait(std::move(token));
            if constexpr(Mode==2)
                if(step+1<Chunk/T)
                    token=issue(buf[1-s],map,row+(step+1)*T,length,bars[1-s]);
        }
        __syncthreads();
        // One dimension per thread. Reduce four 32-wide partial dots per token.
        __shared__ float dots[4][T];
        #pragma unroll
        for(int r=0;r<T;r++) {
            float dot=query*float(b.tile[0][d/T][r][d%T]);
            for(int k=16;k;k/=2) dot+=__shfl_down_sync(0xffffffff,dot,k);
            if(d%T==0) dots[d/T][r]=dot;
        }
        __syncthreads();
        if(d<T) {
            float x=(dots[0][d]+dots[1][d]+dots[2][d]+dots[3][d])*rsqrtf(float(D));
            float m=fmaxf(x,maximum);
            for(int k=16;k;k/=2) m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,k));
            float w=expf(x-m), sum=w;
            score[d]=w;
            for(int k=16;k;k/=2) sum+=__shfl_xor_sync(0xffffffff,sum,k);
            if(d==0) {
                scale=expf(maximum-m);
                denom=denom*scale+sum;
                maximum=m;
            }
        }
        __syncthreads();
        acc*=scale;
        #pragma unroll
        for(int r=0;r<T;r++) acc+=score[r]*float(b.tile[1][d/T][r][d%T]);
        if constexpr(Mode!=0) tma::fence_proxy_async_shared_cta();
        __syncthreads();
    }
    float* p=partial+(head*gridDim.x+blockIdx.x)*(D+2);
    p[d]=acc;
    if(d==0) { p[D]=maximum; p[D+1]=denom; }
}

// Merge unnormalized numerators with a single softmax over BOTH memory regions.
__global__ void merge(const float* p,int chunks,float* out) {
    int d=threadIdx.x;
    p+=blockIdx.x*chunks*(D+2);
    float m=-CUDART_INF_F;
    for(int i=0;i<chunks;i++) m=fmaxf(m,p[i*(D+2)+D]);
    float sum=0, val=0;
    for(int i=0;i<chunks;i++,p+=D+2) {
        float a=expf(p[D]-m);
        val+=a*p[d];
        sum+=a*p[D+1];
    }
    out[blockIdx.x*D+d]=val/sum;
}

static CUresult encode(CUtensorMap* m,B* ptr,int n) {
    cuuint64_t dims[]={D,cuuint64_t(n)*KV*2}, stride[]={D*sizeof(B)};
    cuuint32_t box[]={T,T}, step[]={1,1};
    return cuTensorMapEncodeTiled(m,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,ptr,dims,stride,box,step,
        CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

#define CHECK(call) do { auto err=(call); if(err!=cudaSuccess) return cudaGetErrorString(err); } while(0)
extern "C" const char* bench(int mode,B* q,B* h,B* g,int nh,int ng,float* tmp,float* out,
                             cudaStream_t stream,int count,float* times) {
    if(nh<0 || ng<0 || nh+ng<=0 || nh%Chunk || ng%Chunk || mode<0 || mode>2)
        return "invalid placement or mode";
    CUtensorMap hm{},gm{};
    if(mode && ((nh && encode(&hm,h,nh)!=CUDA_SUCCESS) ||
                (ng && encode(&gm,g,ng)!=CUDA_SUCCESS))) return "tensor map encoding failed";
    int chunks=(nh+ng)/Chunk;
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    for(int i=0;i<count;i++) {
        CHECK(cudaEventRecord(a,stream));
        #define RUN(M) attention<M><<<dim3(chunks,Heads),D,0,stream>>>(q,h,g,nh,ng,hm,gm,tmp)
        if(mode==0) RUN(0);
        else if(mode==1) RUN(1);
        else RUN(2);
        merge<<<Heads,D,0,stream>>>(tmp,chunks,out);
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(b,stream));
        CHECK(cudaEventSynchronize(b));
        CHECK(cudaEventElapsedTime(times+i,a,b));
    }
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    return nullptr;
}
