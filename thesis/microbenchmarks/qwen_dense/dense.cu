#include <cuda.h>
#include <math_constants.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda/barrier>
#include <cstddef>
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

// A K or V half-stage holds four 32x32 BF16 tiles. Each operand has its
// own transaction barrier so consuming K never has to wait for V.
template<int Operand>
__device__ __forceinline__ Barrier::arrival_token issue_half(
    Stage& dst, const CUtensorMap* map, int row, int length, Barrier& bar) {
    static_assert(Operand==0 || Operand==1);
    static_assert(sizeof(dst.tile[Operand])==8192);
    #pragma unroll
    for(int col=0;col<4;col++)
        tma::cp_async_bulk_tensor_2d_global_to_shared(
            dst.tile[Operand][col],map,col*T,row+Operand*KV*length,bar);
    return cuda::device::barrier_arrive_tx(bar,1,sizeof(dst.tile[Operand]));
}

// 0/1/2 = regular, serial, primed pipeline. Audit controls: 3/4 reproduce
// the original serial/pipeline, 5 launches 3 with padding, 6 changes only
// issuer election in 4. Mode 7 alternates K and V in one 16 KiB stage.
// All variants share the same arithmetic and layout.
template<int Mode>
__global__ void attention(const B* q, const B* h, const B* g, int nh, int ng,
                           const __grid_constant__ CUtensorMap hm,
                           const __grid_constant__ CUtensorMap gm, float* partial) {
    constexpr bool Serial=Mode==1 || Mode==3;
    constexpr bool Late=Mode==4 || Mode==6;
    constexpr int Stages=(Late || Mode==2) ? 2 : 1;
    constexpr bool Split=Mode==7;
    constexpr int Barriers=Split ? 2 : Stages;
    __shared__ Stage buf[Stages];
    __shared__ Barrier bars[Barriers];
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
            for(int i=0;i<Barriers;i++) init(&bars[i],1);
            tma::fence_proxy_async_shared_cta();
        }
    }
    __syncthreads();
    // Keep the elected lane fixed for both arrival and wait. The uniform
    // warp predicate lets nvcc lower the eight copies without lane peeling.
    bool issuer=d==0;
    if constexpr(Mode==1 || Mode==2 || Mode==6 || Split) {
        unsigned warp=__shfl_sync(0xffffffffu,threadIdx.x/32,0);
        // CUDA 13.0 ships the PTX instruction but not the C++ wrapper.
        unsigned elected;
        asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; "
                     "selp.u32 %0, 1, 0, p; }" : "=r"(elected));
        // In split mode warp 0 computes softmax while warp 1 issues K
        // for the next step and waits for V for the current one.
        issuer=warp==(Split ? 1u : 0u) && elected;
    }
    Barrier::arrival_token token, second;
    if constexpr(Split) {
        if(issuer) token=issue_half<0>(buf[0],map,row,length,bars[0]);
    } else if constexpr(Late || Mode==2) {
        if(issuer) {
            token=issue(buf[0],map,row,length,bars[0]);
            if constexpr(Mode==2)
                second=issue(buf[1],map,row+T,length,bars[1]);
        }
    }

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
        } else if(issuer) {
            if constexpr(Split) {
                // V is free after the previous step's final CTA sync.
                second=issue_half<1>(b,map,row+step*T,length,bars[1]);
                bars[0].wait(std::move(token));
            } else if constexpr(Mode==2) {
                if(s==0) bars[0].wait(std::move(token));
                else bars[1].wait(std::move(second));
            } else {
                if constexpr(Serial) token=issue(b,map,row+step*T,length,bars[s]);
                bars[s].wait(std::move(token));
                if constexpr(Late)
                    if(step+1<Chunk/T)
                        token=issue(buf[1-s],map,row+(step+1)*T,length,bars[1-s]);
            }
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
        // Publish completion of every K read before TMA can overwrite it.
        if constexpr(Split) tma::fence_proxy_async_shared_cta();
        __syncthreads();
        if constexpr(Split) {
            if(issuer) {
                if(step+1<Chunk/T)
                    token=issue_half<0>(b,map,row+(step+1)*T,length,bars[0]);
                bars[1].wait(std::move(second));
            }
        }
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
        // All readers are done with s. Refill it BEFORE waiting on 1-s.
        if constexpr(Mode==2) {
            if(issuer && step+2<Chunk/T) {
                int next=row+(step+2)*T;
                if(s==0) token=issue(buf[0],map,next,length,bars[0]);
                else second=issue(buf[1],map,next,length,bars[1]);
            }
        }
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
// Mode 5 executes the exact same instructions as 3, with unused dynamic
// shared memory matching the original pipeline's total shared allocation.
static const char* padding(size_t& bytes) {
    cudaFuncAttributes serial{}, pipeline{};
    CHECK(cudaFuncGetAttributes(&serial,attention<3>));
    CHECK(cudaFuncGetAttributes(&pipeline,attention<4>));
    if(pipeline.sharedSizeBytes<=serial.sharedSizeBytes) return "unexpected stage sizes";
    bytes=pipeline.sharedSizeBytes-serial.sharedSizeBytes;
    return nullptr;
}

template<int M>
static const char* resources(int* values,size_t extra=0) {
    cudaFuncAttributes f{};
    CHECK(cudaFuncGetAttributes(&f,attention<M>));
    int blocks=0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,attention<M>,D,extra));
    values[0]=f.numRegs;
    values[1]=int(f.sharedSizeBytes);
    values[2]=int(extra);
    values[3]=blocks;
    return nullptr;
}

extern "C" const char* describe(int mode,int* values) {
    size_t extra=0;
    switch(mode) {
        case 0: return resources<0>(values);
        case 1: return resources<1>(values);
        case 2: return resources<2>(values);
        case 3: return resources<3>(values);
        case 4: return resources<4>(values);
        case 5:
            if(auto err=padding(extra)) return err;
            return resources<3>(values,extra);
        case 6: return resources<6>(values);
        case 7: return resources<7>(values);
        default: return "invalid mode";
    }
}

extern "C" const char* bench(int mode,B* q,B* h,B* g,int nh,int ng,float* tmp,float* out,
                             cudaStream_t stream,int count,float* times) {
    if(nh<0 || ng<0 || nh+ng<=0 || nh%Chunk || ng%Chunk || mode<0 || mode>7)
        return "invalid placement or mode";
    CUtensorMap hm{},gm{};
    if(mode && ((nh && encode(&hm,h,nh)!=CUDA_SUCCESS) ||
                (ng && encode(&gm,g,ng)!=CUDA_SUCCESS))) return "tensor map encoding failed";
    int chunks=(nh+ng)/Chunk;
    size_t extra=0;
    if(mode==5) {
        if(auto err=padding(extra)) return err;
    }
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    for(int i=0;i<count;i++) {
        CHECK(cudaEventRecord(a,stream));
        #define RUN(M) attention<M><<<dim3(chunks,Heads),D,extra,stream>>>(q,h,g,nh,ng,hm,gm,tmp)
        switch(mode) {
            case 0: RUN(0); break;
            case 1: RUN(1); break;
            case 2: RUN(2); break;
            case 3: case 5: RUN(3); break;
            case 4: RUN(4); break;
            case 6: RUN(6); break;
            case 7: RUN(7); break;
        }
        #undef RUN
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
