// GGML row formats. One warp computes one result without staging a
// dequantized matrix. All supported block sizes are multiples of two.
typedef unsigned char U8;
DEVICE float scale16(const U8 *p) {
    return unpack16(*reinterpret_cast<const Half *>(p));
}
template<unsigned B>
DEVICE void q4k_tile(const U8 *row, const float *x, unsigned k,float (&acc)[B]) {
    unsigned lane=tid()%32;
    for (unsigned i=0;i<k;i+=256,row+=144) {
        float d=scale16(row), m=scale16(row+2);
        const U8 *sc=row+4;
        #pragma unroll
        for (unsigned g=0;g<8;g++) {
            unsigned s=g<4 ? sc[g]&63 : (sc[g+4]&15) | ((sc[g-4]>>6)<<4);
            unsigned z=g<4 ? sc[g+4]&63 : (sc[g+4]>>4) | ((sc[g]>>6)<<4);
            unsigned q=(row[16+g/2*32+lane]>>(4*(g%2)))&15;
            float weight=d*s*q-m*z;
            #pragma unroll
            for (unsigned r=0;r<B;r++) acc[r]+=weight*x[r*k+i+g*32+lane];
        }
    }
}
DEVICE float q4k_dot(const U8 *row, const float *x, unsigned k) {
    float acc[1]={};
    q4k_tile(row,x,k,acc);
    return warp_sum(acc[0]);
}
// IQ3_S packs two 9-bit codebook indices and eight explicit signs per lane.
template<unsigned B>
DEVICE __attribute__((always_inline)) void iq3s_tile(const U8 *row,const float *x,unsigned k,const U8 *tables,float (&acc)[B],const unsigned *offsets=nullptr) {
    const unsigned *grid=reinterpret_cast<const unsigned *>(tables+19584);
    unsigned lane=tid()%32,g=lane/4;
    for (unsigned i=0;i<k;i+=256,row+=110) {
        unsigned scale=(row[106+g/2]>>(4*(g%2)))&15;
        unsigned hi=row[66+g]>>(2*(lane%4)), signs=row[74+lane];
        // 110-byte blocks preserve two-byte alignment even for odd blocks.
        unsigned pair=reinterpret_cast<const Half *>(row+2)[lane];
        float sum[B]={};
        #pragma unroll
        for (unsigned j=0;j<2;j++) {
            unsigned code=grid[((pair>>(8*j))&255) | (((hi>>j)&1)<<8)];
            #pragma unroll
            for (unsigned l=0;l<4;l++) {
                unsigned bit=4*j+l;
                float mag=float((code>>(8*l))&255);
                float weight=(signs>>bit)&1 ? -mag : mag;
                #pragma unroll
                for (unsigned r=0;r<B;r++) sum[r]+=weight*x[(offsets ? offsets[r] : r*k)+i+8*lane+bit];
            }
        }
        #pragma unroll
        for (unsigned r=0;r<B;r++) acc[r]+=scale16(row)*(1+2*scale)*sum[r];
    }
}
DEVICE float iq3s_dot(const U8 *row,const float *x,unsigned k,const U8 *tables) {
    float acc[1]={};
    iq3s_tile(row,x,k,tables,acc);
    return warp_sum(acc[0]);
}
// Two 8-byte register tables avoid lane-serialized constant loads.
// prmt selects a byte; the upper three bytes sign-extend that selector.
DEVICE int iq4_value(unsigned q) {
    unsigned sel=(q&7)*0x1111u | 0x8880u;
    int lo,hi;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(0xbfad9881u), "r"(0xf6eaddcfu), "r"(sel));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(0x26190d01u), "r"(0x71594535u), "r"(sel));
    return q&8 ? hi : lo;
}
template<bool q5,unsigned B>
DEVICE __attribute__((always_inline)) void small_tile(const U8 *row,const float *x,unsigned k,float (&acc)[B],const unsigned *offsets) {
    // Four lanes share a 32-value block. Q5's extra bit plane is
    // little-endian and starts at byte 2, not aligned to a word.
    unsigned lane=tid()%32, j=lane%4*4;
    for (unsigned b=lane/4;b<k/32;b+=8) {
        const U8 *p=row+b*(q5?22:18);
        float sum[B]={};
        #pragma unroll
        for (unsigned t=0;t<4;t++) {
            unsigned q=p[(q5?6:2)+j+t];
            #pragma unroll
            for (unsigned half=0;half<2;half++) {
                unsigned col=j+t+16*half, low=(q>>(4*half))&15;
                int v=q5 ? int(low+(((p[2+col/8]>>(col%8))&1)<<4))-16 : iq4_value(low);
                #pragma unroll
                for (unsigned r=0;r<B;r++) sum[r]+=float(v)*x[offsets[r]+b*32+col];
            }
        }
        #pragma unroll
        for (unsigned r=0;r<B;r++) acc[r]+=scale16(p)*sum[r];
    }
}
template<bool q5>
DEVICE float small_dot(const U8 *row,const float *x,unsigned k) {
    float acc[1]={};
    const unsigned offset=0;
    small_tile<q5>(row,x,k,acc,&offset);
    return warp_sum(acc[0]);
}
DEVICE float gguf_dot(unsigned type,const U8 *w,const float *x,unsigned k,const U8 *tables) {
    if (type==21) return iq3s_dot(w,x,k,tables);
    if (type==12) return q4k_dot(w,x,k);
    if (type==20) return small_dot<false>(w,x,k);
    if (type==6) return small_dot<true>(w,x,k);
    return warp_sum(q8_partial(reinterpret_cast<const Byte *>(w),x,k));
}

KERNEL void gguf_gu(const U8 *bank,const float *scale,unsigned type,U64 rb,U64 eb,
                    const U8 *tables,const int *ids,const float *x,float *h,
                    unsigned d,unsigned ff,unsigned top,unsigned rows,unsigned count,float gc,float uc) {
    unsigned i=block()*8+tid()/32;
    if (i>=rows) return;
    unsigned slot=i/ff, e=unsigned(ids[slot]);
    float result=0;
    if (e<count) {
        const U8 *w=bank+e*eb+(i%ff)*rb;
        const float *input=x+slot/top*d;
        float s=scale ? scale[e] : 1;
        float g=gguf_dot(type,w,input,d,tables);
        float u=gguf_dot(type,w+ff*rb,input,d,tables);
        result=activate(g*s,u*s,gc,uc);
    }
    if (!(tid()%32)) h[i]=result;
}

// Finish a channel where the last expert sum is already in a register.
// The live row descriptor is refreshed on graph replay.
DEVICE void finish_channel(float *out,unsigned i,unsigned d,float v,const MoeFinish &f) {
    if (!f.taps) { out[i]=v; return; }
    unsigned r=i/d,c=i%d;
    float *ring=f.rows.n ? (float*)history_addr(f.rows,0,r) : f.ring;
    unsigned pos=f.rows.n ? f.rows.live->pos[r] : f.pos;
    const float *taps=f.taps+c*4;
    float a=pos ? ring[((pos-1)&15)*d+c] : 0;
    float z=pos>1 ? ring[((pos-2)&15)*d+c] : 0;
    float t=pos>2 ? ring[((pos-3)&15)*d+c] : 0;
    float conv=t*taps[0]+z*taps[1]+a*taps[2]+v*taps[3];
    out[i]=(conv+v)*0.4472135955f+f.res[i];
    ring[(pos&15)*d+c]=v;
}

DEVICE void direct_down(const U8 *bank,const float *scale,unsigned type,U64 rb,U64 eb,
                      const U8 *tables,const int *ids,const float *weights,const float *h,float *y,
                      unsigned d,unsigned ff,unsigned top,unsigned rows,unsigned count,MoeFinish finish) {
    unsigned i=block()*8+tid()/32;
    if (i>=rows) return;
    float total=0;
    for (unsigned s=0;s<top;s++) {
        unsigned slot=i/d*top+s, e=unsigned(ids[slot]);
        if (e>=count) continue;
        float value=gguf_dot(type,bank+e*eb+(i%d)*rb,h+slot*ff,ff,tables);
        total+=value*(weights[slot]*(scale ? scale[e] : 1));
    }
    if (!(tid()%32)) finish_channel(y,i,d,total,finish);
}

KERNEL void gguf_down(const U8 *bank,const float *scale,unsigned type,U64 rb,U64 eb,
                      const U8 *tables,const int *ids,const float *weights,const float *h,float *y,
                      unsigned d,unsigned ff,unsigned top,unsigned rows,unsigned count,MoeFinish finish) {
    direct_down(bank,scale,type,rb,eb,tables,ids,weights,h,y,d,ff,top,rows,count,finish);
}

template<unsigned B>
DEVICE __attribute__((always_inline)) void q6k_tile(const U8 *w,const float *x,unsigned k,float (&acc)[B]) {
    unsigned lane=tid()%32;
    for (unsigned i=0;i<k;i+=256,w+=210) {
        float d=scale16(w+208);
        #pragma unroll
        for (unsigned g=0;g<8;g++) {
            unsigned low=(w[64*(g/4)+32*(g%2)+lane]>>(4*((g/2)%2)))&15;
            unsigned high=(w[128+32*(g/4)+lane]>>(2*(g%4)))&3;
            int q=int(low+(high<<4))-32;
            int scale=reinterpret_cast<const Byte *>(w+192)[2*g+lane/16];
            float weight=d*float(scale*q);
            #pragma unroll
            for (unsigned r=0;r<B;r++) acc[r]+=weight*x[r*k+i+32*g+lane];
        }
    }
}
// A warp owns one output column and B independent accumulators. Each
// packed weight is decoded once, keeping the scalar reduction order.
template<unsigned B>
DEVICE void gemm_tile(const U8 *w,const float *x,float *y,unsigned m,unsigned k,
                      unsigned type,const U8 *tables) {
    unsigned i=block()*8+tid()/32;
    if (i>=m) return;
    w+=(U64)i*(k/256)*(type==12 ? 144 : type==14 ? 210 : 110);
    float acc[B]={};
    if (type==12) q4k_tile(w,x,k,acc);
    else if (type==14) q6k_tile(w,x,k,acc);
    else iq3s_tile(w,x,k,tables,acc);
    #pragma unroll
    for (unsigned r=0;r<B;r++) {
        float v=warp_sum(acc[r]);
        if (!(tid()%32)) y[r*m+i]=v;
    }
}
DEVICE void project(const U8 *w,const float *x,float *y,unsigned m,unsigned k,
                    unsigned rows,unsigned type,const U8 *tables) {
    if (rows==2*m) return gemm_tile<2>(w,x,y,m,k,type,tables);
    if (rows==3*m) return gemm_tile<3>(w,x,y,m,k,type,tables);
    if (rows==4*m) return gemm_tile<4>(w,x,y,m,k,type,tables);
    unsigned i=block()*8+tid()/32;
    if (i>=rows) return;
    w+=(U64)(i%m)*(k/256)*(type==12 ? 144 : type==14 ? 210 : 110);
    x+=(i/m)*k;
    float acc[1]={};
    if (type==12) q4k_tile(w,x,k,acc);
    else if (type==14) q6k_tile(w,x,k,acc);
    else iq3s_tile(w,x,k,tables,acc);
    float result=warp_sum(acc[0]);
    if (!(tid()%32)) y[i]=result;
}
KERNEL void gguf_q4k(const U8 *w,const float *x,float *y,unsigned m,unsigned k,unsigned rows) {
    project(w,x,y,m,k,rows,12,nullptr);
}
KERNEL void gguf_projection(const U8 *w,const float *x,float *y,unsigned m,unsigned k,
                            unsigned rows,unsigned type,const U8 *tables) {
    project(w,x,y,m,k,rows,type,tables);
}

// Keep scalar and long-prefill projections outside the multi-row kernel.
// Their one accumulator should not inherit the larger tile register budget.
KERNEL void gguf_single(const U8 *w,const float *x,float *y,unsigned m,unsigned k,
                        unsigned rows,unsigned type,const U8 *tables) {
    unsigned i=block()*8+tid()/32;
    if (i>=rows) return;
    w+=(U64)(i%m)*(k/256)*(type==14 ? 210 : 110);
    x+=(i/m)*k;
    float acc[1]={};
    if (type==14) q6k_tile(w,x,k,acc);
    else iq3s_tile(w,x,k,tables,acc);
    float v=warp_sum(acc[0]);
    if (!(tid()%32)) y[i]=v;
}

// Up to 4 requests x 8 routes fit in one warp. A group leader owns all
// matching slots, even when their top-k ranks differ. Duplicate routes
// beyond the tile width fall back to independent work.
// One warp computes the masks once per layer. The last word selects
// direct down projection when fewer than a quarter of valid slots
// would reuse weights. This also keeps graph topology independent of IDs.
KERNEL void moe_plan(const int *ids,unsigned slots,unsigned count,unsigned *plan,unsigned force) {
    unsigned lane=tid(),bit=1u<<lane;
    unsigned e=lane<slots ? unsigned(ids[lane]) : ~0u;
    unsigned peers;
    asm volatile("match.any.sync.b32 %0, %1, 0xffffffff;" : "=r"(peers) : "r"(e));
    if (__builtin_popcount(peers)>4) peers=bit;
    unsigned mask=(peers&(bit-1)) ? 0 : peers;
    int valid=e<count, reuse=valid && !mask;
    for (int delta=16;delta;delta>>=1) {
        valid+=exchange(valid,delta);
        reuse+=exchange(reuse,delta);
    }
    bool grouped=force || (valid && reuse*4>=valid);
    plan[lane]=grouped ? mask : bit;
    if (!lane) plan[32]=grouped;
}

template<unsigned B,bool down>
DEVICE __attribute__((always_inline)) void group_tile(const U8 *w,const float *input,float *dst,const U8 *tables,
                       unsigned type,U64 rb,unsigned mask,unsigned col,unsigned d,
                       unsigned ff,unsigned top,float scale,float gc,float uc) {
    unsigned offsets[B], outputs[B];
    #pragma unroll
    for (unsigned r=0;r<B;r++) {
        unsigned slot=__builtin_ctz(mask);
        mask&=mask-1;
        offsets[r]=down ? slot*ff : slot/top*d;
        outputs[r]=slot*(down ? d : ff)+col;
    }
    float a[B]={}, u[B]={};
    if (down) {
        if (type==6) small_tile<true>(w,input,ff,a,offsets);
        else small_tile<false>(w,input,ff,a,offsets);
    } else {
        iq3s_tile(w,input,d,tables,a,offsets);
        iq3s_tile(w+ff*rb,input,d,tables,u,offsets);
    }
    #pragma unroll
    for (unsigned r=0;r<B;r++) {
        float v=warp_sum(a[r]);
        if (!down) v=activate(v*scale,warp_sum(u[r])*scale,gc,uc);
        if (!(tid()%32)) dst[outputs[r]]=v;
    }
}

template<bool down>
DEVICE __attribute__((always_inline)) void grouped_project(
        const U8 *bank,const float *scale,unsigned type,U64 rb,U64 eb,
        const U8 *tables,const int *ids,const float *x,float *dst,
        unsigned d,unsigned ff,unsigned top,unsigned slots,unsigned count,float gc,float uc,const unsigned *plan) {
    unsigned width=down ? d : ff;
    unsigned i=block()*8+tid()/32;
    if (i>=slots*width) return;
    unsigned slot=i/width, col=i%width;
    unsigned e=unsigned(ids[slot]);
    if (e>=count) {
        if (!(tid()%32)) dst[i]=0;
        return;
    }
    unsigned mask=plan[slot];
    if (!mask) return;
    const U8 *w=bank+e*eb+col*rb;
    float s=scale ? scale[e] : 1;
    #define TILE(B) group_tile<B,down>(w,x,dst,tables,type,rb,mask,col,d,ff,top,s,gc,uc)
    switch (__builtin_popcount(mask)) {
        case 1: TILE(1); break;
        case 2: TILE(2); break;
        case 3: TILE(3); break;
        default: TILE(4); break;
    }
    #undef TILE
}

// IQ3_S gate and up share the same activation tile. Each warp computes
// 8 gate rows and the corresponding 8 up rows for up to four routes.
// Keep the per-32 scale outside MMA so codebook integers stay exact.
DEVICE unsigned half_pair(float lo,float hi) {
    unsigned v;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(hi), "f"(lo));
    return v;
}
// Four unused MMA columns carry the rounding residual. Scaling by a
// power of two before packing keeps small corrections above FP16 underflow.
DEVICE unsigned activation_pair(const float *x,bool correction) {
    float a=x[0],b=x[1];
    if (correction) {
        a=(a-unpack16(pack16(a)))*1024;
        b=(b-unpack16(pack16(b)))*1024;
    }
    return half_pair(a,b);
}
DEVICE unsigned iq3_pair(const U8 *p,const unsigned *grid,unsigned g,unsigned k) {
    unsigned j=k/4;
    unsigned idx=p[2+g*8+j] | (((p[66+g]>>j)&1)<<8);
    unsigned code=grid[idx]>>(8*(k%4));
    unsigned signs=p[74+g*4+k/8]>>(k%8);
    float a=float(code&255), b=float((code>>8)&255);
    return half_pair(signs&1 ? -a : a,signs&2 ? -b : b);
}
DEVICE float iq3_scale(const U8 *p,unsigned g) {
    return scale16(p)*(1+2*((p[106+g/2]>>(4*(g%2)))&15));
}

KERNEL void tensor_gu(const U8 *bank,const float *scale,unsigned type,U64 rb,U64 eb,
                      const U8 *tables,const int *ids,const float *x,float *dst,
                      unsigned d,unsigned ff,unsigned top,unsigned rows,unsigned count,float gc,float uc,const unsigned *plan) {
    // A disjoint batch cannot amortize MMA. Reuse the FP32 single-route
    // tile on the original warp grid, without reading the plan on CPU.
    if (!plan[32]) {
        unsigned i=block()*8+tid()/32;
        if (i>=rows) return;
        unsigned slot=i/ff,e=unsigned(ids[slot]);
        if (e>=count) {
            if (!(tid()%32)) dst[i]=0;
            return;
        }
        group_tile<1,false>(bank+e*eb+i%ff*rb,x,dst,tables,type,rb,1u<<slot,
                           i%ff,d,ff,top,scale ? scale[e] : 1,gc,uc);
        return;
    }
    unsigned tile=(block()*8+tid()/32)*8;
    if (tile>=rows) return;
    unsigned slot=tile/ff,mask=plan[slot], e=unsigned(ids[slot]);
    if (!mask) return;
    unsigned lane=tid()%32,r=lane/4,t=lane%4;
    if (e>=count) {
        if (lane<8) dst[tile+lane]=0;
        return;
    }
    // Warp-uniform route mask. Unused B columns are zero padded.
    unsigned n=__builtin_popcount(mask);
    unsigned m1=mask&(mask-1),m2=m1&(m1-1),m3=m2&(m2-1);
    unsigned col_id=r%4;
    unsigned pick=col_id==0 ? mask : col_id==1 ? m1 : col_id==2 ? m2 : m3;
    unsigned route=__builtin_ctz(pick ? pick : 1u);
    const unsigned *grid=reinterpret_cast<const unsigned *>(tables+19584);
    unsigned channel=tile%ff+r;
    const U8 *gate=bank+e*eb+channel*rb, *up=gate+ff*rb;
    const float *input=x+(route/top)*d;
    float a=0,b=0,c=0,f=0;
    for (unsigned col=0;col<d;col+=32) {
        unsigned g=(col/32)%8;
        const U8 *p=gate+col/256*110,*q=up+col/256*110;
        float v0=0,v1=0,v2=0,v3=0;
        #pragma unroll
        for (unsigned j=0;j<32;j+=16) {
            unsigned k=j+2*t;
            unsigned a0=iq3_pair(p,grid,g,k),a1=iq3_pair(q,grid,g,k);
            unsigned a2=iq3_pair(p,grid,g,k+8),a3=iq3_pair(q,grid,g,k+8);
            const float *z=input+col+k;
            unsigned b0=col_id<n ? activation_pair(z,r>=4) : 0;
            unsigned b1=col_id<n ? activation_pair(z+8,r>=4) : 0;
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(v0),"+f"(v1),"+f"(v2),"+f"(v3)
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
        float gs=iq3_scale(p,g),us=iq3_scale(q,g);
        a+=gs*v0; b+=gs*v1; c+=us*v2; f+=us*v3;
    }
    // XOR 2 pairs columns 0..3 with 4..7 in the MMA accumulator.
    a+=exchange(a,2)*(1.f/1024); b+=exchange(b,2)*(1.f/1024);
    c+=exchange(c,2)*(1.f/1024); f+=exchange(f,2)*(1.f/1024);
    float s=scale ? scale[e] : 1;
    if (2*t<n) dst[__builtin_ctz(t ? m2 : mask)*ff+channel]=activate(a*s,c*s,gc,uc);
    if (2*t+1<n) dst[__builtin_ctz(t ? m3 : m1)*ff+channel]=activate(b*s,f*s,gc,uc);
}

KERNEL void grouped_gu(const U8 *bank,const float *scale,unsigned type,U64 rb,U64 eb,
                       const U8 *tables,const int *ids,const float *x,float *dst,
                       unsigned d,unsigned ff,unsigned top,unsigned rows,unsigned count,float gc,float uc,const unsigned *plan) {
    grouped_project<false>(bank,scale,type,rb,eb,tables,ids,x,dst,d,ff,top,rows/ff,count,gc,uc,plan);
}
KERNEL void grouped_down(const U8 *bank,unsigned type,U64 rb,U64 eb,
                         const int *ids,const float *h,float *dst,unsigned d,
                         unsigned ff,unsigned top,unsigned slots,unsigned count,
                         const unsigned *plan,const float *weights,const float *scale,float *out,MoeFinish finish) {
    if (!plan[32]) {
        direct_down(bank,scale,type,rb,eb,nullptr,ids,weights,h,out,d,ff,top,slots/top*d,count,finish);
        return;
    }
    grouped_project<true>(bank,nullptr,type,rb,eb,nullptr,ids,h,dst,d,ff,top,slots,count,0,0,plan);
}

// Preserve scalar accumulation order without atomics or a host readback.
KERNEL void grouped_reduce(const float *partials,const int *ids,const float *weights,
                           const float *scale,float *out,unsigned d,unsigned top,unsigned rows,unsigned count,const unsigned *plan,MoeFinish finish) {
    if (!plan[32]) return;
    unsigned i=block()*256+tid();
    if (i>=rows) return;
    float total=0;
    for (unsigned s=0;s<top;s++) {
        unsigned slot=i/d*top+s,e=unsigned(ids[slot]);
        if (e<count) total+=partials[slot*d+i%d]*(weights[slot]*(scale ? scale[e] : 1));
    }
    finish_channel(out,i,d,total,finish);
}
