// Inkling 2 Mini recurrent block. One CTA handles a complete 2304-channel row.
DEVICE void sync_block() { asm volatile("bar.sync 0;" ::: "memory"); }
DEVICE float block_sum(float value, float *tmp) {
    value=warp_sum(value);
    if (!(tid()%32)) tmp[tid()/32]=value;
    sync_block();
    float sum=warp_sum(tid()%32<8 ? tmp[tid()%32] : 0);
    sync_block();
    return sum;
}
struct StateOffsets { unsigned index[8]; };
KERNEL void state_mix(const float *pool, const float *queries, float *out,
                      unsigned n, unsigned nq, StateOffsets offsets, float eps,
                      const float *w0,const float *w1,const float *w2,unsigned stride) {
    __attribute__((shared)) float score[8], inv[8], temp[8];
    unsigned lane=tid()%32, warp=tid()/32, row=block()/nq, q=block()%nq;
    const unsigned d=2304;
    pool+=row*d;
    if (warp<n) {
        const float *x=pool+offsets.index[warp];
        float ss=0,dot=0;
        for (unsigned j=lane;j<d;j+=32) {
            float v=x[j];
            ss+=v*v;
            dot+=v*queries[q*d+j];
        }
        float gain=1/root(warp_sum(ss)/d+eps);
        dot=warp_sum(dot);
        if (!lane) { inv[warp]=gain; score[warp]=dot*gain/48; }
    }
    sync_block();
    if (!tid()) {
        float peak=score[0],sum=0;
        for (unsigned i=1;i<n;i++) peak=larger(peak,score[i]);
        for (unsigned i=0;i<n;i++) { score[i]=exponential(score[i]-peak); sum+=score[i]; }
        for (unsigned i=0;i<n;i++) score[i]*=inv[i]/sum;
    }
    sync_block();
    float vals[9]={}, ss=0;
    for (unsigned s=0;s<n;s++) {
        const float *x=pool+offsets.index[s];
        #pragma unroll
        for (int j=0;j<9;j++) vals[j]+=x[tid()+256*j]*score[s];
    }
    const float *w=q==0 ? w0 : q==1 ? w1 : w2;
    out+=w0 ? q*stride+row*d : block()*d;
    float gain=1;
    if (w0) {
        for (int j=0;j<9;j++) ss+=vals[j]*vals[j];
        gain=1/root(block_sum(ss,temp)/d+eps);
    }
    for (int j=0;j<9;j++) {
        unsigned c=tid()+256*j;
        out[c]=vals[j]*gain*(w0?w[c]:1);
    }
}

DEVICE float bf_value(unsigned short v) {
    float x;
    asm("mov.b32 %0, %1;" : "=f"(x) : "r"(unsigned(v)<<16));
    return x;
}
DEVICE float fast_tanh(float x) {
    float v;
    asm("tanh.approx.f32 %0, %1;" : "=f"(v) : "f"(x));
    return v;
}
// Parallelize the 64 output rows even for a single input token.
// Factoring each RMS outside its dot product avoids a 4608-float temporary.
KERNEL void controller_down(const float *dest,unsigned ds,const float *msg,unsigned ms,
                            const Half *down,float *hidden) {
    __attribute__((shared)) float temp[8];
    unsigned r=block()/64;
    dest+=r*ds; msg+=r*ms; down+=(block()%64)*4608;
    float sa=0,sb=0,a=0,b=0;
    for (unsigned i=tid();i<2304;i+=256) {
        float u=dest[i], v=msg[i];
        sa+=u*u; sb+=v*v;
        a+=u*bf_value(down[i]);
        b+=v*bf_value(down[i+2304]);
    }
    float ia=1/root(block_sum(sa,temp)/2304+1e-6f);
    float ib=1/root(block_sum(sb,temp)/2304+1e-6f);
    float sum=block_sum(a*ia+b*ib,temp);
    if (!tid()) hidden[block()]=sum;
}
KERNEL void controller_blend(const float *dest,unsigned ds,const float *msg,unsigned ms,
                             const Half *gain,const Half *forget,const float *hidden,
                             float *out,unsigned os) {
    unsigned i=block()*8+tid()/32, r=i/2304, c=i%2304;
    float g=0,f=0;
    for (unsigned j=tid()%32;j<64;j+=32) {
        float h=hidden[r*64+j];
        g+=h*bf_value(gain[c*64+j]);
        f+=h*bf_value(forget[c*64+j]);
    }
    float ga=fast_tanh(warp_sum(g)), fa=fast_tanh(warp_sum(f));
    if (!(tid()%32)) out[r*os+c]=(1-fa)*dest[r*ds+c]+ga*msg[r*ms+c];
}
KERNEL void controller_norm(float *out,unsigned os,const float *norm,float eps) {
    __attribute__((shared)) float temp[8];
    out+=block()*os;
    float inv=row_scale(out,2304,eps,temp);
    for (unsigned j=tid();j<2304;j+=256) out[j]=out[j]*inv*norm[j];
}

KERNEL void post_conv(const float *x,const float *taps,float *ring,const float *res,float *out,
                      unsigned d,unsigned pos,unsigned b,DecodeRows rows) {
    unsigned c=block()*256+tid();
    if (rows.n) {
        unsigned blocks=(d+255)/256, i=block()/blocks;
        c=(block()%blocks)*256+tid();
        ring=(float*)history_addr(rows,0,i);
        pos=rows.live->pos[i];
        x+=i*d;
        out+=i*d;
        if (res) res+=i*d;
        b=1;
    }
    if (c>=d) return;
    float a=pos ? ring[((pos-1)&15)*d+c] : 0;
    float z=pos>1 ? ring[((pos-2)&15)*d+c] : 0;
    float t=pos>2 ? ring[((pos-3)&15)*d+c] : 0;
    taps+=c*4;
    for (unsigned r=0;r<b;r++) {
        unsigned i=r*d+c;
        float v=x[i];
        float conv=t*taps[0]+z*taps[1]+a*taps[2]+v*taps[3];
        out[i]=(conv+v)*0.4472135955f+(res?res[i]:0);
        ring[((pos+r)&15)*d+c]=v;
        t=z; z=a; a=v;
    }
}

// Stable, lowest-index greedy selection. Apply softcap before tie-breaking, including saturated FP32 values.
// Report non-finite rows explicitly instead of sampling garbage.
CUDA_ENTRY void greedy(const float *logits,unsigned n,unsigned *ids,float cap) {
    __attribute__((shared)) float best[256];
    __attribute__((shared)) unsigned index[256];
    float v=-__builtin_inff();
    unsigned id=0xffffffffu;
    for (unsigned i=tid();i<n;i+=256) {
        float x=logits[block()*n+i];
        if (!__builtin_isfinite(x)) { v=__builtin_inff(); id=0xffffffffu; break; }
        if (cap>0) x=cap*fast_tanh(x/cap);
        if (x>v) { v=x; id=i; }
    }
    best[tid()]=v; index[tid()]=id;
    for (unsigned step=128;step;step>>=1) {
        sync_block();
        unsigned j=tid()+step;
        if (tid()<step && (best[j]>v || (best[j]==v && index[j]<id))) {
            v=best[j]; id=index[j]; best[tid()]=v; index[tid()]=id;
        }
    }
    if (!tid()) ids[block()]=id;
}
