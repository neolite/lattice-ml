DEVICE U64 history_addr(const DecodeRows &rows,unsigned field,unsigned i) {
    return rows.live->base[rows.index[field]][i]+rows.offset[field];
}
// Inkling uses relative logits and an attention sink. Only the DSpark
// drafter rotates Q/K. Both layouts have 24 query heads and 8 KV heads.
typedef unsigned short Half;
DEVICE Half pack16(float x) {
    Half v;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(v) : "f"(x));
    return v;
}
DEVICE float unpack16(Half x) {
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(x));
    return v;
}
DEVICE float root(float x) {
    float v;
    asm("sqrt.rn.f32 %0, %1;" : "=f"(v) : "f"(x));
    return v;
}
DEVICE float exponential(float x) {
    float v;
    asm("ex2.approx.f32 %0, %1;" : "=f"(v) : "f"(1.44269504089f*x));
    return v;
}
DEVICE float larger(float x, float y) { return x > y ? x : y; }
DEVICE float warp_max(float x) {
    for (int i=16; i; i>>=1) x = larger(x, exchange(x,i));
    return x;
}
DEVICE float clip_norm(float ss, float cap) {
    float scale = cap / (root(ss) + 1e-6f);
    return scale < 1 ? scale : 1;
}

// One warp per (batch row, query head).
KERNEL void ink_queries(const float *q, const float *r, const float *qs, const float *rs,
                        float *qo, float *ro, unsigned pos, float qc, float rc,
                        float floor, float alpha, DecodeRows rows) {
    unsigned i = block()*8 + tid()/32, h = i%24, lane = tid()%32;
    float tau = 1;
    if (alpha != 0) {
        float lg;
        float v = larger(float((rows.n ? rows.live->pos[i/24] : pos+i/24)+1)/floor,1);
        asm("lg2.approx.f32 %0, %1;" : "=f"(lg) : "f"(v));
        tau += alpha*0.69314718056f*lg;
    }
    float a[4], ss = 0;
    for (unsigned j=0; j<4; ++j) {
        unsigned t = lane+32*j;
        a[j] = q[i*128+t]*qs[h*128+t];
        ss += a[j]*a[j];
    }
    float gain = clip_norm(warp_sum(ss),qc)*tau;
    for (unsigned j=0; j<4; ++j) qo[i*128+lane+32*j] = a[j]*gain;
    float v = lane < 16 ? r[i*16+lane]*rs[h*16+lane] : 0;
    float rg = clip_norm(warp_sum(v*v),rc)*tau;
    if (lane < 16) ro[i*16+lane] = v*rg;
}

// Each warp owns one head across the entire chunk, so ring updates are
// ordered even across wraparound. One FP16 scale per head and position.
KERNEL void ink_kv(const float *yk, const float *yv, const float *kt, const float *vt,
                   const float *kd, const float *vd, float *kr, float *vr,
                   Byte *kc, Byte *vc, Half *ks, Half *vs, unsigned pos, unsigned cap,
                   unsigned batch, float qc, float eps, DecodeRows rows) {
    bool value = block()%16 >= 8;
    unsigned h = block()%8, lane = tid();
    const float *input = value ? yv : yk, *tap = value ? vt : kt, *dt = value ? vd : kd;
    float *ring = value ? vr : kr;
    Byte *cache = value ? vc : kc;
    Half *scales = value ? vs : ks;
    if (rows.n) {
        unsigned i=block()/16;
        pos=rows.live->pos[i];
        input+=i*1024;
        if (dt) dt+=i*32;
        ring=(float*)history_addr(rows,4+value,i);
        cache=(Byte*)history_addr(rows,value,i);
        scales=(Half*)history_addr(rows,2+value,i);
        batch=1;
    }
    float hist[4][3];
    #pragma unroll
    for (unsigned j=0; j<4; ++j) {
        unsigned c = h*128+lane+j*32;
        for (unsigned l=0; l<3; ++l)
            hist[j][l] = pos>l ? ring[((pos-1-l)&15)*1024+c] : 0;
    }
    for (unsigned b=0; b<batch; ++b) {
        unsigned p = pos+b;
        U64 index = (U64)(p%cap)*8+h;
        float a[4], ss=0, peak=0;
        #pragma unroll
        for (unsigned j=0; j<4; ++j) {
            unsigned c = h*128+lane+j*32;
            float x = input[b*1024+c], sum = 0;
            #pragma unroll
            for (int lag=3; lag>=0; --lag) {
                float t = tap[c*4+3-lag] + (dt ? dt[b*32+h*4+lag] : 0);
                sum += t*(lag ? hist[j][lag-1] : x);
            }
            a[j] = (sum+x)*(dt ? 1.f/3 : 0.4472135955f);
            ss += a[j]*a[j];
            hist[j][2]=hist[j][1]; hist[j][1]=hist[j][0]; hist[j][0]=x;
            ring[(p&15)*1024+c]=x;
        }
        ss = warp_sum(ss);
        float gain = value ? 1/root(ss/128+eps) : clip_norm(ss,qc);
        for (int j=0;j<4;j++) {
            a[j] *= gain;
            peak = larger(peak,larger(a[j],-a[j]));
        }
        if (!scales) {
            for (int j=0;j<4;j++)
                ((Half*)cache)[index*128+lane+j*32]=pack16(a[j]);
            continue;
        }
        peak = warp_max(peak);
        if (!lane) scales[index] = pack16(peak>0 ? peak/127 : 1);
        float factor = peak>0 ? 127/peak : 0;
        for (int j=0;j<4;j++) {
            int q;
            asm("cvt.rni.s32.f32 %0, %1;" : "=r"(q) : "f"(a[j]*factor));
            cache[index*128+lane+j*32] = Byte(q>127 ? 127 : q< -127 ? -127 : q);
        }
    }
}

struct Frequencies { double v[64]; };
KERNEL void draft_rope(const float *x, const float *v, const float *gain, float *out,
                       Half *kc, Half *vc, unsigned nh, unsigned pos, unsigned cap,
                       float eps, Frequencies freq) {
    unsigned i=block(), lane=tid(), p=pos+i/nh;
    float a[4], ss=0;
    for (unsigned j=0;j<4;j++) {
        a[j]=x[i*128+lane+32*j];
        ss+=a[j]*a[j];
    }
    float inv=1/root(warp_sum(ss)/128+eps);
    for (unsigned j=0;j<2;j++) {
        unsigned t=lane+32*j;
        double theta=double(p)*freq.v[t];
        // Reduce in double before the hardware sin/cos for long contexts.
        float angle=float(theta-double(unsigned(theta*0.15915494309189535+0.5))*6.283185307179586);
        float s,c;
        asm("sin.approx.f32 %0, %1;" : "=f"(s) : "f"(angle));
        asm("cos.approx.f32 %0, %1;" : "=f"(c) : "f"(angle));
        float u=a[j]*inv*gain[t], w=a[j+2]*inv*gain[t+64];
        float lo=u*c-w*s, hi=w*c+u*s;
        if (kc) {
            U64 dst=((U64)(p%cap)*nh+i%nh)*128+t;
            kc[dst]=pack16(lo); kc[dst+64]=pack16(hi);
            vc[dst]=pack16(v[i*128+t]); vc[dst+64]=pack16(v[i*128+t+64]);
        } else {
            out[i*128+t]=lo; out[i*128+t+64]=hi;
        }
    }
}

// One block per (row, query head). Sixteen online softmax partitions (512 threads),
// combined with a common maximum, without a context-sized score buffer.
KERNEL void ink_attention(const float *q, const float *r, const float *sink,
                          const float *gate, const float *table, const Byte *kc, const Byte *vc,
                          const Half *ks, const Half *vs, float *out, unsigned pos,
                          unsigned cap, unsigned window, const float *bk, const float *bv,
                          unsigned batch, DecodeRows rows) {
    __attribute__((shared)) float mx[16], den[16], part[16][128];
    unsigned i=block(), lane=tid()%32, warp=tid()/32, p=pos+i/24, head=(i%24)/3;
    if (rows.n) {
        unsigned row=i/24;
        p=rows.live->pos[row];
        kc=(const Byte*)history_addr(rows,0,row);
        vc=(const Byte*)history_addr(rows,1,row);
        ks=(const Half*)history_addr(rows,2,row);
        vs=(const Half*)history_addr(rows,3,row);
    }
    unsigned lo=window && p+1>window ? p+1-window : 0;
    bool draft=bk!=nullptr;
    unsigned past=draft ? (pos>lo ? pos-lo : 0) : p+1-lo;
    unsigned length=past+(draft ? batch : 0);
    float m=-__builtin_inff(), l=0, acc[4]={}, query[4];
    if (!draft && warp==0) { m=sink[i]; l=1; }
    for (unsigned j=0;j<4;j++) query[j]=q[i*128+lane+32*j];
    float rel=(!draft && lane<16) ? r[i*16+lane] : 0;
    unsigned cell=(unsigned)(((U64)lo+warp)%cap);
    unsigned step=cap>=16 ? 16 : 16%cap;
    for (U64 n=warp;n<length;n+=16) {
        bool local=n>=past;
        U64 index=(local ? n-past : cell)*8+head;
        cell=cell>=cap-step ? cell-(cap-step) : cell+step;
        float k_sc = (!local && ks) ? unpack16(ks[index]) : 1.0f;
        float dot=0;
        U64 base_off = index*128 + lane;
        #pragma unroll
        for (unsigned j=0;j<4;j++) {
            U64 off=base_off+32*j;
            float key=local ? bk[off] : (!ks ? unpack16(((const Half*)kc)[off]) : float(kc[off])*k_sc);
            dot += query[j]*key;
        }
        float score=warp_sum(dot)*0.0883883476483f;
        if (!draft) {
            unsigned dist=p-lo-unsigned(n);
            if (dist<1024) score+=warp_sum(lane<16 ? rel*table[lane*1024+dist] : 0);
        }
        float next=larger(m,score), corr=exponential(m-next), weight=exponential(score-next);
        l=l*corr+weight;
        float v_sc = (!local && vs) ? unpack16(vs[index]) : 1.0f;
        float vw = weight * v_sc;
        #pragma unroll
        for (unsigned j=0;j<4;j++) {
            U64 off=base_off+32*j;
            float val=local ? bk ? bv[off] : 0.0f : (!ks ? unpack16(((const Half*)vc)[off]) : float(vc[off]));
            acc[j]=acc[j]*corr + (local || !ks ? val*weight : val*vw);
        }
        m=next;
    }
    if (!lane) { mx[warp]=m; den[warp]=l; }
    for (unsigned j=0;j<4;j++) part[warp][lane+32*j]=acc[j];
    asm volatile("bar.sync 0;" ::: "memory");
    if (tid()>=128) return;
    float maximum=mx[0], num=0, total=0;
    #pragma unroll
    for (int j=1;j<16;j++) maximum=larger(maximum,mx[j]);
    #pragma unroll
    for (int j=0;j<16;j++) {
        float f=exponential(mx[j]-maximum);
        total+=den[j]*f;
        num+=part[j][tid()]*f;
    }
    unsigned dst=i*128+tid();
    out[dst]=(num/total)*(draft ? 1 : 1/(1+exponential(-gate[dst])));
}

// Split-K Decode Attention: 8 splits x 24 heads = 192 blocks for B=1 (fills all 132 SMs on H100!).
// Each split runs 8 warps (256 threads) -> 64 warps per query head in parallel.
KERNEL void ink_attention_splitk(const float *q, const float *r, const float *sink,
                                 const float *table, const Byte *kc, const Byte *vc,
                                 const Half *ks, const Half *vs, float *split_buf,
                                 unsigned pos, unsigned cap, unsigned window, DecodeRows rows) {
    __attribute__((shared)) float mx[8], den[8], part[8][128];
    unsigned blk=block(), sp=blk&7u, i=blk>>3u;
    unsigned lane=tid()&31u, warp=tid()>>5u;
    unsigned p=pos+i/24u, head=(i%24u)/3u;
    if (rows.n) {
        unsigned row=i/24u;
        p=rows.live->pos[row];
        kc=(const Byte*)history_addr(rows,0,row);
        vc=(const Byte*)history_addr(rows,1,row);
        ks=(const Half*)history_addr(rows,2,row);
        vs=(const Half*)history_addr(rows,3,row);
    }
    unsigned lo=window && p+1>window ? p+1-window : 0;
    unsigned length=p+1-lo;
    float m=-__builtin_inff(), l=0, acc[4]={}, query[4];
    if (sp==0 && warp==0) { m=sink[i]; l=1; }
    for (unsigned j=0;j<4;j++) query[j]=q[i*128+lane+32*j];
    float rel=(lane<16) ? r[i*16+lane] : 0;
    unsigned g_warp = sp*8u + warp;
    unsigned cell=(unsigned)(((U64)lo+g_warp)%cap);
    unsigned step=cap>=64u ? 64u : 64u%cap;
    for (U64 n=g_warp; n<length; n+=64u) {
        U64 index=(U64)cell*8u+head;
        cell=cell>=cap-step ? cell-(cap-step) : cell+step;
        float k_sc = ks ? unpack16(ks[index]) : 1.0f;
        float dot=0;
        U64 base_off = index*128u + lane;
        #pragma unroll
        for (unsigned j=0;j<4;j++) {
            U64 off=base_off+32u*j;
            float key = !ks ? unpack16(((const Half*)kc)[off]) : float(kc[off])*k_sc;
            dot += query[j]*key;
        }
        float score=warp_sum(dot)*0.0883883476483f;
        unsigned dist=p-lo-unsigned(n);
        if (dist<1024u) score+=warp_sum(lane<16 ? rel*table[lane*1024u+dist] : 0);
        float next=larger(m,score), corr=exponential(m-next), weight=exponential(score-next);
        l=l*corr+weight;
        float v_sc = vs ? unpack16(vs[index]) : 1.0f;
        float vw = weight * v_sc;
        #pragma unroll
        for (unsigned j=0;j<4;j++) {
            U64 off=base_off+32u*j;
            float val = !ks ? unpack16(((const Half*)vc)[off]) : float(vc[off]);
            acc[j]=acc[j]*corr + (!ks ? val*weight : val*vw);
        }
        m=next;
    }
    if (!lane) { mx[warp]=m; den[warp]=l; }
    for (unsigned j=0;j<4;j++) part[warp][lane+32*j]=acc[j];
    asm volatile("bar.sync 0;" ::: "memory");
    if (tid()>=128u) return;
    float maximum=mx[0], num=0, total=0;
    #pragma unroll
    for (int j=1;j<8;j++) maximum=larger(maximum,mx[j]);
    #pragma unroll
    for (int j=0;j<8;j++) {
        float f=(mx[j] > -1e30f) ? exponential(mx[j]-maximum) : 0.0f;
        total+=den[j]*f;
        num+=part[j][tid()]*f;
    }
    float *slot = split_buf + ((U64)i * 8u + sp) * 130u;
    if (tid()==0) { slot[0]=maximum; slot[1]=total; }
    slot[2+tid()] = num;
}

KERNEL void ink_attention_merge(const float *split_buf, const float *gate, float *out) {
    unsigned i=block(), t=tid();
    const float *base = split_buf + (U64)i * 8u * 130u;
    float maximum = base[0];
    #pragma unroll
    for (unsigned sp=1; sp<8; ++sp) maximum = larger(maximum, base[sp*130u]);
    float total = 0.0f, num = 0.0f;
    #pragma unroll
    for (unsigned sp=0; sp<8; ++sp) {
        float ms = base[sp*130u];
        float f = (ms > -1e30f) ? exponential(ms - maximum) : 0.0f;
        total += base[sp*130u + 1] * f;
        num   += base[sp*130u + 2 + t] * f;
    }
    unsigned dst = i*128u + t;
    out[dst] = (num / total) * (1.0f / (1.0f + exponential(-gate[dst])));
}
