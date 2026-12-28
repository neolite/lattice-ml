// Included by runtime.c. Cache and convolution history live on the GPU.
// Offsets select independent layer/visit slices in the engine allocations.
static int resident(Device *d, Buffer *b, size_t off, size_t len) {
    return fits(d,b,off,len) && !b->host;
}
static int valid_chunk(unsigned pos, unsigned cap, unsigned b) {
    return b && b <= MAX_BATCH && cap && pos <= UINT32_MAX-b;
}
#define CACHE_ARGS Buffer *k, size_t ko, Buffer *v, size_t vo, Buffer *ks, size_t kso, Buffer *vs, size_t vso
static int valid_cache(Device *d, CACHE_ARGS, size_t cap, int q8) {
    if (!q8) return !(ko%2 || vo%2) && resident(d,k,ko,cap*2048) && resident(d,v,vo,cap*2048);
    return !(kso%2 || vso%2) && resident(d,k,ko,cap*1024) && resident(d,v,vo,cap*1024) &&
           resident(d,ks,kso,cap*16) && resident(d,vs,vso,cap*16);
}
#define INPUT(buf,n) do { REQUIRE(fits(d,buf,0,(n)*4)); RUN(upload(d,buf,0,(n)*4)); } while (0)

static void prepare(int q8, Command *cmd, Buffer *q, Buffer *yk, Buffer *yv, Buffer *r,
        Buffer *kt, Buffer *vt, Buffer *kd, Buffer *vd, Buffer *qs, Buffer *rs,
        Buffer *kr, size_t kro, Buffer *vr, size_t vro, CACHE_ARGS, Buffer *qo, Buffer *ro,
        unsigned pos, unsigned cap, unsigned full, float qc, float rc, float floor, float alpha,
        float eps, unsigned b) {
    if (cmd->error) return;
    Device *d=cmd->d;
    REQUIRE(!cmd->committed && valid_chunk(pos,cap,b) && b<=cap && !(kro%4 || vro%4) &&
            resident(d,kr,kro,16*4096) && resident(d,vr,vro,16*4096) &&
            valid_cache(d,k,ko,v,vo,ks,kso,vs,vso,cap,q8) && fits(d,qo,0,b*3072*4) &&
            fits(d,ro,0,b*384*4) && eps>0 && isfinite(eps) && qc>0 && rc>0 &&
            (!full || (floor>0 && isfinite(alpha))));
    RUN(d->api.cuCtxSetCurrent(d->ctx));
    INPUT(q,b*3072); INPUT(r,b*384); INPUT(qs,3072); INPUT(rs,384);
    INPUT(yk,b*1024); INPUT(yv,b*1024); INPUT(kt,4096); INPUT(vt,4096);
    if (full) { INPUT(kd,b*32); INPUT(vd,b*32); } else alpha=0;
    DevPtr a=kr->gpu+kro, z=vr->gpu+vro, x=k->gpu+ko, y=v->gpu+vo, s=q8?ks->gpu+kso:0, t=q8?vs->gpu+vso:0;
    DevPtr dk=full ? kd->gpu : 0, dv=full ? vd->gpu : 0;
    REQUIRE(!cmd->rows.n || (q8 && b==cmd->rows.n));
    REQUIRE(map_history(cmd,0,k,ko) && map_history(cmd,1,v,vo) &&
            map_history(cmd,2,ks,kso) && map_history(cmd,3,vs,vso) &&
            map_history(cmd,4,kr,kro) && map_history(cmd,5,vr,vro));
    void *qa[]={&q->gpu,&r->gpu,&qs->gpu,&rs->gpu,&qo->gpu,&ro->gpu,&pos,&qc,&rc,&floor,&alpha,&cmd->rows};
    void *ka[]={&yk->gpu,&yv->gpu,&kt->gpu,&vt->gpu,&dk,&dv,&a,&z,&x,&y,&s,&t,&pos,&cap,&b,&qc,&eps,&cmd->rows};
    RUN(start_timer(d));
    RUN(launch(d,d->queries,3*b,qa));
    RUN(d->api.cuLaunchKernel(d->kv,cmd->rows.n ? 16*b : 16,1,1,32,1,1,0,d->stream,ka,NULL));
    RUN(stop_timer(d));
    RUN(publish(d,qo,0,b*3072*4));
    RUN(publish(d,ro,0,b*384*4));
}

void ink_cuda_cmd_attn_prepare_q8_b(Command *cmd, Buffer *q, Buffer *yk, Buffer *yv, Buffer *r,
        Buffer *kt, Buffer *vt, Buffer *kd, Buffer *vd, Buffer *qs, Buffer *rs,
        Buffer *kr, size_t kro, Buffer *vr, size_t vro, CACHE_ARGS, Buffer *qo, Buffer *ro,
        unsigned pos, unsigned cap, unsigned full, float qc, float rc, float floor, float alpha,
        float eps, unsigned b) {
    prepare(1,cmd,q,yk,yv,r,kt,vt,kd,vd,qs,rs,kr,kro,vr,vro,k,ko,v,vo,ks,kso,vs,vso,
            qo,ro,pos,cap,full,qc,rc,floor,alpha,eps,b);
}
void ink_cuda_cmd_attn_prepare_b(Command *cmd, Buffer *q, Buffer *yk, Buffer *yv, Buffer *r,
        Buffer *kt, Buffer *vt, Buffer *kd, Buffer *vd, Buffer *qs, Buffer *rs,
        Buffer *kr, size_t kro, Buffer *vr, size_t vro, Buffer *k, size_t ko, Buffer *v, size_t vo, Buffer *qo, Buffer *ro,
        unsigned pos, unsigned cap, unsigned full, float qc, float rc, float floor, float alpha,
        float eps, unsigned b) {
    prepare(0,cmd,q,yk,yv,r,kt,vt,kd,vd,qs,rs,kr,kro,vr,vro,k,ko,v,vo,NULL,0,NULL,0,
            qo,ro,pos,cap,full,qc,rc,floor,alpha,eps,b);
}

void ink_cuda_cmd_dspark_qk_rope(Command *cmd, Buffer *x, Buffer *v, Buffer *gain, Buffer *out,
        Buffer *kc, Buffer *vc, unsigned nh, unsigned b, unsigned pos, unsigned cap,
        unsigned write, float eps, float base) {
    if (cmd->error) return;
    Device *d=cmd->d;
    REQUIRE(!cmd->committed && valid_chunk(pos,cap,b) && (nh==8 || nh==24) &&
            eps>0 && isfinite(eps) && base>=1 && isfinite(base));
    size_t n=b*nh*128, bytes=(size_t)cap*2048;
    REQUIRE(write ? (nh==8 && b<=cap && resident(d,kc,0,bytes) && resident(d,vc,0,bytes)) : fits(d,out,0,n*4));
    RUN(d->api.cuCtxSetCurrent(d->ctx));
    INPUT(x,n); INPUT(gain,128);
    if (write) INPUT(v,n);
    if (d->base!=base) {
        for (int i=0;i<64;i++) d->freq[i]=pow(base,-i/64.0);
        d->base=base;
    }
    DevPtr val=write?v->gpu:0, dst=write?0:out->gpu, k=write?kc->gpu:0, w=write?vc->gpu:0;
    void *args[]={&x->gpu,&val,&gain->gpu,&dst,&k,&w,&nh,&pos,&cap,&eps,d->freq};
    RUN(start_timer(d));
    RUN(d->api.cuLaunchKernel(d->rope,b*nh,1,1,32,1,1,0,d->stream,args,NULL));
    RUN(stop_timer(d));
    if (!write) RUN(publish(d,out,0,n*4));
}

static void attention(Command *cmd, Buffer *q, Buffer *r, Buffer *sink, Buffer *gate, Buffer *table,
        CACHE_ARGS, Buffer *out, unsigned pos, unsigned cap, unsigned window, unsigned b,
        Buffer *bk, Buffer *bv, int draft, int q8) {
    if (cmd->error) return;
    Device *d=cmd->d;
    REQUIRE(!cmd->committed && valid_chunk(pos,cap,b) && fits(d,out,0,b*3072*4) && out!=q);
    unsigned lo=window && pos+1>window ? pos+1-window : 0;
    if (cmd->rows.n) {
        REQUIRE(!draft && q8 && b==cmd->rows.n);
        for (unsigned i=0;i<b;i++) REQUIRE(window ? window<=cap : cmd->live.pos[i]<cap);
        REQUIRE(map_history(cmd,0,k,ko) && map_history(cmd,1,v,vo) &&
                map_history(cmd,2,ks,kso) && map_history(cmd,3,vs,vso));
    } else REQUIRE(pos-lo+(draft?0:b)<=cap);
    RUN(d->api.cuCtxSetCurrent(d->ctx));
    INPUT(q,b*3072);
    DevPtr s=0,t=0,rel=0,bias=0,g=0,tab=0,key=0,val=0;
    if (draft) {
        REQUIRE(resident(d,k,0,(size_t)cap*2048) && resident(d,v,0,(size_t)cap*2048));
        INPUT(bk,b*1024); INPUT(bv,b*1024);
        key=bk->gpu; val=bv->gpu;
    } else {
        REQUIRE(valid_cache(d,k,ko,v,vo,ks,kso,vs,vso,cap,q8));
        INPUT(r,b*384); INPUT(sink,b*24); INPUT(gate,b*3072); INPUT(table,16*1024);
        rel=r->gpu; bias=sink->gpu; g=gate->gpu; tab=table->gpu;
        if (q8) { s=ks->gpu+kso; t=vs->gpu+vso; }
    }
    DevPtr x=k->gpu+ko,y=v->gpu+vo;
    RUN(start_timer(d));
    if (!draft && cmd->rows.n > 0 && b <= 4 && d->attn_split_buf) {
        void *sargs[]={&q->gpu,&rel,&bias,&tab,&x,&y,&s,&t,&d->attn_split_buf,&pos,&cap,&window,&cmd->rows};
        RUN(d->api.cuLaunchKernel(d->attn_split,b*24*8,1,1,256,1,1,0,d->stream,sargs,NULL));
        void *margs[]={&d->attn_split_buf,&g,&out->gpu};
        RUN(d->api.cuLaunchKernel(d->attn_merge,b*24,1,1,128,1,1,0,d->stream,margs,NULL));
    } else {
        void *args[]={&q->gpu,&rel,&bias,&g,&tab,&x,&y,&s,&t,&out->gpu,&pos,&cap,&window,&key,&val,&b,&cmd->rows};
        RUN(d->api.cuLaunchKernel(d->attention,b*24,1,1,512,1,1,0,d->stream,args,NULL));
    }
    RUN(stop_timer(d));
    RUN(publish(d,out,0,b*3072*4));
}
void ink_cuda_cmd_attn_decode_q8_b(Command *cmd, Buffer *q, Buffer *r, Buffer *sink, Buffer *gate,
        Buffer *table, CACHE_ARGS, Buffer *out, unsigned pos, unsigned cap, unsigned window, unsigned b) {
    attention(cmd,q,r,sink,gate,table,k,ko,v,vo,ks,kso,vs,vso,out,pos,cap,window,b,NULL,NULL,0,1);
}
void ink_cuda_cmd_attn_decode_b(Command *cmd, Buffer *q, Buffer *r, Buffer *sink, Buffer *gate,
        Buffer *table, Buffer *k, size_t ko, Buffer *v, size_t vo, Buffer *out, unsigned pos, unsigned cap, unsigned window, unsigned b) {
    attention(cmd,q,r,sink,gate,table,k,ko,v,vo,NULL,0,NULL,0,out,pos,cap,window,b,NULL,NULL,0,0);
}
void ink_cuda_cmd_dspark_attn(Command *cmd, Buffer *q, Buffer *bk, Buffer *bv, Buffer *k, Buffer *v,
        Buffer *out, unsigned pos, unsigned b, unsigned cap, unsigned window) {
    attention(cmd,q,NULL,NULL,NULL,NULL,k,0,v,0,NULL,0,NULL,0,out,pos,cap,window,b,bk,bv,1,0);
}
#undef INPUT
#undef CACHE_ARGS
