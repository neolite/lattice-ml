// State offsets and strides are measured in elements. Buffer offsets are bytes.
static void state_mix(Command *cmd, Buffer *pool, Buffer *q, Buffer *w0, Buffer *w1, Buffer *w2,
        Buffer *out,size_t off,unsigned stride,unsigned width,unsigned n,unsigned nq,
        float eps,const unsigned *offsets,unsigned b) {
    if (cmd->error) return;
    Device *d=cmd->d;
    REQUIRE(!cmd->committed && width==2304 && b && b<=MAX_BATCH && n && n<=8 && offsets &&
            nq && nq<=(w0?3u:4u) && eps>0 && isfinite(eps) && !(off%4) && out!=pool &&
            (!w0 || nq==1 || stride>=b*width));
    size_t bytes=(w0 ? (size_t)(nq-1)*stride+b*width : b*nq*width)*4;
    REQUIRE(fits(d,out,off,bytes) && fits(d,q,0,nq*width*4));
    RUN(d->api.cuCtxSetCurrent(d->ctx));
    unsigned idx[8]={0};
    for (unsigned i=0;i<n;i++) {
        idx[i]=offsets[i];
        size_t start=(size_t)idx[i]*4;
        REQUIRE(fits(d,pool,start,b*width*4));
        RUN(upload(d,pool,start,b*width*4));
    }
    RUN(upload(d,q,0,nq*width*4));
    Buffer *norms[]={w0,w1,w2};
    DevPtr norm[3]={0};
    if (w0) for (unsigned i=0;i<nq;i++) {
        REQUIRE(fits(d,norms[i],0,width*4));
        RUN(upload(d,norms[i],0,width*4));
        norm[i]=norms[i]->gpu;
    }
    DevPtr dst=out->gpu+off;
    void *args[]={&pool->gpu,&q->gpu,&dst,&n,&nq,idx,&eps,&norm[0],&norm[1],&norm[2],&stride};
    RUN(start_timer(d));
    RUN(launch(d,d->state_mix,b*nq,args));
    RUN(stop_timer(d));
    if (w0 && nq>1) {
        for (unsigned i=0;i<nq;i++) RUN(publish(d,out,off+(size_t)i*stride*4,b*width*4));
    } else RUN(publish(d,out,off,bytes));
}
void ink_cuda_cmd_attnres_mix_b(Command *cmd, Buffer *pool,Buffer *q,Buffer *out,size_t off,
        unsigned width,unsigned n,unsigned nq,float eps,const unsigned *idx,unsigned b) {
    state_mix(cmd,pool,q,NULL,NULL,NULL,out,off,0,width,n,nq,eps,idx,b);
}
void ink_cuda_cmd_attnres_mix_rmsnorm_b(Command *cmd,Buffer *pool,Buffer *q,Buffer *w0,Buffer *w1,
        Buffer *w2,Buffer *out,size_t off,unsigned stride,unsigned width,unsigned n,unsigned nq,
        float eps,const unsigned *idx,unsigned b) {
    if (cmd->error) return;
    REQUIRE(w0);
    state_mix(cmd,pool,q,w0,w1,w2,out,off,stride,width,n,nq,eps,idx,b);
}
void ink_cuda_cmd_attnres_mix_dual_b(Command *cmd,Buffer *pool,Buffer *qa,Buffer *qb,
        Buffer *a,size_t ao,Buffer *z,size_t zo,unsigned width,unsigned na,unsigned nqa,
        const unsigned *ia,unsigned nz,unsigned nqz,const unsigned *iz,float eps,unsigned b) {
    ink_cuda_cmd_attnres_mix_b(cmd,pool,qa,a,ao,width,na,nqa,eps,ia,b);
    ink_cuda_cmd_attnres_mix_b(cmd,pool,qb,z,zo,width,nz,nqz,eps,iz,b);
}

void ink_cuda_cmd_ctrl_fused_b(Command *cmd,Buffer *dest,size_t xo,unsigned ds,Buffer *msg,size_t mo,
        unsigned ms,Buffer *down,Buffer *gain,Buffer *forget,Buffer *norm,Buffer *scratch,
        Buffer *out,size_t oo,unsigned os,unsigned width,float eps,unsigned b) {
    (void)scratch; // reuse the stream-local router workspace for batch x 64
    if (cmd->error) return;
    Device *d=cmd->d;
    REQUIRE(!cmd->committed && width==2304 && b && b<=MAX_BATCH && eps>0 && isfinite(eps) &&
            ds>=width && ms>=width && os>=width && !(xo%4 || mo%4 || oo%4));
    size_t xb=((size_t)(b-1)*ds+width)*4, mb=((size_t)(b-1)*ms+width)*4;
    size_t ob=((size_t)(b-1)*os+width)*4;
    REQUIRE(fits(d,dest,xo,xb) && fits(d,msg,mo,mb) && fits(d,out,oo,ob) &&
            fits(d,down,0,width*256) && fits(d,gain,0,width*128) &&
            fits(d,forget,0,width*128) && fits(d,norm,0,width*4));
    RUN(d->api.cuCtxSetCurrent(d->ctx));
    RUN(upload(d,dest,xo,xb));
    RUN(upload(d,msg,mo,mb));
    RUN(upload(d,down,0,width*256));
    RUN(upload(d,gain,0,width*128));
    RUN(upload(d,forget,0,width*128));
    RUN(upload(d,norm,0,width*4));
    DevPtr a=dest->gpu+xo,m=msg->gpu+mo,y=out->gpu+oo;
    void *first[]={&a,&ds,&m,&ms,&down->gpu,&d->scratch};
    void *blend[]={&a,&ds,&m,&ms,&gain->gpu,&forget->gpu,&d->scratch,&y,&os};
    void *last[]={&y,&os,&norm->gpu,&eps};
    RUN(start_timer(d));
    RUN(launch(d,d->controller_down,b*64,first));
    RUN(launch(d,d->controller_blend,b*width/8,blend));
    RUN(launch(d,d->controller_norm,b,last));
    RUN(stop_timer(d));
    if (os==width) RUN(publish(d,out,oo,ob));
    else for (unsigned r=0;r<b;r++) RUN(publish(d,out,oo+(size_t)r*os*4,width*4));
}
void ink_cuda_cmd_ctrl_fused_qkv_b(Command *cmd,Buffer *dest,size_t xo,unsigned ds,unsigned full,
        Buffer *msg,size_t mo,unsigned ms,Buffer *d0,Buffer *d1,Buffer *d2,Buffer *g0,Buffer *g1,Buffer *g2,
        Buffer *f0,Buffer *f1,Buffer *f2,Buffer *n0,Buffer *n1,Buffer *n2,Buffer *out,size_t oo,
        unsigned stride,unsigned os,unsigned width,float eps,unsigned b) {
    if (cmd->error) return;
    REQUIRE(width==2304 && b && b<=MAX_BATCH && ds>=(full?3:1)*width && ms>=3*width &&
            stride>=(size_t)(b-1)*os+width && xo<=SIZE_MAX-8*width && mo<=SIZE_MAX-8*width &&
            oo<=SIZE_MAX-8ull*stride);
    Buffer *down[]={d0,d1,d2}, *gain[]={g0,g1,g2}, *forget[]={f0,f1,f2}, *norm[]={n0,n1,n2};
    for (unsigned i=0;i<3;i++)
        ink_cuda_cmd_ctrl_fused_b(cmd,dest,xo+(full?i*width*4:0),ds,msg,mo+i*width*4,ms,
                down[i],gain[i],forget[i],norm[i],NULL,out,oo+(size_t)i*stride*4,os,width,eps,b);
}

void ink_cuda_cmd_post_conv_b(Command *cmd,Buffer *x,size_t xo,Buffer *taps,Buffer *ring,size_t ro,
        Buffer *res,size_t so,Buffer *out,size_t oo,unsigned width,unsigned pos,unsigned add,unsigned b) {
    if (cmd->error) return;
    Device *d=cmd->d;
    REQUIRE(!cmd->committed && width && width<=65536 && valid_chunk(pos,16,b) &&
            !(xo%4 || ro%4 || so%4 || oo%4) && resident(d,ring,ro,width*16*4));
    size_t bytes=b*width*4;
    REQUIRE(fits(d,x,xo,bytes) && fits(d,taps,0,width*16) && (!add || fits(d,res,so,bytes)) &&
            fits(d,out,oo,bytes));
    RUN(d->api.cuCtxSetCurrent(d->ctx));
    RUN(upload(d,x,xo,bytes));
    RUN(upload(d,taps,0,width*16));
    if (add) RUN(upload(d,res,so,bytes));
    DevPtr a=x->gpu+xo,r=ring->gpu+ro,s=add?res->gpu+so:0,o=out->gpu+oo;
    REQUIRE((!cmd->rows.n || b==cmd->rows.n) && map_history(cmd,0,ring,ro));
    void *args[]={&a,&taps->gpu,&r,&s,&o,&width,&pos,&b,&cmd->rows};
    RUN(start_timer(d));
    RUN(launch(d,d->post_conv,((width+255)/256)*(cmd->rows.n ? b : 1),args));
    RUN(stop_timer(d));
    RUN(publish(d,out,oo,bytes));
}

void ink_cuda_greedy(Command *cmd,Buffer *logits,unsigned n,Buffer *ids,unsigned b,float cap) {
    if (cmd->error) return;
    Device *d=cmd->d;
    REQUIRE(!cmd->committed && isfinite(cap) && cap>=0 && n && n<=1048576 && b && b<=MAX_BATCH && logits!=ids &&
            fits(d,logits,0,n*b*4) && fits(d,ids,0,b*4));
    RUN(d->api.cuCtxSetCurrent(d->ctx));
    RUN(upload(d,logits,0,n*b*4));
    void *args[]={&logits->gpu,&n,&ids->gpu,&cap};
    RUN(start_timer(d));
    RUN(launch(d,d->greedy,b,args));
    RUN(stop_timer(d));
    RUN(publish(d,ids,0,b*4));
}
