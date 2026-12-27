// Included by runtime.c. Reject unknown types and partial blocks before
// computing any addresses. Row strides are exact, expert strides may be padded.
static size_t gguf_row(unsigned type, unsigned cols) {
    switch (type) {
        case 6:  return cols%32 ? 0 : cols/32*22;
        case 8:  return cols%32 ? 0 : cols/32*34;
        case 12: return cols%256 ? 0 : cols/256*144;
        case 20: return cols%32 ? 0 : cols/32*18;
        case 21: return cols%256 ? 0 : cols/256*110;
        default: return 0;
    }
}

void ink_cuda_cmd_gemv_q4_k_b(GEMV_ARGS, unsigned batch) {
    if (cmd->error) return;
    Device *d=cmd->d;
    REQUIRE(!cmd->committed && batch && batch<=MAX_BATCH && m && m<=1048576 &&
            k && k<=65536 && !(k%256 || xo%4 || yo%4) && y!=x && y!=w);
    size_t wb=m*gguf_row(12,k), xb=batch*k*4;
    unsigned rows=m*batch;
    REQUIRE(fits(d,w,0,wb) && fits(d,x,xo,xb) && fits(d,y,yo,rows*4));
    DevPtr in=x->gpu+xo, out=y->gpu+yo;
    void *args[]={&w->gpu,&in,&out,&m,&k,&rows};
    RUN(d->api.cuCtxSetCurrent(d->ctx));
    RUN(upload(d,w,0,wb));
    RUN(upload(d,x,xo,xb));
    RUN(start_timer(d));
    RUN(launch(d,d->gguf_q4k,((batch<=4 ? m : rows)+7)/8,args));
    RUN(stop_timer(d));
    RUN(publish(d,y,yo,rows*4));
}

static size_t expert_count(Device *d, Buffer *bank, unsigned type, unsigned cols,
                           unsigned rows, uint64_t rb, uint64_t eb) {
    if (!rb || rb!=gguf_row(type,cols) || eb%2 || eb<rb*rows || !fits(d,bank,0,rb*rows)) return 0;
    return 1+(bank->size-rb*rows)/eb;
}

void ink_cuda_cmd_moe_gguf_b(Command *cmd,
        Buffer *gu, Buffer *gs, unsigned gt, uint64_t gr, uint64_t ge,
        Buffer *dn, Buffer *ds, unsigned dt, uint64_t dr, uint64_t de,
        Buffer *iq, Buffer *ids, Buffer *weights, Buffer *x, size_t xo,
        Buffer *h, Buffer *y, size_t yo, unsigned width, unsigned ff,
        unsigned top, unsigned batch, float gc, float uc) {
    if (cmd->error) return;
    Device *d=cmd->d;
    REQUIRE(!cmd->committed && width && width<=65536 && ff && ff<=65536 &&
            batch && batch<=MAX_BATCH && top && top<=8 && !(xo%4 || yo%4) &&
            isfinite(gc) && isfinite(uc) && (gc<=0 || uc>0));
    size_t n=expert_count(d,gu,gt,width,2*ff,gr,ge);
    REQUIRE(n && n<=UINT32_MAX && n==expert_count(d,dn,dt,ff,width,dr,de));
    unsigned count=(unsigned)n, slots=top*batch, hidden=slots*ff, rows=batch*width;
    size_t table_bytes=(gt==21 || dt==21) ? 21632 : 0;
    REQUIRE(fits(d,iq,0,table_bytes) && fits(d,ids,0,slots*4) && fits(d,weights,0,slots*4) &&
            fits(d,x,xo,rows*4) && fits(d,h,0,hidden*4) && fits(d,y,yo,rows*4) &&
            (!gs || fits(d,gs,0,n*4)) && (!ds || fits(d,ds,0,n*4)) && h!=y);
    Buffer *inputs[]={gu,gs,dn,ds,iq,ids,weights,x};
    for (unsigned i=0;i<sizeof(inputs)/sizeof(*inputs);i++)
        REQUIRE(inputs[i]!=h && inputs[i]!=y);
    RUN(d->api.cuCtxSetCurrent(d->ctx));
    // The router may have just produced IDs on this stream. Never read a
    // pending mirror or stage an entire mutable expert bank in that case.
    if (ids->host && ids->written!=d->sequence) {
        const int32_t *index=ids->host;
        for (unsigned i=0;i<slots;i++) {
            if (index[i]<0) continue;
            REQUIRE((unsigned)index[i]<count);
            RUN(upload(d,gu,index[i]*ge,2*ff*gr));
            RUN(upload(d,dn,index[i]*de,width*dr));
        }
    } else {
        REQUIRE((!gu->host || gu->immutable) && (!dn->host || dn->immutable));
    }
    if (table_bytes) RUN(upload(d,iq,0,table_bytes));
    if (gs) RUN(upload(d,gs,0,n*4));
    if (ds) RUN(upload(d,ds,0,n*4));
    RUN(upload(d,ids,0,slots*4));
    RUN(upload(d,weights,0,slots*4));
    RUN(upload(d,x,xo,rows*4));
    DevPtr g=gs?gs->gpu:0, s=ds?ds->gpu:0, in=x->gpu+xo, out=y->gpu+yo;
    void *first[]={&gu->gpu,&g,&gt,&gr,&ge,&iq->gpu,&ids->gpu,&in,&h->gpu,
                   &width,&ff,&top,&hidden,&count,&gc,&uc,&d->scratch};
    MoeFinish finish=cmd->finish;
    if (cmd->finish_out) {
        REQUIRE(width==cmd->finish_width && batch==cmd->finish_batch);
        y=cmd->finish_out;
        yo=cmd->finish_offset;
        out=y->gpu+yo;
        cmd->finish_out=NULL;
        cmd->finish=(MoeFinish){0};
    }
    void *last[]={&dn->gpu,&s,&dt,&dr,&de,&iq->gpu,&ids->gpu,&weights->gpu,&h->gpu,
                  &out,&width,&ff,&top,&rows,&count,&finish};
    RUN(start_timer(d));
    // The resident engine reserves h for up to 128 prompt rows. Borrow
    // its unused tail for per-route down results only on device-only buffers.
    if (d->group_moe && batch>=2 && batch<=4 && gt==21 && (dt==6 || dt==20) &&
        !h->host && fits(d,h,hidden*4,(size_t)slots*width*4)) {
        // Router scores are dead once top-k IDs have been emitted.
        void *plan[]={&ids->gpu,&slots,&count,&d->scratch,&d->force_group};
        RUN(d->api.cuLaunchKernel(d->moe_plan,1,1,1,32,1,1,0,d->stream,plan,NULL));
        DevPtr partials=h->gpu+hidden*4;
        void *down[]={&dn->gpu,&dt,&dr,&de,&ids->gpu,&h->gpu,&partials,
                      &width,&ff,&top,&slots,&count,&d->scratch,&weights->gpu,&s,&out,&finish};
        void *reduce[]={&partials,&ids->gpu,&weights->gpu,&s,&out,&width,&top,&rows,&count,&d->scratch,&finish};
        if (d->tensor_moe && !(ff%8) && !(width%256))
            RUN(launch(d,d->tensor_gu,(hidden+7)/8,first));
        else
            RUN(launch(d,d->grouped_gu,(hidden+7)/8,first));
        RUN(launch(d,d->grouped_down,(slots*width+7)/8,down));
        RUN(launch(d,d->grouped_reduce,(rows+255)/256,reduce));
    } else {
        RUN(launch(d,d->gguf_gu,(hidden+7)/8,first));
        RUN(launch(d,d->gguf_down,(rows+7)/8,last));
    }
    RUN(stop_timer(d));
    RUN(publish(d,h,0,hidden*4));
    RUN(publish(d,y,yo,rows*4));
}

void ink_cuda_gguf_projection(GEMV_ARGS, unsigned batch, unsigned type, Buffer *iq) {
    if (cmd->error) return;
    Device *d=cmd->d;
    REQUIRE(!cmd->committed && batch && batch<=MAX_BATCH && m && m<=1048576 &&
            k && k<=65536 && !(k%256 || xo%4 || yo%4) && y!=x && y!=w && y!=iq &&
            (type==14 || (type==21 && fits(d,iq,0,21632))));
    size_t wb=(size_t)m*(k/256)*(type==14 ? 210 : 110), xb=batch*k*4;
    unsigned rows=m*batch;
    REQUIRE(fits(d,w,0,wb) && fits(d,x,xo,xb) && fits(d,y,yo,rows*4));
    DevPtr in=x->gpu+xo, out=y->gpu+yo, table=type==21 ? iq->gpu : 0;
    void *args[]={&w->gpu,&in,&out,&m,&k,&rows,&type,&table};
    RUN(d->api.cuCtxSetCurrent(d->ctx));
    if (type==21) RUN(upload(d,iq,0,21632));
    RUN(upload(d,w,0,wb));
    RUN(upload(d,x,xo,xb));
    RUN(start_timer(d));
    int tiled=batch>=2 && batch<=4;
    RUN(launch(d,tiled ? d->gguf_projection : d->gguf_single,((tiled ? m : rows)+7)/8,args));
    RUN(stop_timer(d));
    RUN(publish(d,y,yo,rows*4));
}

// Synchronous, load-time only. The caller reuses a bounded pageable
// staging area. Command submission never aliases that staging memory.
int ink_cuda_write_device(Buffer *b, size_t off, const void *src, size_t len) {
    if (!b || b->host || !src || !len || !fits(b->owner,b,off,len)) return -1;
    Device *d=b->owner;
    if (d->cmd.d || d->api.cuCtxSetCurrent(d->ctx)) return -1;
    return d->api.cuMemcpyHtoD_v2(b->gpu+off,src,len);
}
