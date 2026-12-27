// Only the resident, immutable decode walk is eligible. The engine owns one
// model per context and waits on every step. Never capture prompt chunks.
enum { RETRY_UNCAPTURED = -1002 };

static int graph_room(Device *d) {
    size_t room,total;
    return !d->api.cuMemGetInfo_v2(&room,&total) && room>=RESERVE+128*MIB;
}

int ink_cuda_graph_begin(Command *cmd) {
    Device *d=cmd->d;
    if (cmd->error || cmd->committed || !cmd->rows.n || d->graphs_disabled) return 0;
    unsigned i=cmd->rows.n-1;
    if (d->graphs[i]) {
        cmd->error=d->api.cuGraphLaunch(d->graphs[i],d->stream);
        if (!cmd->error) {
            d->readback=d->graph_readback[i];
            d->replays[i]++;
        }
        return 1;
    }
    if (!graph_room(d) || d->api.cuStreamBeginCapture_v2(d->stream,1)) {
        d->graphs_disabled=1;
        return 0;
    }
    cmd->capturing=1;
    return 0;
}

static void finish_capture(Command *cmd) {
    Device *d=cmd->d;
    Graph graph=NULL;
    unsigned i=cmd->rows.n-1;
    int rc=d->api.cuStreamEndCapture(d->stream,&graph);
    cmd->capturing=0;
    if (!cmd->error && !rc && graph)
        rc=d->api.cuGraphInstantiateWithFlags(&d->graphs[i],graph,0);
    if (graph) d->api.cuGraphDestroy(graph);
    if (cmd->error) return;
    if (rc || !d->graphs[i] || !graph_room(d)) {
        // No kernel has executed. Retrying after a launch is never safe.
        clear_graphs(d);
        d->graphs_disabled=1;
        cmd->error=RETRY_UNCAPTURED;
        return;
    }
    d->graph_readback[i]=d->readback;
    cmd->error=d->api.cuGraphLaunch(d->graphs[i],d->stream);
}

unsigned long long ink_cuda_graph_replays(Device *d,unsigned n) {
    return n>=1 && n<=4 ? d->replays[n-1] : 0;
}
