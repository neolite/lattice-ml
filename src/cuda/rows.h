// Only layer offsets and bank indices are captured in a graph. Slot order,
// device addresses and token positions change at every decode step.
typedef struct {
    unsigned pos[4];
    unsigned long long base[12][4];
} LiveRows;
typedef struct {
    unsigned n, index[6];
    unsigned long long offset[6];
    const LiveRows *live;
} DecodeRows;

// Only independent decode rows can update the post-FFN ring in parallel.
typedef struct {
    const float *taps;
    float *ring;
    const float *res;
    unsigned pos;
    DecodeRows rows;
} MoeFinish;
