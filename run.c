/* Inference for Llama-2 Transformer model in pure C */

/*
 * 【笔记】本地学习注释，不属于上游代码。
 *   【笔记】= 确认过的理解；【纠正】= 讨论中改正过的说法，用"原来 | 实际"两栏表记录。
 *   例子里的数字都来自 stories15M.bin 的文件头（已核对）：
 *       dim 288, hidden_dim 768, n_layers 6, n_heads 6, n_kv_heads 6,
 *       vocab_size 32000, seq_len 256  =>  head_size 48, kv_dim 288
 *   加注释后行号和上游不同；STUDY_NOTES 和站点里写的 Lxxx 指上游 karpathy/llama2.c@350e04f。
 */

#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <time.h>
#include <math.h>
#include <string.h>
#include <fcntl.h>
#if defined _WIN32
    #include "win.h"
#else
    #include <unistd.h>
    #include <sys/mman.h>
#endif
// ----------------------------------------------------------------------------
// Transformer model

/*
 * 【纠正】
 *   +---------------------------------+------------------------------------------------+
 *   | 原来                            | 实际                                           |
 *   +---------------------------------+------------------------------------------------+
 *   | dim、kv_dim 都可以叫 hidden dim | 它们是特征维；hidden_dim 只指 FFN 中间层的宽度 |
 *   +---------------------------------+------------------------------------------------+
 * 【笔记】三个宽度（stories15M）：
 *   +------------+-----+----------------------------------------------------------------------------+
 *   | 名字       |  值 | 含义                                                                       |
 *   +------------+-----+----------------------------------------------------------------------------+
 *   | dim        | 288 | 特征维：每个 token 的向量长度（x、q 的长度）                               |
 *   | kv_dim     | 288 | k、v 的长度 = dim * n_kv_heads / n_heads；不在 Config 里，forward 开头现算 |
 *   | hidden_dim | 768 | FFN 中间层的宽度（hb、hb2 的长度）                                         |
 *   +------------+-----+----------------------------------------------------------------------------+
 */
typedef struct {
    int dim; // transformer dimension
    int hidden_dim; // for ffn layers
    int n_layers; // number of layers
    int n_heads; // number of query heads
    int n_kv_heads; // number of key/value heads (can be < query heads because of multiquery)
    int vocab_size; // vocabulary size, usually 256 (byte-level)
    int seq_len; // max sequence length
} Config;

typedef struct {
    // token embedding table
    float* token_embedding_table;    // (vocab_size, dim)
    // weights for rmsnorms
    float* rms_att_weight; // (layer, dim) rmsnorm weights
    float* rms_ffn_weight; // (layer, dim)
    // weights for matmuls. note dim == n_heads * head_size
    float* wq; // (layer, dim, n_heads * head_size)
    float* wk; // (layer, dim, n_kv_heads * head_size)
    float* wv; // (layer, dim, n_kv_heads * head_size)
    float* wo; // (layer, n_heads * head_size, dim)
    // weights for ffn
    float* w1; // (layer, hidden_dim, dim)
    float* w2; // (layer, dim, hidden_dim)
    float* w3; // (layer, hidden_dim, dim)
    // final rmsnorm
    float* rms_final_weight; // (dim,)
    // (optional) classifier weights for the logits, on the last layer
    float* wcls;
} TransformerWeights;

/*
 * 【笔记】RunState = forward 过程中用到的运行时内存，和权重文件无关（权重是下面 mmap 进来的只读文件）。
 *   +-----------------------+--------+--------------+-----------------------------------------------------+
 *   | 字段                  | 内存   | 活多久       | 作用                                                |
 *   +-----------------------+--------+--------------+-----------------------------------------------------+
 *   | x                     | calloc | 一次 forward | 主干（残差流）：开头复制 embedding 行，6 层都往上加 |
 *   | xb xb2 hb hb2 q att   | calloc | 一层         | 草稿：每层反复覆写（xb 每层被写 4 次）              |
 *   | logits                | calloc | 一次 forward | 输出：对位置 pos + 1 的预测                         |
 *   | key_cache value_cache | calloc | 所有 token   | 唯一跨 token 保留的状态                             |
 *   | k v                   | 不分配 | 一层         | 游标：每层重新指向这一层 cache 的第 pos 行          |
 *   +-----------------------+--------+--------------+-----------------------------------------------------+
 * 【纠正】
 *   +------------------------------------+------------------------------------------------------------+
 *   | 原来                               | 实际                                                       |
 *   +------------------------------------+------------------------------------------------------------+
 *   | x、xb、xb2 都是临时计算用的 buffer | xb、xb2 是草稿；x 是这次 forward 的主干，每层只往上加。    |
 *   |                                    | 下一次 forward 开头 x 被覆盖，所以 x 也不跨 token 保存东西 |
 *   +------------------------------------+------------------------------------------------------------+
 */
typedef struct {
    // current wave of activations
    float *x; // activation at current time stamp (dim,)
    float *xb; // same, but inside a residual branch (dim,)
    float *xb2; // an additional buffer just for convenience (dim,)
    float *hb; // buffer for hidden dimension in the ffn (hidden_dim,)
    float *hb2; // buffer for hidden dimension in the ffn (hidden_dim,)
    float *q; // query (dim,)
    float *k; // key (dim,)
    float *v; // value (dim,)
    float *att; // buffer for scores/attention values (n_heads, seq_len)
    float *logits; // output logits
    // kv cache
    float* key_cache;   // (layer, seq_len, dim)
    float* value_cache; // (layer, seq_len, dim)
} RunState;

typedef struct {
    Config config; // the hyperparameters of the architecture (the blueprint)
    TransformerWeights weights; // the weights of the model
    RunState state; // buffers for the "wave" of activations in the forward pass
    // some more state needed to properly clean up the memory mapping (sigh)
    int fd; // file descriptor for memory mapping
    float* data; // memory mapped data pointer
    ssize_t file_size; // size of the checkpoint file in bytes
} Transformer;

void malloc_run_state(RunState* s, Config* p) {
    // we calloc instead of malloc to keep valgrind happy
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    s->x = calloc(p->dim, sizeof(float));
    s->xb = calloc(p->dim, sizeof(float));
    s->xb2 = calloc(p->dim, sizeof(float));
    s->hb = calloc(p->hidden_dim, sizeof(float));
    s->hb2 = calloc(p->hidden_dim, sizeof(float));
    s->q = calloc(p->dim, sizeof(float));
    /*
     * 【笔记】KV cache 按容量一次预留：每层 seq_len 行、每行 kv_dim 个 float，K、V 各一份。
     *   stories15M：一份 6 * 256 * 288 * 4 B = 1,769,472 B，K + V = 3,538,944 B（3.375 MiB）。
     *   容量只由 Config 决定；权重文件里没有 k、v，只有算它们用的 Wk、Wv。
     *   seq_len 是位置上限（相当于 llama.cpp 的 -c），不是一次处理几个 token（-ub；run.c 永远是 1）。
     *   RunState 的注释写 (layer, seq_len, dim)，以这里为准：最后一维是 kv_dim（MHA 时等于 dim）。
     *   k、v 不在这里分配：它们是 forward 里指向 cache 的游标，free_run_state 也不释放它们。
     *   这么大的 calloc，glibc 用 mmap 要匿名内存，物理页第一次写入时才分配。同样大小实测（glibc 2.39）：
     *   +--------------------------+---------------+
     *   | 时刻                     | 匿名 RSS 增加 |
     *   +--------------------------+---------------+
     *   | calloc 之后              |         +2 页 |
     *   | 写 3 个 token * 6 层之后 |        +10 页 |
     *   | 全部写满之后             |       +854 页 |
     *   +--------------------------+---------------+
     */
    s->key_cache = calloc(p->n_layers * p->seq_len * kv_dim, sizeof(float));
    s->value_cache = calloc(p->n_layers * p->seq_len * kv_dim, sizeof(float));
    s->att = calloc(p->n_heads * p->seq_len, sizeof(float));
    s->logits = calloc(p->vocab_size, sizeof(float));
    // ensure all mallocs went fine
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q
     || !s->key_cache || !s->value_cache || !s->att || !s->logits) {
        fprintf(stderr, "malloc failed!\n");
        exit(EXIT_FAILURE);
    }
}

void free_run_state(RunState* s) {
    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->hb);
    free(s->hb2);
    free(s->q);
    free(s->att);
    free(s->logits);
    free(s->key_cache);
    free(s->value_cache);
}

/*
 * 【笔记】权重文件按"类型"分块，不是按"层"分块：
 *       [header][emb][rms_att L0..L5][wq L0..L5][wk L0..L5][wv ...][wo ...]
 *       [rms_ffn L0..L5][w1 ...][w2 ...][w3 ...][rms_final][freq_cis_real][freq_cis_imag]
 *   export.py 的 legacy_export 给每种权重单独写一个 for layer 循环，所以同类型的 6 层挨在一起；
 *   每层自己的矩阵仍是完整、连续的 [out, in]。于是每种权重只记一个基址，
 *   第 l 层 = 基址 + l * 一层大小（forward 里的 + l*dim、+ l*dim*dim、+ l*dim*kv_dim ...）。
 *   stories15M 的实际位置（最后一行正好等于文件大小）：
 *   +-----------------------+------------+---------------------------------------+
 *   | 块                    |   起始字节 | 每层形状 [out, in]                    |
 *   +-----------------------+------------+---------------------------------------+
 *   | header                |          0 | 7 个 int                              |
 *   | token_embedding_table |         28 | [32000, 288]，一行 1152 B             |
 *   | rms_att_weight        | 36,864,028 | [288]                                 |
 *   | wq                    | 36,870,940 | [288, 288]                            |
 *   | wk                    | 38,861,596 | [kv_dim, dim] = [288, 288]            |
 *   | wv                    | 40,852,252 | [kv_dim, dim] = [288, 288]            |
 *   | wo                    | 42,842,908 | [288, 288]                            |
 *   | rms_ffn_weight        | 44,833,564 | [288]                                 |
 *   | w1                    | 44,840,476 | [hidden_dim, dim] = [768, 288]        |
 *   | w2                    | 50,148,892 | [dim, hidden_dim] = [288, 768]        |
 *   | w3                    | 55,457,308 | [768, 288]                            |
 *   | rms_final_weight      | 60,765,724 | [288]；之后两块 freq_cis 在下面被跳过 |
 *   | （文件结尾）          | 60,816,028 |                                       |
 *   +-----------------------+------------+---------------------------------------+
 * 【纠正】
 *   +---------------------------------------+----------------------------------------------------------+
 *   | 原来                                  | 实际                                                     |
 *   +---------------------------------------+----------------------------------------------------------+
 *   | 每层的 rms、Wq、Wk、Wv 连续存在一起， | 同类型的所有层存在一起。训练时每层是独立的张量，         |
 *   | 和训练时的结构一致                    | 这个顺序是 export.py 写文件时定的                        |
 *   +---------------------------------------+----------------------------------------------------------+
 *   | Wk 一层是 n_kv_heads * dim            | Wk 一层是 [kv_dim, dim]，kv_dim = n_kv_heads * head_size |
 *   |                                       | （stories15M 里是 288，正好等于 dim）                    |
 *   +---------------------------------------+----------------------------------------------------------+
 */
void memory_map_weights(TransformerWeights *w, Config* p, float* ptr, int shared_weights) {
    int head_size = p->dim / p->n_heads;
    // make sure the multiplications below are done in 64bit to fit the parameter counts of 13B+ models
    unsigned long long n_layers = p->n_layers;
    w->token_embedding_table = ptr;
    ptr += p->vocab_size * p->dim;
    w->rms_att_weight = ptr;
    ptr += n_layers * p->dim;
    w->wq = ptr;
    ptr += n_layers * p->dim * (p->n_heads * head_size);
    w->wk = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wv = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wo = ptr;
    ptr += n_layers * (p->n_heads * head_size) * p->dim;
    w->rms_ffn_weight = ptr;
    ptr += n_layers * p->dim;
    w->w1 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;
    w->w2 = ptr;
    ptr += n_layers * p->hidden_dim * p->dim;
    w->w3 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;
    w->rms_final_weight = ptr;
    ptr += p->dim;
    ptr += p->seq_len * head_size / 2; // skip what used to be freq_cis_real (for RoPE)
    ptr += p->seq_len * head_size / 2; // skip what used to be freq_cis_imag (for RoPE)
    w->wcls = shared_weights ? w->token_embedding_table : ptr;
}

void read_checkpoint(char* checkpoint, Config* config, TransformerWeights* weights,
                     int* fd, float** data, ssize_t* file_size) {
    FILE *file = fopen(checkpoint, "rb");
    if (!file) { fprintf(stderr, "Couldn't open file %s\n", checkpoint); exit(EXIT_FAILURE); }
    // read in the config header
    if (fread(config, sizeof(Config), 1, file) != 1) { exit(EXIT_FAILURE); }
    // negative vocab size is hacky way of signaling unshared weights. bit yikes.
    int shared_weights = config->vocab_size > 0 ? 1 : 0;
    config->vocab_size = abs(config->vocab_size);
    // figure out the file size
    fseek(file, 0, SEEK_END); // move file pointer to end of file
    *file_size = ftell(file); // get the file size, in bytes
    fclose(file);
    // memory map the Transformer weights into the data pointer
    *fd = open(checkpoint, O_RDONLY); // open in read only mode
    if (*fd == -1) { fprintf(stderr, "open failed!\n"); exit(EXIT_FAILURE); }
    // 【笔记】PROT_READ：权重只读映射。所以 forward 开头要把 embedding 行 memcpy 到 x，
    //     不能让 x 直接指向表里那一行（x 之后会被 += 改写，直接写会段错误）。
    *data = mmap(NULL, *file_size, PROT_READ, MAP_PRIVATE, *fd, 0);
    if (*data == MAP_FAILED) { fprintf(stderr, "mmap failed!\n"); exit(EXIT_FAILURE); }
    float* weights_ptr = *data + sizeof(Config)/sizeof(float);
    memory_map_weights(weights, config, weights_ptr, shared_weights);
}

void build_transformer(Transformer *t, char* checkpoint_path) {
    // read in the Config and the Weights from the checkpoint
    read_checkpoint(checkpoint_path, &t->config, &t->weights, &t->fd, &t->data, &t->file_size);
    // allocate the RunState buffers
    malloc_run_state(&t->state, &t->config);
}

void free_transformer(Transformer* t) {
    // close the memory mapping
    if (t->data != MAP_FAILED) { munmap(t->data, t->file_size); }
    if (t->fd != -1) { close(t->fd); }
    // free the RunState buffers
    free_run_state(&t->state);
}

// ----------------------------------------------------------------------------
// neural net blocks; the dynamics of the Transformer

void rmsnorm(float* o, float* x, float* weight, int size) {
    // calculate sum of squares
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    // normalize and scale
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

void softmax(float* x, int size) {
    // find max value (for numerical stability)
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    // exp and sum
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    // normalize
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

/*
 * 【笔记】W (d,n) 表示按 [out, in] = [d, n] 存：第 i 行是第 i 个输出通道，连续 n 个 float；
 *   w[i * n + j] 就是 stride (n, 1) 的偏移。几种读内存的方式：
 *   +-------------------------------+---------------------------------+-------------------------------------+
 *   | 访问                          | 下标（最内层循环变量）          | 相邻两次读隔多远                    |
 *   +-------------------------------+---------------------------------+-------------------------------------+
 *   | 这里读 W                      | w[i*n + j]（j）                 | 1 个 float：连续                    |
 *   | 假设按 [in, out] 存、循环不变 | w[j*d + i]（j）                 | d 个 float：跨步，实测慢 20-40 倍   |
 *   | 按 [in, out] 存、交换两层循环 | w[j*d + i]（i）                 | 1 个 float：又连续了（axpy 写法）   |
 *   | attention 读某个头的 k        | t*kv_dim + g*head_size + i（i） | 头内 1 个；换下一个位置跳 kv_dim 个 |
 *   +-------------------------------+---------------------------------+-------------------------------------+
 *   内层点积编译出来的指令（objdump 实测）：
 *   +----------+---------------------------------------------------------+
 *   | 编译选项 | 这个点积内层循环的指令                                  |
 *   +----------+---------------------------------------------------------+
 *   | -O3      | 1 条 vmulps + 8 条按顺序的 vaddss：浮点加法不能改顺序   |
 *   | -Ofast   | 1 条 vmulps + 1 条 vaddps：允许改加法顺序，8 路并行累加 |
 *   +----------+---------------------------------------------------------+
 *   xout 不能和 x 是同一块内存：算 xout[i] 要读全部 x[j]，边算边写会读到改过的值。
 */
void matmul(float* xout, float* x, float* w, int n, int d) {
    // W (d,n) @ x (n,) -> xout (d,)
    // by far the most amount of time is spent inside this little function
    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }
}

/*
 * 【笔记】forward(token, pos) 只处理位置 pos 上的 1 个 token。prefill 和 decode 调用的是同一个函数，
 *   阶段只在 generate() 里区分。返回的 logits 预测的是位置 pos + 1 的 token。
 *   token 是这个位置的输入：pos 0 是 BOS（id 1）；之后是上一步的 next（prompt 里的下一个，或 sample 出的）。
 *   跨 token 留下来的只有 KV cache。
 * 【纠正】
 *   +------------------------------+---------------------------------------------+
 *   | 原来                         | 实际                                        |
 *   +------------------------------+---------------------------------------------+
 *   | token 就是下一个预测出来的数 | 进 forward 时它是输入；它等于上一步的预测， |
 *   |                              | 只是因为 generate() 里 token = next         |
 *   +------------------------------+---------------------------------------------+
 */
float* forward(Transformer* transformer, int token, int pos) {

    // a few convenience variables
    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;
    float *x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads; // integer multiplier of the kv sharing in multiquery
    int hidden_dim =  p->hidden_dim;
    int head_size = dim / p->n_heads;

    /*
     * 【笔记】token 只是整数 id；embedding 表给 32000 个 token 各存了一行 dim 个 float，
     *   content_row 指向表内第 token 行：
     *   +-------+---------+---------------------------------+
     *   | token | 文字    | content_row 在文件里的起始字节  |
     *   +-------+---------+---------------------------------+
     *   |     1 | BOS     | 1,180                           |
     *   |  9038 | ' Once' | 10,411,804                      |
     *   |  任意 |         | 28 + token * 1152（stories15M） |
     *   +-------+---------+---------------------------------+
     *   用 memcpy 而不是让 x 指过去：表是只读映射，而 x 之后要被 += 改写；这张表还要反复用
     *   （同一个 token 会再出现；stories15M 的分类头 wcls 就是这张表）。
     *   这一行只代表 token 本身：位置信息来自 RoPE，前文信息来自 attention 读 KV cache。
     * 【纠正】
     *   +---------------------------------------+-------------------------------------------------------+
     *   | 原来                                  | 实际                                                  |
     *   +---------------------------------------+-------------------------------------------------------+
     *   | content_row 是跨过 embedding 表之后， | 表紧跟在 28 B 文件头后面，content_row 落在表里面；    |
     *   | 再去找每个 token 对应的内存           | 表后面的各层权重这里碰不到                            |
     *   +---------------------------------------+-------------------------------------------------------+
     *   | BOS 之后采样出的是 9032（"Once"）     | 是 9038（' Once'，带前导空格）；9032 是 ' italiano'。 |
     *   |                                       | decode() 在 BOS 之后去掉了前导空格                    |
     *   +---------------------------------------+-------------------------------------------------------+
     */
    // copy the token embedding into x
    float* content_row = w->token_embedding_table + token * dim;
    memcpy(x, content_row, dim*sizeof(*x));// shape: [dim]

    // forward all the layers
    for(unsigned long long l = 0; l < p->n_layers; l++) {

        // attention rmsnorm
        // 【笔记】+ l*dim：同类型的 6 层连续存放，第 l 层 = 基址 + l * 一层大小（见 memory_map_weights）。
        //     结果写进 xb 而不是 x：后面的残差要用原来的 x（x + f(norm(x))）。
        rmsnorm(s->xb, x, w->rms_att_weight + l*dim, dim);

        // key and value point to the kv cache
        /*
         * 【笔记】s->k、s->v 是游标，不占内存：每层重新指向这一层 cache 的第 pos 行，
         *   下面的 matmul 直接把 k、v 写进 cache，中间不经过别的 buffer。地址由三段拼成：
         *   +-------------------------------+-----------------------------+--------------------------+
         *   | 段                            | 公式                        | stories15M（单位 float） |
         *   +-------------------------------+-----------------------------+--------------------------+
         *   | 第 l 层的起点                 | loff = l * seq_len * kv_dim | l * 73,728               |
         *   | 第 pos 行                     | + pos * kv_dim              | + pos * 288              |
         *   | 第 g 个 kv 头（attention 里） | + g * head_size             | + g * 48                 |
         *   +-------------------------------+-----------------------------+--------------------------+
         *   一层 cache = [seq_len, n_kv_heads, head_size]，stride (kv_dim, head_size, 1)：行是位置，
         *   一个 kv 头是每行里宽 head_size 的一段（一条列带）。头沿特征切，和位置无关。
         * 【纠正】
         *   +----------------------------------------+------------------------------------------------------+
         *   | 原来                                   | 实际                                                 |
         *   +----------------------------------------+------------------------------------------------------+
         *   | loff 相当于 prefill 的理论容量计算公式 | 它是"一层的预留容量 * l"；这份预留在启动时           |
         *   |                                        | 就按 seq_len 分好，prefill 和 decode 共用            |
         *   +----------------------------------------+------------------------------------------------------+
         *   | 一个头的 K 按 cache line 看是          | 内存里没有转置；同一个头相邻两行隔 kv_dim 个 float， |
         *   | [head_size, seq_len]                   | 手算写的 K^T 只是记法                                |
         *   +----------------------------------------+------------------------------------------------------+
         */
        int loff = l * p->seq_len * kv_dim; // kv cache layer offset for convenience
        s->k = s->key_cache + loff + pos * kv_dim;
        s->v = s->value_cache + loff + pos * kv_dim;

        // qkv matmuls for this position
        /*
         * 【笔记】下面 //shape 注释用的是手算的 x @ W 写法：w->wq [indim, outdim]。
         *   内存里每层存的是 [outdim, indim]，即 [out, in]。matmul(xout, x, w, n, d) 里 n = indim、d = outdim，
         *   做的是 W @ x：外层 i 走 d 个输出，内层 j 沿 W 的第 i 行连续读 n 个数、和 xb 点积，stride (n, 1)。
         *
         *   stride 的第一个数不是 shape 的第一个数。toy 配置的 Wk（~/playground/py/karpathy/test.py 打印的）：
         *   +---------------+------------------------------------+-------------------------------------+
         *   |               | 第 0 个数                          | 第 1 个数                           |
         *   +---------------+------------------------------------+-------------------------------------+
         *   | shape (4, 8)  | 4 = kv_dim：有几行，也就是几个输出 | 8 = dim：每行几个数，也就是输入长度 |
         *   +---------------+------------------------------------+-------------------------------------+
         *   | stride (8, 1) | 8：往下走一行要跳过 8 个 float，   | 1：往右走一列跳过 1 个              |
         *   |               | 正好是一整行的长度 = dim           |                                     |
         *   +---------------+------------------------------------+-------------------------------------+
         *   规律：连续存放的二维张量，stride[0] 等于 shape[1]（行宽），不是 shape[0]（行数）。
         *   在 run.c 里就是 w[i * n + j]：乘在 i 上的 n 就是 stride[0]，n = dim。
         *   +------------+--------------+-----------+-----------------------------------------------+
         *   | 模型       | Wk shape     | stride    | 说明                                          |
         *   +------------+--------------+-----------+-----------------------------------------------+
         *   | stories15M | (288, 288)   | (288, 1)  | 两维一样大，分不出这个 288 是 dim 还是 kv_dim |
         *   +------------+--------------+-----------+-----------------------------------------------+
         *   | Llama-3 8B | (1024, 4096) | (4096, 1) | 第一个数是 4096（dim），不是 1024（kv_dim）   |
         *   +------------+--------------+-----------+-----------------------------------------------+
         *
         * 【笔记】Wk 的第 j 行算出 k 的第 j 个数，也就是 cache 这一行的第 j 列：
         *   在 Wk 里一个头是"一段行"，到了 cache 里变成"一条列带"。
         */
        matmul(s->q, s->xb, w->wq + l*dim*dim, dim, dim);//shape: s->xb [indim] @ w->wq [indim, outdim] -> s->q [outdim]
        matmul(s->k, s->xb, w->wk + l*dim*kv_dim, dim, kv_dim);//shape: s->xb [indim] @ w->wk [indim, outkv_dim] -> s->k [kv_dim]
        matmul(s->v, s->xb, w->wv + l*dim*kv_dim, dim, kv_dim);//shape: s->xb [indim] @ w->wv [indim, outkv_dim] -> s->v [kv_dim]

        // RoPE relative positional encoding: complex-valued rotate q and k in each head
        /*
         * 【笔记】就地旋转 s->q 和 s->k；s->k 指向 cache 的第 pos 行，所以 cache 里存的是转过的 k。
         *   v 从不旋转。pos 0 时旋转角 pos * freq = 0，k 不变。
         *   toy 实测：同一个 token 在 pos 1 和 pos 3 出现，第 0 层的 V 两行完全相同，
         *   K 的两行差一个 (3 - 1) * freq 的旋转。
         */
        for (int i = 0; i < dim; i+=2) {
            int head_dim = i % head_size;
            float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
            float val = pos * freq;
            float fcr = cosf(val);
            float fci = sinf(val);
            int rotn = i < kv_dim ? 2 : 1; // how many vectors? 2 = q & k, 1 = q only
            for (int v = 0; v < rotn; v++) {
                float* vec = v == 0 ? s->q : s->k; // the vector to rotate (query or key)
                float v0 = vec[i];
                float v1 = vec[i+1];
                vec[i]   = v0 * fcr - v1 * fci;
                vec[i+1] = v0 * fci + v1 * fcr;
            }
        }

        // multihead attention. iterate over all heads
        /*
         * 【笔记】
         *   +--------------------------+------------------------------------------------------------+
         *   | 写法                     | 含义                                                       |
         *   +--------------------------+------------------------------------------------------------+
         *   | s->q + h * head_size     | q 头 h：沿输出维切的一段，切头不搬数据                     |
         *   +--------------------------+------------------------------------------------------------+
         *   | (h / kv_mul) * head_size | q 头 h 读第 h / kv_mul 个 kv 头：相邻 kv_mul 个 q 头一组， |
         *   |                          | 不是 h % n_kv_heads。stories15M 是 MHA，kv_mul = 1         |
         *   +--------------------------+------------------------------------------------------------+
         *   | s->att + h * seq_len     | 每个头预留 seq_len 个分数（不是 head_size * seq_len），    |
         *   |                          | 每步只用前 pos + 1 个                                      |
         *   +--------------------------+------------------------------------------------------------+
         *   | t <= pos                 | causal mask 的逐 token 写法：未来位置的 k 还没写进 cache。 |
         *   |                          | 批量 prefill 要换成下三角 mask：上三角加 -inf 再 softmax   |
         *   +--------------------------+------------------------------------------------------------+
         */
        int h;
        #pragma omp parallel for private(h)
        for (h = 0; h < p->n_heads; h++) {
            // get the query vector for this head
            float* q = s->q + h * head_size;
            // attention scores for this head
            float* att = s->att + h * p->seq_len;
            // iterate over all timesteps, including the current one
            for (int t = 0; t <= pos; t++) {
                // get the key vector for this head and at this timestep
                float* k = s->key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                // calculate the attention score as the dot product of q and k
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) {
                    score += q[i] * k[i];
                }
                score /= sqrtf(head_size);
                // save the score to the attention buffer
                att[t] = score;
            }

            // softmax the scores to get attention weights, from 0..pos inclusively
            softmax(att, pos + 1);

            // weighted sum of the values, store back into xb
            // 【笔记】各头的输出直接写进 xb 的第 h 段：这时 xb 里的 rmsnorm 结果已经被 Wq、Wk、Wv 用完了。
            float* xb = s->xb + h * head_size;
            memset(xb, 0, head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                // get the value vector for this head and at this timestep
                float* v = s->value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                // get the attention weight for this timestep
                float a = att[t];
                // accumulate the weighted value into xb
                for (int i = 0; i < head_size; i++) {
                    xb[i] += a * v[i];
                }
            }
        }

        // final matmul to get the output of the attention
        // 【笔记】输出放 xb2：matmul 的输出不能和输入 xb 是同一块内存。
        matmul(s->xb2, s->xb, w->wo + l*dim*dim, dim, dim);

        // residual connection back into x
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb2[i];
        }

        // ffn rmsnorm
        rmsnorm(s->xb, x, w->rms_ffn_weight + l*dim, dim);

        // Now for FFN in PyTorch we have: self.w2(F.silu(self.w1(x)) * self.w3(x))
        // first calculate self.w1(x) and self.w3(x)
        // 【笔记】hb、hb2 长 hidden_dim（FFN 宽度，stories15M 是 768），不是 dim。
        matmul(s->hb, s->xb, w->w1 + l*dim*hidden_dim, dim, hidden_dim);
        matmul(s->hb2, s->xb, w->w3 + l*dim*hidden_dim, dim, hidden_dim);

        // SwiGLU non-linearity
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            // silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
            val *= (1.0f / (1.0f + expf(-val)));
            // elementwise multiply with w3(x)
            val *= s->hb2[i];
            s->hb[i] = val;
        }

        // final matmul to get the output of the ffn
        // 【笔记】输入是 hb，输出放回 xb：同样是输出不能覆盖输入。
        matmul(s->xb, s->hb, w->w2 + l*dim*hidden_dim, hidden_dim, dim);

        // residual connection
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb[i];
        }
    }

    // final rmsnorm
    // 【笔记】这次就地写 x：后面没有残差了，不需要保留原来的 x。
    rmsnorm(x, x, w->rms_final_weight, dim);

    // classifier into logits
    // 【笔记】stories15M 共享权重：wcls 就是 embedding 表。forward 开头取其中一行，结尾和整张表相乘。
    //     prompt 阶段（下一个 token 已知时）这里算出的 logits 会被 generate() 丢掉，这次 matmul 白算。
    matmul(s->logits, x, w->wcls, p->dim, p->vocab_size);
    return s->logits;
}

// ----------------------------------------------------------------------------
// The Byte Pair Encoding (BPE) Tokenizer that translates strings <-> tokens

typedef struct {
    char *str;
    int id;
} TokenIndex;

typedef struct {
    char** vocab;
    float* vocab_scores;
    TokenIndex *sorted_vocab;
    int vocab_size;
    unsigned int max_token_length;
    unsigned char byte_pieces[512]; // stores all single-byte strings
} Tokenizer;

int compare_tokens(const void *a, const void *b) {
    return strcmp(((TokenIndex*)a)->str, ((TokenIndex*)b)->str);
}

void build_tokenizer(Tokenizer* t, char* tokenizer_path, int vocab_size) {
    // i should have written the vocab_size into the tokenizer file... sigh
    t->vocab_size = vocab_size;
    // malloc space to hold the scores and the strings
    t->vocab = (char**)malloc(vocab_size * sizeof(char*));
    t->vocab_scores = (float*)malloc(vocab_size * sizeof(float));
    t->sorted_vocab = NULL; // initialized lazily
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }
    // read in the file
    FILE *file = fopen(tokenizer_path, "rb");
    if (!file) { fprintf(stderr, "couldn't load %s\n", tokenizer_path); exit(EXIT_FAILURE); }
    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
    int len;
    for (int i = 0; i < vocab_size; i++) {
        if (fread(t->vocab_scores + i, sizeof(float), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE);}
        if (fread(&len, sizeof(int), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
        t->vocab[i] = (char *)malloc(len + 1);
        if (fread(t->vocab[i], len, 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
        t->vocab[i][len] = '\0'; // add the string terminating token
    }
    fclose(file);
}

void free_tokenizer(Tokenizer* t) {
    for (int i = 0; i < t->vocab_size; i++) { free(t->vocab[i]); }
    free(t->vocab);
    free(t->vocab_scores);
    free(t->sorted_vocab);
}

/*
 * 【笔记】同叫 decode 的几样东西：
 *   +------------------------+---------------+---------------------------------+
 *   | 名字                   | 在哪          | 做什么                          |
 *   +------------------------+---------------+---------------------------------+
 *   | decode()               | run.c（这里） | 反分词：token id -> 文字片段    |
 *   | decode 阶段            | 推理术语      | 生成阶段，每步产生 1 个新 token |
 *   | llama_decode()         | llama.cpp     | 跑一次前向，prompt 和生成都用它 |
 *   | llama_token_to_piece() | llama.cpp     | 相当于这里的 decode()           |
 *   +------------------------+---------------+---------------------------------+
 *   上一个 token 是 BOS 时去掉前导空格：' Once'（9038）显示成 "Once"。
 */
char* decode(Tokenizer* t, int prev_token, int token) {
    char *piece = t->vocab[token];
    // following BOS (1) token, sentencepiece decoder strips any leading whitespace (see PR #89)
    if (prev_token == 1 && piece[0] == ' ') { piece++; }
    // careful, some tokens designate raw bytes, and look like e.g. '<0x01>'
    // parse this and convert and return the actual byte
    unsigned char byte_val;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        piece = (char*)t->byte_pieces + byte_val * 2;
    }
    return piece;
}

void safe_printf(char *piece) {
    // piece might be a raw byte token, and we only want to print printable chars or whitespace
    // because some of the other bytes can be various control codes, backspace, etc.
    if (piece == NULL) { return; }
    if (piece[0] == '\0') { return; }
    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) {
            return; // bad byte, don't print it
        }
    }
    printf("%s", piece);
}

int str_lookup(char *str, TokenIndex *sorted_vocab, int vocab_size) {
    // efficiently find the perfect match for str in vocab, return its index or -1 if not found
    TokenIndex tok = { .str = str }; // acts as the key to search for
    TokenIndex *res = bsearch(&tok, sorted_vocab, vocab_size, sizeof(TokenIndex), compare_tokens);
    return res != NULL ? res->id : -1;
}

void encode(Tokenizer* t, char *text, int8_t bos, int8_t eos, int *tokens, int *n_tokens) {
    // encode the string text (input) into an upper-bound preallocated tokens[] array
    // bos != 0 means prepend the BOS token (=1), eos != 0 means append the EOS token (=2)
    if (text == NULL) { fprintf(stderr, "cannot encode NULL text\n"); exit(EXIT_FAILURE); }

    if (t->sorted_vocab == NULL) {
        // lazily malloc and sort the vocabulary
        t->sorted_vocab = malloc(t->vocab_size * sizeof(TokenIndex));
        for (int i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];
            t->sorted_vocab[i].id = i;
        }
        qsort(t->sorted_vocab, t->vocab_size, sizeof(TokenIndex), compare_tokens);
    }

    // create a temporary buffer that will store merge candidates of always two consecutive tokens
    // *2 for concat, +1 for null terminator +2 for UTF8 (in case max_token_length is 1)
    char* str_buffer = malloc((t->max_token_length*2 +1 +2) * sizeof(char));
    size_t str_len = 0;

    // start at 0 tokens
    *n_tokens = 0;

    // add optional BOS (=1) token, if desired
    if (bos) tokens[(*n_tokens)++] = 1;

    // add_dummy_prefix is true by default
    // so prepend a dummy prefix token to the input string, but only if text != ""
    // TODO: pretty sure this isn't correct in the general case but I don't have the
    // energy to read more of the sentencepiece code to figure out what it's doing
    if (text[0] != '\0') {
        int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
        tokens[(*n_tokens)++] = dummy_prefix;
    }

    // Okay UTF-8 time. This will get messy. Here is the reference from Wikipedia:
    // Code point ↔ UTF-8 conversion
    // First code point	Last code point	Byte 1	Byte 2	Byte 3	Byte 4
    // U+0000	U+007F	    0xxxxxxx
    // U+0080	U+07FF	    110xxxxx	10xxxxxx
    // U+0800	U+FFFF	    1110xxxx	10xxxxxx	10xxxxxx
    // U+10000	U+10FFFF    11110xxx	10xxxxxx	10xxxxxx	10xxxxxx

    // process the raw (UTF-8) byte sequence of the input string
    for (char *c = text; *c != '\0'; c++) {

        // reset buffer if the current byte is ASCII or a leading byte
        // 0xC0 is 11000000, so (*c & 0xC0) keeps the first 2 bits and zeros the rest
        // 0x80 is 10000000
        // in UTF-8, all continuation bytes start with "10" in first two bits
        // so in English this is: "if this byte is not a continuation byte"
        if ((*c & 0xC0) != 0x80) {
            // this byte must be either a leading byte (11...) or an ASCII char (0x...)
            // => reset our location, as we're starting a new UTF-8 codepoint
            str_len = 0;
        }

        // append the current byte to the buffer
        str_buffer[str_len++] = *c; // ++ is post-increment, incremented after this line
        str_buffer[str_len] = '\0';

        // while the next character is a continuation byte, continue appending
        // but if there are too many of them, just stop to avoid overruning str_buffer size.
        if ((*(c+1) & 0xC0) == 0x80 && str_len < 4) {
            continue;
        }

        // ok c+1 is not a continuation byte, so we've read in a full codepoint
        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);

        if (id != -1) {
            // we found this codepoint in vocab, add it as a token
            tokens[(*n_tokens)++] = id;
        } else {
            // byte_fallback encoding: just encode each byte as a token
            // +3 is here because the first 3 vocab elements are <unk>, <s>, </s>
            // so the individual bytes only start at index 3
            for (int i=0; i < str_len; i++) {
                tokens[(*n_tokens)++] = (unsigned char)str_buffer[i] + 3;
            }
        }
        str_len = 0; // protect against a sequence of stray UTF8 continuation bytes
    }

    // merge the best consecutive pair each iteration, according the scores in vocab_scores
    while (1) {
        float best_score = -1e10;
        int best_id = -1;
        int best_idx = -1;

        for (int i=0; i < (*n_tokens-1); i++) {
            // check if we can merge the pair (tokens[i], tokens[i+1])
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i+1]]);
            int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                // this merge pair exists in vocab! record its score and position
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }

        if (best_idx == -1) {
            break; // we couldn't find any more pairs to merge, so we're done
        }

        // merge the consecutive pair (best_idx, best_idx+1) into new token best_id
        tokens[best_idx] = best_id;
        // delete token at position best_idx+1, shift the entire sequence back 1
        for (int i = best_idx+1; i < (*n_tokens-1); i++) {
            tokens[i] = tokens[i+1];
        }
        (*n_tokens)--; // token length decreased
    }

    // add optional EOS (=2) token, if desired
    if (eos) tokens[(*n_tokens)++] = 2;

    free(str_buffer);
}

// ----------------------------------------------------------------------------
// The Sampler, which takes logits and returns a sampled token
// sampling can be done in a few ways: greedy argmax, sampling, top-p sampling

typedef struct {
    float prob;
    int index;
} ProbIndex; // struct used when sorting probabilities during top-p sampling

typedef struct {
    int vocab_size;
    ProbIndex* probindex; // buffer used in top-p sampling
    float temperature;
    float topp;
    unsigned long long rng_state;
} Sampler;

int sample_argmax(float* probabilities, int n) {
    // return the index that has the highest probability
    int max_i = 0;
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++) {
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}

int sample_mult(float* probabilities, int n, float coin) {
    // sample index from probabilities (they must sum to 1!)
    // coin is a random number in [0, 1), usually from random_f32()
    float cdf = 0.0f;
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (coin < cdf) {
            return i;
        }
    }
    return n - 1; // in case of rounding errors
}

int compare(const void* a, const void* b) {
    ProbIndex* a_ = (ProbIndex*) a;
    ProbIndex* b_ = (ProbIndex*) b;
    if (a_->prob > b_->prob) return -1;
    if (a_->prob < b_->prob) return 1;
    return 0;
}

int sample_topp(float* probabilities, int n, float topp, ProbIndex* probindex, float coin) {
    // top-p sampling (or "nucleus sampling") samples from the smallest set of
    // tokens that exceed probability topp. This way we never sample tokens that
    // have very low probabilities and are less likely to go "off the rails".
    // coin is a random number in [0, 1), usually from random_f32()

    int n0 = 0;
    // quicksort indices in descending order of probabilities
    // values smaller than (1 - topp) / (n - 1) cannot be part of the result
    // so for efficiency we crop these out as candidates before sorting
    const float cutoff = (1.0f - topp) / (n - 1);
    for (int i = 0; i < n; i++) {
        if (probabilities[i] >= cutoff) {
            probindex[n0].index = i;
            probindex[n0].prob = probabilities[i];
            n0++;
        }
    }
    qsort(probindex, n0, sizeof(ProbIndex), compare);

    // truncate the list where cumulative probability exceeds topp
    float cumulative_prob = 0.0f;
    int last_idx = n0 - 1; // in case of rounding errors consider all elements
    for (int i = 0; i < n0; i++) {
        cumulative_prob += probindex[i].prob;
        if (cumulative_prob > topp) {
            last_idx = i;
            break; // we've exceeded topp by including last_idx
        }
    }

    // sample from the truncated list
    float r = coin * cumulative_prob;
    float cdf = 0.0f;
    for (int i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf) {
            return probindex[i].index;
        }
    }
    return probindex[last_idx].index; // in case of rounding errors
}

void build_sampler(Sampler* sampler, int vocab_size, float temperature, float topp, unsigned long long rng_seed) {
    sampler->vocab_size = vocab_size;
    sampler->temperature = temperature;
    sampler->topp = topp;
    sampler->rng_state = rng_seed;
    // buffer only used with nucleus sampling; may not need but it's ~small
    sampler->probindex = malloc(sampler->vocab_size * sizeof(ProbIndex));
}

void free_sampler(Sampler* sampler) {
    free(sampler->probindex);
}

unsigned int random_u32(unsigned long long *state) {
    // xorshift rng: https://en.wikipedia.org/wiki/Xorshift#xorshift.2A
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (*state * 0x2545F4914F6CDD1Dull) >> 32;
}
float random_f32(unsigned long long *state) { // random float32 in [0,1)
    return (random_u32(state) >> 8) / 16777216.0f;
}

int sample(Sampler* sampler, float* logits) {
    // sample the token given the logits and some hyperparameters
    int next;
    if (sampler->temperature == 0.0f) {
        // greedy argmax sampling: take the token with the highest probability
        next = sample_argmax(logits, sampler->vocab_size);
    } else {
        // apply the temperature to the logits
        for (int q=0; q<sampler->vocab_size; q++) { logits[q] /= sampler->temperature; }
        // apply softmax to the logits to get the probabilities for next token
        softmax(logits, sampler->vocab_size);
        // flip a (float) coin (this is our source of entropy for sampling)
        float coin = random_f32(&sampler->rng_state);
        // we sample from this distribution to get the next token
        if (sampler->topp <= 0 || sampler->topp >= 1) {
            // simply sample from the predicted probability distribution
            next = sample_mult(logits, sampler->vocab_size, coin);
        } else {
            // top-p (nucleus) sampling, clamping the least likely tokens to zero
            next = sample_topp(logits, sampler->vocab_size, sampler->topp, sampler->probindex, coin);
        }
    }
    return next;
}

// ----------------------------------------------------------------------------
// utilities: time

long time_in_ms() {
    // return time in milliseconds, for benchmarking the model speed
    struct timespec time;
    clock_gettime(CLOCK_REALTIME, &time);
    return time.tv_sec * 1000 + time.tv_nsec / 1000000;
}

// ----------------------------------------------------------------------------
// generation loop

void generate(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler, char *prompt, int steps) {
    char *empty_prompt = "";
    if (prompt == NULL) { prompt = empty_prompt; }

    // encode the (string) prompt into tokens sequence
    // 【笔记】不给 prompt 时 encode("") 只产生 BOS，num_prompt_tokens = 1：从 pos 0 起 logits 就拿来采样。
    int num_prompt_tokens = 0;
    int* prompt_tokens = (int*)malloc((strlen(prompt)+3) * sizeof(int)); // +3 for '\0', ?BOS, ?EOS
    encode(tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
    if (num_prompt_tokens < 1) {
        fprintf(stderr, "something is wrong, expected at least 1 prompt token\n");
        exit(EXIT_FAILURE);
    }

    // start the main loop
    long start = 0;  // used to time our code, only initialized after first iteration
    int next;        // will store the next token in the sequence
    int token = prompt_tokens[0]; // kick off with the first token in the prompt
    int pos = 0;     // position in the sequence
    while (pos < steps) {

        // forward the transformer to get logits for the next token
        float* logits = forward(transformer, token, pos);

        // advance the state machine
        /*
         * 【笔记】prefill / decode 只在这里区分，forward() 本身不知道。设 prompt 有 n 个 token：
         *   +----------+------------------+-----------------------+----------------------------------+
         *   | pos      | 阶段             | 输入                  | logits 怎么用                    |
         *   +----------+------------------+-----------------------+----------------------------------+
         *   | 0 .. n-2 | prefill          | prompt 里的 token     | 丢掉，下一个 token 直接取 prompt |
         *   | n-1      | prefill 最后一步 | 最后一个 prompt token | 采样出第一个新 token             |
         *   | >= n     | decode           | 上一步采样出的 token  | 采样下一个 token                 |
         *   +----------+------------------+-----------------------+----------------------------------+
         *   prefill 真正的产物是每层 KV cache 的第 0 .. n-1 行。
         * 【纠正】
         *   +-----------------------------------------------+--------------------------------------+
         *   | 原来                                          | 实际                                 |
         *   +-----------------------------------------------+--------------------------------------+
         *   | 这个 if 恰好在 prefill 和 decode 的分界处切换 | 差一位：pos = n - 1 仍属于 prefill， |
         *   |                                               | 但它的 logits 要拿来采样             |
         *   +-----------------------------------------------+--------------------------------------+
         */
        if (pos < num_prompt_tokens - 1) {
            // if we are still processing the input prompt, force the next prompt token
            next = prompt_tokens[pos + 1];
        } else {
            // otherwise sample the next token from the logits
            next = sample(sampler, logits);
        }
        pos++;

        // data-dependent terminating condition: the BOS (=1) token delimits sequences
        if (next == 1) { break; }

        // print the token as string, decode it with the Tokenizer object
        char* piece = decode(tokenizer, token, next);
        safe_printf(piece); // same as printf("%s", piece), but skips "unsafe" bytes
        fflush(stdout);
        // 【笔记】这一步的输出变成下一步的输入：下一次 forward 会取 embedding 表的第 next 行。
        token = next;

        // init the timer here because the first iteration can be slower
        if (start == 0) { start = time_in_ms(); }
    }
    printf("\n");

    // report achieved tok/s (pos-1 because the timer starts after first iteration)
    if (pos > 1) {
        long end = time_in_ms();
        fprintf(stderr, "achieved tok/s: %f\n", (pos-1) / (double)(end-start)*1000);
    }

    free(prompt_tokens);
}

void read_stdin(const char* guide, char* buffer, size_t bufsize) {
    // read a line from stdin, up to but not including \n
    printf("%s", guide);
    if (fgets(buffer, bufsize, stdin) != NULL) {
        size_t len = strlen(buffer);
        if (len > 0 && buffer[len - 1] == '\n') {
            buffer[len - 1] = '\0'; // strip newline
        }
    }
}

// ----------------------------------------------------------------------------
// chat loop
// I manually inspected the tokens for a few chat conversations compared to
// python reference and that seemed ok, but this was not thoroughly tested and
// is not safely implemented, it's more a proof of concept atm.

void chat(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler,
          char *cli_user_prompt, char *cli_system_prompt, int steps) {

    // buffers for reading the system prompt and user prompt from stdin
    // you'll notice they are soomewhat haphazardly and unsafely set atm
    char system_prompt[512];
    char user_prompt[512];
    char rendered_prompt[1152];
    int num_prompt_tokens = 0;
    int* prompt_tokens = (int*)malloc(1152 * sizeof(int));
    int user_idx;

    // start the main loop
    int8_t user_turn = 1; // user starts
    int next;        // will store the next token in the sequence
    int token;       // stores the current token to feed into the transformer
    int prev_token;
    int pos = 0;     // position in the sequence
    while (pos < steps) {

        // when it is the user's turn to contribute tokens to the dialog...
        if (user_turn) {
            // get the (optional) system prompt at position 0
            if (pos == 0) {
                // at position 0, the user can also contribute a system prompt
                if (cli_system_prompt == NULL) {
                    // system prompt was not passed in, attempt to get it from stdin
                    read_stdin("Enter system prompt (optional): ", system_prompt, sizeof(system_prompt));
                } else {
                    // system prompt was passed in, use it
                    strcpy(system_prompt, cli_system_prompt);
                }
            }
            // get the user prompt
            if (pos == 0 && cli_user_prompt != NULL) {
                // user prompt for position 0 was passed in, use it
                strcpy(user_prompt, cli_user_prompt);
            } else {
                // otherwise get user prompt from stdin
                read_stdin("User: ", user_prompt, sizeof(user_prompt));
            }
            // render user/system prompts into the Llama 2 Chat schema
            if (pos == 0 && system_prompt[0] != '\0') {
                char system_template[] = "[INST] <<SYS>>\n%s\n<</SYS>>\n\n%s [/INST]";
                sprintf(rendered_prompt, system_template, system_prompt, user_prompt);
            } else {
                char user_template[] = "[INST] %s [/INST]";
                sprintf(rendered_prompt, user_template, user_prompt);
            }
            // encode the rendered prompt into tokens
            encode(tokenizer, rendered_prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
            user_idx = 0; // reset the user index
            user_turn = 0;
            printf("Assistant: ");
        }

        // determine the token to pass into the transformer next
        if (user_idx < num_prompt_tokens) {
            // if we are still processing the input prompt, force the next prompt token
            token = prompt_tokens[user_idx++];
        } else {
            // otherwise use the next token sampled from previous turn
            token = next;
        }
        // EOS (=2) token ends the Assistant turn
        if (token == 2) { user_turn = 1; }

        // forward the transformer to get logits for the next token
        float* logits = forward(transformer, token, pos);
        next = sample(sampler, logits);
        pos++;

        if (user_idx >= num_prompt_tokens && next != 2) {
            // the Assistant is responding, so print its output
            char* piece = decode(tokenizer, token, next);
            safe_printf(piece); // same as printf("%s", piece), but skips "unsafe" bytes
            fflush(stdout);
        }
        if (next == 2) { printf("\n"); }
    }
    printf("\n");
    free(prompt_tokens);
}


// ----------------------------------------------------------------------------
// CLI, include only if not testing
#ifndef TESTING

void error_usage() {
    fprintf(stderr, "Usage:   run <checkpoint> [options]\n");
    fprintf(stderr, "Example: run model.bin -n 256 -i \"Once upon a time\"\n");
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  -t <float>  temperature in [0,inf], default 1.0\n");
    fprintf(stderr, "  -p <float>  p value in top-p (nucleus) sampling in [0,1] default 0.9\n");
    fprintf(stderr, "  -s <int>    random seed, default time(NULL)\n");
    fprintf(stderr, "  -n <int>    number of steps to run for, default 256. 0 = max_seq_len\n");
    fprintf(stderr, "  -i <string> input prompt\n");
    fprintf(stderr, "  -z <string> optional path to custom tokenizer\n");
    fprintf(stderr, "  -m <string> mode: generate|chat, default: generate\n");
    fprintf(stderr, "  -y <string> (optional) system prompt in chat mode\n");
    exit(EXIT_FAILURE);
}

int main(int argc, char *argv[]) {

    // default parameters
    char *checkpoint_path = NULL;  // e.g. out/model.bin
    char *tokenizer_path = "tokenizer.bin";
    float temperature = 1.0f;   // 0.0 = greedy deterministic. 1.0 = original. don't set higher
    float topp = 0.9f;          // top-p in nucleus sampling. 1.0 = off. 0.9 works well, but slower
    int steps = 256;            // number of steps to run for
    char *prompt = NULL;        // prompt string
    unsigned long long rng_seed = 0; // seed rng with time by default
    char *mode = "generate";    // generate|chat
    char *system_prompt = NULL; // the (optional) system prompt to use in chat mode

    // poor man's C argparse so we can override the defaults above from the command line
    if (argc >= 2) { checkpoint_path = argv[1]; } else { error_usage(); }
    for (int i = 2; i < argc; i+=2) {
        // do some basic validation
        if (i + 1 >= argc) { error_usage(); } // must have arg after flag
        if (argv[i][0] != '-') { error_usage(); } // must start with dash
        if (strlen(argv[i]) != 2) { error_usage(); } // must be -x (one dash, one letter)
        // read in the args
        if (argv[i][1] == 't') { temperature = atof(argv[i + 1]); }
        else if (argv[i][1] == 'p') { topp = atof(argv[i + 1]); }
        else if (argv[i][1] == 's') { rng_seed = atoi(argv[i + 1]); }
        else if (argv[i][1] == 'n') { steps = atoi(argv[i + 1]); }
        else if (argv[i][1] == 'i') { prompt = argv[i + 1]; }
        else if (argv[i][1] == 'z') { tokenizer_path = argv[i + 1]; }
        else if (argv[i][1] == 'm') { mode = argv[i + 1]; }
        else if (argv[i][1] == 'y') { system_prompt = argv[i + 1]; }
        else { error_usage(); }
    }

    // parameter validation/overrides
    if (rng_seed <= 0) rng_seed = (unsigned int)time(NULL);
    if (temperature < 0.0) temperature = 0.0;
    if (topp < 0.0 || 1.0 < topp) topp = 0.9;
    if (steps < 0) steps = 0;

    // build the Transformer via the model .bin file
    Transformer transformer;
    build_transformer(&transformer, checkpoint_path);
    // 【笔记】steps 默认 256（-n），这里只用 seq_len 做上限；stories15M 的 seq_len 恰好也是 256。
    if (steps == 0 || steps > transformer.config.seq_len) steps = transformer.config.seq_len; // override to ~max length

    // build the Tokenizer via the tokenizer .bin file
    Tokenizer tokenizer;
    build_tokenizer(&tokenizer, tokenizer_path, transformer.config.vocab_size);

    // build the Sampler
    Sampler sampler;
    build_sampler(&sampler, transformer.config.vocab_size, temperature, topp, rng_seed);

    // run!
    if (strcmp(mode, "generate") == 0) {
        generate(&transformer, &tokenizer, &sampler, prompt, steps);
    } else if (strcmp(mode, "chat") == 0) {
        chat(&transformer, &tokenizer, &sampler, prompt, system_prompt, steps);
    } else {
        fprintf(stderr, "unknown mode: %s\n", mode);
        error_usage();
    }

    // memory and file handles cleanup
    // 【笔记】free_transformer 里 munmap 权重文件、free_run_state 释放 KV cache 等 RunState buffer，
    //     都在进程退出前显式完成。
    free_sampler(&sampler);
    free_tokenizer(&tokenizer);
    free_transformer(&transformer);
    return 0;
}
#endif
