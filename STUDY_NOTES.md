# llama2.c 学习笔记

> 本笔记整理自与Copilot的多轮讨论,主线是:**以C/C++工程视角通读 `run.c`,并与 `train.py`/`model.py`/`tinystories.py`/`tokenizer.py` 以及 nanoGPT(`gpt-dev.ipynb`/`bigram.py`)逐项对照**。记录格式:关键结论 + 代码证据 + 容易搞混的点。

---

## 1. 整体链路速览

```
train.py(PyTorch训练) --export.py--> model.bin(权重,C端读)
tokenizer.model(Meta预训练) --tokenizer.py export()--> tokenizer.bin(词表,C端读)
tinystories.py: 原始故事文本 --pretokenize--> dataXX.bin(训练数据,token id序列)
                                                      ↓ 被train.py训练时消费
run.c: 加载 model.bin + tokenizer.bin --> 逐token前向推理(forward) --> 生成文本
```

`stories15M.bin`是Karpathy用仓库自己的`train.py`在TinyStories数据集上训练、`export.py`导出的checkpoint;`./run stories15M.bin`执行的是**一次推理**(自回归生成),不是训练。`achieved tok/s`是推理吞吐量。

---

## 2. 模型结构:与 nanoGPT 的关键差异

### 2.1 RMSNorm vs LayerNorm

| | LayerNorm | RMSNorm(llama2.c用这个) |
|---|---|---|
| 归一化目标 | 均值0、方差1 | 只保证均方根(RMS)为1,不管均值 |
| 计算量 | 两次遍历(mean+var) | 一次遍历(mean of squares) |
| 可学习参数 | scale(γ)+shift(β) | 只有scale(γ) |

```c
void rmsnorm(float* o, float* x, float* weight, int size) {
    float ss = 0.0f;
    for (int j = 0; j < size; j++) ss += x[j] * x[j];   // 只算平方和,不减均值
    ss = 1.0f / sqrtf(ss/size + 1e-5f);
    for (int j = 0; j < size; j++) o[j] = weight[j] * (ss * x[j]);
}
```

### 2.2 RoPE(旋转位置编码)vs 绝对位置embedding

- nanoGPT:`position_embedding_table = nn.Embedding(block_size, n_embd)`,与token embedding**相加**,是**加法式、绝对**位置编码。
- llama2.c:**没有位置embedding表**,而是把Q/K向量两两分组看成复平面向量,按`角度=pos*freq`做**旋转**:

```c
float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
float val = pos * freq;
vec[i]   = v0 * cosf(val) - v1 * sinf(val);
vec[i+1] = v0 * sinf(val) + v1 * cosf(val);
```

- **核心不变量**:旋转矩阵满足 $R_{m\theta}^T R_{n\theta} = R_{(n-m)\theta}$,所以 $(R_{m\theta}q)^T(R_{n\theta}k) = q^T R_{(n-m)\theta}k$——旋转后的attention score**只依赖相对距离**,不依赖绝对位置。这是绝对位置embedding做不到的性质,也是RoPE长度外推能力更好的原因。
- 对比表:

| | nanoGPT绝对位置编码 | RoPE |
|---|---|---|
| 存储 | 一张`(seq_len,dim)`表,有长度上限 | 无表,现算cos/sin |
| 作用方式 | 加到embedding上 | 旋转Q、K向量 |
| 保证的不变量 | 每个绝对位置唯一向量 | attention score只依赖相对距离 |

### 2.3 FFN:SwiGLU vs 经典2层ReLU

| | nanoGPT(`bigram.py` `FeedFoward`) | llama2.c(`model.py`/`run.c` `FeedForward`) |
|---|---|---|
| 结构 | `Linear(n_embd,4n_embd)→ReLU→Linear(4n_embd,n_embd)` | `w2(SiLU(w1(x)) * w3(x))`,3个矩阵(SwiGLU) |
| 展宽倍数 | 固定4× | ≈2.67×(`2/3*4`),再向上取整到`multiple_of` |
| 矩阵个数 | 2个 | 3个(`w1`,`w2`,`w3`) |

**`hidden_dim` 纠错**:`hidden_dim`是FFN内部临时展宽的**宽度**(288→768,for stories15M),**不是层数**!层数是`n_layers`(Block堆叠次数),两者完全独立。一个Block内的FFN不管`hidden_dim`多大,永远只做固定3次矩阵乘法。

**为什么叫"hidden"**:残差流(`dim`=288)贯穿所有Block,是"对外暴露"的接口宽度;`hidden_dim`(768)只在FFN内部临时存在,算完立刻被`w2`压回`dim`,不会传给下一层——"hidden"= 不进入残差流、只在子模块内部可见。

### 2.4 多头注意力:独立对象 vs 合并大矩阵

| | nanoGPT教学版(`bigram.py` `Head`+`MultiHeadAttention`) | llama2.c工程版(`model.py` `Attention`,`run.c`) |
|---|---|---|
| 多头怎么实现 | 真的new出N个独立`Head`对象,各自有自己的K/Q/V权重 | **一个**`wq=nn.Linear(dim, n_heads*head_dim)`大矩阵 |
| "头"是什么 | 独立存储、独立计算 | 对同一份输出的`.view()+.transpose()`(reshape,不拷贝) |
| 合并多头结果 | `torch.cat([h(x) for h in heads])`,N次小matmul | 1次大matmul,`run.c`里`s->q + h*head_size`纯指针offset |

**为什么工程版不用独立对象**:一次大矩阵乘法比N次小矩阵乘法快得多(BLAS/cache利用率)。`run.c`的`s->q + h * head_size`就是C语言版本的`.view(n_heads, head_dim)`。

**GQA(分组查询注意力)**:`n_kv_heads < n_heads`时,`kv_mul = n_heads/n_kv_heads`,`(h/kv_mul)*head_size`让多个query头共享同一个kv头——本质是"多个逻辑下标映射到同一段物理内存",类似广播但不是标准broadcast。

---

## 3. C语言里的"张量"是怎么表达的

### 3.1 核心公式:任何形状都是 flat `float*` + 步长(stride)公式

$$\text{offset}(i_1,\dots,i_k) = i_1\cdot(d_2\cdots d_k) + \cdots + i_k$$

`float* buffer`本身**不携带任何形状信息**,`(vocab_size,dim)`还是`(layer,dim,dim)`完全是代码里怎么解释这串偏移公式。三个实例:

| 代码 | 逻辑形状 | 偏移公式 |
|---|---|---|
| `matmul`里`w[i*n+j]` | `(d,n)` | $i\cdot n+j$ |
| `w->wq + l*dim*dim` | `(n_layers,dim,dim)` | $l\cdot(dim\cdot dim)+i\cdot dim+j$ |
| `key_cache + loff + t*kv_dim` | `(n_layers,seq_len,kv_dim)` | $l\cdot(seq\_len\cdot kv\_dim)+t\cdot kv\_dim+\dots$ |

### 3.2 shape-only vs shape+stride:不是记法不同,是表达力不同

只存shape、靠"标准连续假设"现算stride,**只能表达完全连续的布局**。以下场景必须显式存stride(与shape分离)才能表达:

| 场景 | 只有shape | 显式stride |
|---|---|---|
| 转置(transpose) | 做不到(必须拷贝) | `stride=(1,d0)`,零拷贝 |
| 隔层/跳步抽取 | 做不到 | `stride0 = 2*(d1*d2)` |
| 广播(broadcast) | 做不到 | `stride=0` |

PyTorch的`Tensor`独立维护`.shape`和`.stride()`正是因为这个原因——`transpose()`零拷贝就是把stride顺序倒过来,shape变了但底层数据没动。

### 3.3 `TransformerWeights`的shape注释:小心"读法" vs "存法"

注释`wq: (layer, dim, n_heads*head_size)`写的是"输入维度→输出维度"的**人话描述**(对应`nn.Linear(dim, n_heads*head_size)`构造函数参数顺序),但**真实内存布局/`matmul`按`(d,n)`解读的顺序是反的**(`n_heads*head_size, dim`),跟PyTorch真正的`.weight.shape=(out_features,in_features)`一致。这是文档书写习惯 vs 实际存储顺序的一个典型不一致案例。

### 3.4 指针offset:保证性能,不保证正确性

- **保证的是性能**:O(1)算术定位,零拷贝。
- **不保证正确性**:完全依赖"写入偏移公式"和"读取偏移公式"手工保持一致,没有任何格式层面的校验。一个公式写错,不会报错,只会静默读出错位的垃圾数据。C++可以用封装(把偏移公式只写一处,比如`Block`构造函数里)来降低这个风险,但"零拷贝、指针算术"这个底层机制本身不会因为用了class就自动变得更安全。

### 3.5 "layer"轴是C端序列化的人为产物,不是PyTorch tensor的真实形状

- 激活值`h`:`(B,T,C)`,在`for layer in self.layers`循环里被反复覆写,没有layer轴。
- 权重:`self.layers`是`nn.ModuleList`,每层是**独立Python对象**(`self.layers[0].attention.wq.weight`各自形状`(dim,dim)`),PyTorch从没把它们拼成一个带layer轴的大tensor。
- `run.c`注释里的`layer`轴,来自`export.py`把`n_layers`个独立小矩阵**首尾拼接**进一个文件的动作(`for layer in model.layers: serialize_fp32(...)`)——是C端为了用一个mmap指针+偏移量寻址,人为制造出来的轴。
- 唯一没有`layer`前缀的`token_embedding_table`/`rms_final_weight`,对应`model.py`里**不属于**`self.layers`、只在`Transformer`类里出现一次的字段(`self.tok_embeddings`、`self.norm`)。

---

## 4. `RunState` vs `TransformerWeights`:激活值 vs 权重

| | `TransformerWeights` | `RunState` |
|---|---|---|
| 内容 | 训练学到的、只读、固定的参数 | forward()过程中算出来的中间结果 |
| 每层几份 | `n_layers`份(拼接在一个大数组里) | **只有1份**,每层循环反复覆写 |
| 生命周期 | 从checkpoint加载后不变 | 一次forward调用内产生、消费、丢弃 |

**"current wave of activations"**:`x`/`xb`/`hb`等buffer只分配一份,`for l in 0..n_layers`循环每次都覆写同一块内存——像水波一样冲刷过去,不像权重那样n_layers份并存。

**"activation"术语辨析**:
- **activation function**(激活函数)= ReLU/SiLU/softmax这类具体非线性函数。
- **activation(s)**(激活值)= 前向传播中算出的任何中间张量,泛指"不是权重的东西"。
- `RunState`里大多数字段(`q`/`k`/`v`/`x`/`xb`/`xb2`/`logits`/两个cache)**都没有经过字面意义的激活函数**(纯线性变换/加法),但依然属于"activation"这个大类——判断标准是"计算出来的 vs 权重",不是"过没过非线性函数"。真正过了字面激活函数的只有`hb`(SiLU)和勉强算的`att`(softmax)。

**例外:`key_cache`/`value_cache`**——既有layer轴也有position轴,**只追加、不覆写**,因为attention需要回看所有历史位置的k/v。

**`att`的形状`(n_heads, seq_len)`**:存的是**分数(标量)**,不是向量,所以第二维是`seq_len`(历史位置数量)而非`head_size`(单头向量宽度)——两者是完全不相关的两个数(stories15M里`head_size=48`,`seq_len=256`)。

---

## 5. `run.c` 的工程实现细节

### 5.1 `read_checkpoint`/`mmap`:一种"裸序列化"

- **不是**带schema的序列化(JSON/Protobuf那种),而是`export.py`按固定顺序把header+权重原始字节写入文件,`run.c`按同样顺序reinterpret,零解析。
- **`mmap`的关键特点是"零拷贝+按需换页(demand paging)"**,不是"读的更快":
  - `mmap()`调用本身几乎不做I/O,只在虚拟地址空间登记映射。
  - 真正的磁盘读取发生在**第一次访问**某页时(缺页中断触发)。
  - 内存页**就是**页缓存本身,不会在你的堆里再拷贝一份。
- **与`fread+malloc`对比**(针对大模型,如26GB checkpoint):

| 维度 | `read`+`malloc` | `mmap` |
|---|---|---|
| 启动延迟 | 必须读完整个文件才能开始 | 立即返回,I/O分摊到后续访问 |
| 内存占用 | 页缓存+堆内存,双倍 | 只有一份 |
| 内存压力下行为 | dirty匿名页,驱逐需写swap | 干净只读页,可直接丢弃重新读 |
| 多进程共享 | 各自一份 | 共享同一份物理页 |

### 5.2 HDD场景下mmap反而可能更慢——权重文件的物理布局是关键

`memory_map_weights`的布局是"**按权重类型跨所有层**"整体分块(`[rms_att×6层][wq×6层][wk×6层]...`),但`forward()`的循环是**按层**遍历,每层都要在文件里"横跳"访问9个分散区域,访问完又跳回文件前部取下一层——这是拉锯式访问,不是顺序读。加上`matmul`会摸到**整个**权重矩阵(即使只算一个token),所以第一次`forward()`调用几乎要触碰整个权重文件,只是以"来回跳"的方式,不是顺序。**在HDD上,这种跳跃访问会打断内核的顺序预读(readahead)优化,可能导致大量寻道,反而比`read+malloc`一次性顺序读整个文件更慢**——这是"mmap更快"这个说法容易被过度泛化的地方,它的优势场景其实是SSD/热页缓存/多进程共享,不是任何介质下都更快。

### 5.3 `run.c`没有batched prefill

`generate()`的循环**每次只调用`forward()`处理一个token**,即使是"消化prompt"阶段也是逐token调用、只是强制把采样结果替换成已知的下一个prompt token:

```c
while (pos < steps) {
    float* logits = forward(transformer, token, pos);   // 一次只处理一个token
    next = (pos < num_prompt_tokens - 1) ? prompt_tokens[pos+1] : sample(sampler, logits);
    ...
}
```

这跟生产级LLM推理(vLLM等)"prompt整体batch过一次算出全部KV"的prefill优化不同——`run.c`为了700行的极简目标,牺牲了这个优化。

---

## 6. nanoGPT(`gpt-dev.ipynb`) vs llama2.c 全流程对照表

| # | 阶段 | `gpt-dev.ipynb` | `train.py`/`model.py` |
|---|---|---|---|
| 1 | 数据源 | Tiny Shakespeare,字符级 | TinyStories,BPE |
| 2 | Tokenizer | 手写`stoi`/`itos` | `sentencepiece`训练的BPE |
| 3 | 位置编码 | 绝对位置embedding表 | RoPE |
| 4 | 单头attention | 独立`Head`对象 | 合并大矩阵+reshape |
| 5 | 归一化 | LayerNorm | RMSNorm |
| 6 | FFN | 2层ReLU,4×展宽 | SwiGLU 3矩阵,≈2.67×展宽 |
| 7 | 输出头 | 独立`lm_head` | 与embedding权重共享(weight tying) |
| 8 | 优化器 | 全部参数一视同仁 | 按维度分组decay(2D+权重decay,1D不decay) |
| 9 | 学习率 | 固定 | warmup+余弦衰减 |
| 10 | 训练粒度 | 每步都更新 | 梯度累积(`gradient_accumulation_steps`) |
| 11 | 混合精度/编译/DDP | 无 | `bfloat16`+`torch.compile`+`DDP` |
| 12 | 推理生成 | 无KV cache,朴素重算 | `run.c`用KV cache,增量解码 |

---

## 7. 训练数据管道(`tinystories.py`)

### 7.1 三个阶段

1. **`download()`**:下载解压TinyStories为50个`.json` shard。
2. **`train_vocab(vocab_size)`**:**可选**,只有`vocab_source="custom"`时才需要——用`SentencePieceTrainer`在语料上**训练**一套新的BPE子词规则,vocab_size是**设定的目标**,不是数出来的。默认`vocab_source="llama2"`时**跳过这一步**,直接用Meta官方`tokenizer.model`(32000 token)。
3. **`pretokenize(vocab_size)`**:调用`process_shard`把每个shard的故事文本编码成token id,写成`dataXX.bin`。

### 7.2 `process_shard`:并行处理50个shard

```python
fun = partial(process_shard, vocab_size=vocab_size)   # 只是凑参数个数,给executor.map用
with ProcessPoolExecutor() as executor:
    executor.map(fun, enumerate(shard_filenames))       # 真正的并行在这里(多进程绕过GIL)
```

- `functools.partial`只是"预先绑定参数",**跟并行无关**;真正的并行来自`ProcessPoolExecutor`(多进程,绕开Python GIL,适合CPU密集型任务)。
- `enumerate(shard_filenames)`生成`(0,path0),(1,path1),...`——这个编号是`enumerate`动态生成的,不是文件名自带的。
- `tqdm(data, position=shard_id)`里的`position`只是控制**多个并行进度条各画在终端哪一行**,纯UI效果,跟数据处理逻辑无关。
- 一个shard的`.json`内部是**很多条**故事组成的list,内层`for example in data`遍历的是"一个shard里的所有故事",不是"50个shard"这层(那层在`executor.map`外层)。
- 每条故事编码时`enc.encode(text, bos=True, eos=False)`——**只加BOS,不加EOS**。50个`.json`→50个`.bin`,一一对应(`shard.replace(".json",".bin")`)。

### 7.3 `PretokDataset`:对应nanoGPT的`get_batch()`

```python
m = np.memmap(shard, dtype=np.uint16, mode="r")     # 又是mmap!跟run.c读权重同一手法
num_batches = len(m) // self.max_seq_len - 1          # 变量名有误导性,其实是"能切出多少个样本",不是DataLoader意义的batch数
ixs = list(range(num_batches)); rng.shuffle(ixs)
for ix in ixs:
    start = ix * self.max_seq_len
    end = start + self.max_seq_len + 1                # 多取1个token,是为了同时切出x和y
    chunk = torch.from_numpy((m[start:end]).astype(np.int64))
    x = chunk[:-1]   # 长度 = max_seq_len
    y = chunk[1:]    # 长度 = max_seq_len(和x等长,只是错位1位,不是"多1个token")
    yield x, y
```

| | nanoGPT `get_batch()` | `PretokDataset` |
|---|---|---|
| 采样方式 | 完全随机起点(允许重叠) | 切成不重叠固定块,**打乱块的顺序** |
| 底层存储 | 整个数据集常驻内存 | `np.memmap`懒加载,只有`.astype()`那步才真正拷贝进内存 |

**关键点:`max_seq_len`切分对BOS(`<s>`)完全"视而不见"**——纯粹按固定长度机械切片,不关心切出来的chunk是不是跨越了故事边界。一个训练样本完全可能是"故事A结尾+BOS+故事B开头"拼在一起,模型要自己从BOS这个特殊token学会"这里是新上下文的开始"。

### 7.4 `Task.iter_batches`:Python工程模式集合

```python
class Task:
    @staticmethod
    def iter_batches(batch_size, device, num_workers=0, **dataset_kwargs):
        ds = PretokDataset(**dataset_kwargs)
        dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, pin_memory=True, num_workers=num_workers)
        for x, y in dl:
            yield x.to(device, non_blocking=True), y.to(device, non_blocking=True)
```

- **`@staticmethod`**:不需要`self`,`Task`是纯粹的"命名空间类"(不是GoF工厂模式),从未被实例化,只是把函数组织在一个有意义的名字下。
- **`**dataset_kwargs`**:关键字变长参数,用来**透传**——`iter_batches`不用把`PretokDataset`需要的`split`/`max_seq_len`等参数名再抄一遍,直接原样转发,DRY原则。
- **`partial`在这里的用途和`tinystories.py`那次不同**:那次是"凑参数个数给`executor.map`用";这次纯粹是"把基本不变的配置提前绑好,只留`split`每次变化"。
- `DataLoader`自动把单条`(T,)`样本stack成`(B,T)`,`num_workers`多进程并行预取,`pin_memory=True`见下节。

---

## 8. Tokenizer 细节(`tokenizer.py`)

### 8.1 `tokenizer.bin` ≠ 50个`dataXX.bin`的打包!两者完全不同,依赖方向也相反

| | `dataXX.bin`(50个) | `tokenizer.bin`(1个) |
|---|---|---|
| 内容 | **训练数据**——故事编码后的token id序列 | **词表本身**——每个id对应的字符串+分数 |
| 产生方式 | `process_shard()`调用`enc.encode()` | `tokenizer.py`的`export()`,转换自`tokenizer.model` |
| 依赖关系 | **依赖**`tokenizer.model`(先有词表才能编码) | 不依赖任何`dataXX.bin` |

```
tokenizer.model(Meta预训练,一份) --export()--> tokenizer.bin(给run.c用)
                ↓ 被process_shard()使用
原始故事文本(.json) --encode--> dataXX.bin(50个)
```

### 8.2 `Tokenizer.encode()`只是薄包装,不是重新实现BPE

```python
def encode(self, s, bos, eos):
    t = self.sp_model.encode(s)      # 真正的BPE分词,SentencePieceProcessor自带
    if bos: t = [self.bos_id] + t     # 这里才是自己加的逻辑
    if eos: t = t + [self.eos_id]
    return t
```

包一层的目的是让Python端和`run.c`手写的C版本`encode(bos,eos,...)`**接口一致**,不是sentencepiece缺功能。

### 8.3 `export()`:byte-for-byte布局必须与`run.c`的`build_tokenizer`严格对齐

```
[header: max_token_length (4字节int)]
[token0: score(4B float) + len0(4B int) + 内容(len0字节)]
[token1: score(4B float) + len1(4B int) + 内容(len1字节)]
...
```

变长记录格式(跟权重那种固定stride不同),`run.c`必须**顺序**读,不能像权重那样用乘法直接跳到任意位置。

### 8.4 BOS/EOS:保留的特殊哨兵id,不是文本内容

- 跟`\n`/`\r`类比:角色类似(都当分隔符用),但机制不同——`\n`是**内容**(文本里本来就有的普通字符),BOS/EOS是**词表里专门保留、不对应任何真实文字的id**,正常文本编码不会自然产生它们,只能被`encode()`人为插入。
- **不同词表的BOS/EOS id不同**(Llama2是`<s>`=1,`</s>`=2),这是每个tokenizer自己的设计,没有统一标准。权威来源是`sp_model.bos_id()`这个API查询(读的是`.model`文件内嵌的元数据),不是外部文档。
- **实际用途:在拼接后完全同质的token id流里充当"故事边界标记"**——`process_shard`给每条故事开头加BOS(不加EOS),后续`avg_seq_len = all_tokens.size / (all_tokens==1).sum()`就是靠数"1"出现次数反推有多少条故事。

### 8.5 每个BPE词表的token都需要"分数"——这是算法结构性要求,不是Llama专属设计

`run.c`手写的BPE合并循环:

```c
for (int i=0; i < *n_tokens-1; i++) {
    int id = str_lookup(...);
    if (id != -1 && t->vocab_scores[id] > best_score) {   // 用分数决定优先合并哪一对
        best_score = t->vocab_scores[id]; best_idx = i;
    }
}
```

BPE每轮要在多个"可合并的相邻对"里选一个先合并,**没有分数就没法裁决优先级**,算法根本跑不起来——这是BPE贪心合并算法的结构性需求,不同实现里分数的具体计算方式(频率/log概率/合并顺序)可能不同,但"每个token必须有优先级"这件事是共通的。

---

## 9. `pin_memory` / `non_blocking`:不是公式,是真实的硬件约束

### 9.1 根源问题:CPU虚拟内存可以随时挪位置,GPU的DMA需要"钉死不动"的物理地址

- 普通(可分页)内存的虚拟地址→物理地址映射,操作系统随时可能改变(swap、内存整理)。
- GPU的DMA引擎直接按物理地址读写,不经过CPU——如果传输过程中物理地址被换出/挪动,DMA会读到错误数据。

### 9.2 "pinned"/锁页内存的不变量:虚拟地址到物理地址的映射**冻结不变**

这是DMA能安全直接读写这块内存的前提,不是性能优化技巧,是正确性要求。

### 9.3 不锁页会发生什么——CUDA驱动偷偷做了一次隐藏的同步拷贝

```
普通内存 → CUDA驱动先同步拷贝到内部锁页中转缓冲区(阻塞!) → 再异步DMA到显存
```

`non_blocking=True`如果源内存不是锁页的,会**静默退化**成同步拷贝,不报错,只是"non_blocking"这个提示不生效。

### 9.4 `DataLoader(pin_memory=True)`的作用

worker进程产出的tensor默认是普通内存,`pin_memory=True`让`DataLoader`在交给主进程前,额外拷贝一次到锁页内存——用一次确定的CPU开销,换取后面`.to(device, non_blocking=True)`能**真正异步、能与GPU计算重叠**的资格。

### 9.5 具体重叠点(`train.py`)

```python
with ctx:
    logits = model(X, Y)              # GPU在算forward
    loss = ... / gradient_accumulation_steps
X, Y = next(train_batch_iter)         # 如果数据锁页,这里是真异步,不用等GPU算完
scaler.scale(loss).backward()
```

意图:GPU算当前batch的同时,CPU应该已经在准备+搬运下一个batch——这个"同时"能否兑现,完全取决于`pin_memory`有没有生效。

---

## 10. `configurator.py`:没有`main()`/`argparse`,靠`exec`就地改全局变量

### 10.1 Karpathy的原话——不是简单的"不喜欢",是"明知丑陋但主动取舍"

```python
"""
Poor Man's Configurator. Probably a terrible idea.
...
I know people are not going to love this, I just really dislike configuration
complexity and having to prepend config. to every single variable.
"""
```

他自己承认这大概率是个"糟糕的主意",但**更讨厌"每次访问配置都要写`config.xxx`前缀"这件事**,主动选择了这个hack,用架构上的不干净换取`train.py`正文里所有超参数都能直接裸写`batch_size`而不是`config.batch_size`。**不是为了"模块化、干净"**——如果追求模块化/干净,用`argparse`+`dataclass`反而更合适;这里牺牲的恰恰是配置机制本身的规范性。

### 10.2 机制拆解

```python
config_keys = [k for k, v in globals().items()
               if not k.startswith("_") and isinstance(v, (int, float, bool, str))]
exec(open("configurator.py").read())     # 关键hack
config = {k: globals()[k] for k in config_keys}
```

- `config_keys`:扫一遍`train.py`当前的全局变量,挑出"简单类型"的那些(即开头那一堆超参数),排除函数/模块等复杂对象,留作后面日志记录用。
- **`exec()`重要纠正**:Python内建函数`exec()`跟C/POSIX的`exec`系列系统调用(`execve`等)**完全不是一回事**,只是同名。POSIX的`exec`是"用新程序镜像替换当前进程",涉及进程/内存镜像层面的操作;Python的`exec()`**不启动任何新进程或线程**,只是把一段字符串当Python代码,在当前解释器、当前(或指定)命名空间里**当场编译执行**——效果上约等于把这段代码原样写在调用处,但机制上是"运行时动态执行一段字符串",不是C的`#include`那种编译前文本替换,也绝非进程级操作。
- 因为这次`exec()`没有传独立命名空间,它默认就在`train.py`自己的全局作用域里跑,所以`configurator.py`内部任何`globals()[key] = value`,改的就是`train.py`自己的全局变量,如同代码被直接拼贴在`exec`那一行。

### 10.3 `configurator.py`内部:`sys.argv`解析

```python
for arg in sys.argv[1:]:
    if '=' not in arg:
        exec(open(arg).read())          # 当成另一个配置文件,整个exec进来
    else:
        key, val = arg[2:].split('=')   # --batch_size=32 这种
        if key in globals():             # 必须是已存在的全局变量,防止手滑创建新变量
            attempt = literal_eval(val)   # 字符串"32"解析成真正的Python int
            assert type(attempt) == type(globals()[key])   # 类型必须匹配
            globals()[key] = attempt
```

- `sys`是Python处理系统交互的标准库,`sys.argv`类似C的`argv[]`(字符串列表),但没有单独的`argc`(Python列表自带`len()`)。
- **`sys.argv[0]`是脚本文件名`"train.py"`,不是`"python"`本身**——`python`解释器不会出现在`argv`里,道理类似C里"argv[0]是被执行的程序自己",这里"被执行的程序"从Python视角看就是这个`.py`脚本。
- `python train.py --batch_size=256`时,`sys.argv[1:]`就是`["--batch_size=256"]`,被解析成`key="batch_size", val="256"`,覆盖`train.py`里预设的`batch_size = 128`。
- **实测印证这套方案的脆弱性**:`python train.py -h`会崩溃(exit code 1)——因为没有`argparse`那种`--help`处理,`-h`不含`=`,被当成配置文件路径,`open("-h")`找不到文件直接抛异常。

---

## 11. `model.py` 的 `ModelArgs`:`@dataclass` + "Llama 7B默认值"的真实含义

```python
@dataclass
class ModelArgs:
    # default hyperparameters for the Llama 7B model
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    vocab_size: int = 32000
    max_seq_len: int = 2048
    ...
```

### 11.1 "Llama 7B默认值"不是随手示例,是为了让这份代码能装下Meta官方真实模型

`dim=4096, n_layers=32, n_heads=32, vocab_size=32000, max_seq_len=2048`**就是Meta官方LLaMA 7B的真实架构参数**。README明确写了"架构与Meta的Llama 2完全一致,可以直接加载、推理Meta发布的真实模型"(对应`export.py`的`--meta-llama`参数)。所以这些默认值的意义是:**`ModelArgs()`不传参数时,直接就是一份能装下真实7B checkpoint的正确配置**,不是"随便写个例子"。

- 在`train.py`训练TinyStories这条路径上,这些默认值**从未真正生效**——`model_args = dict(dim=dim, n_layers=n_layers, ...)`把`train.py`自己的全局变量(288/6/6,给stories15M用)逐字段显式传入,`ModelArgs(**model_args)`时7B默认值全部被覆盖。
- 只有在某处构造`ModelArgs()`却没传全部字段时,7B默认值才会真正起作用(比如脚本外快速探索、只想改一两个字段)。

### 11.2 `@dataclass` 和 `@staticmethod`:都是"减少样板代码"的Python惯用法,但解决不同问题

| | `@staticmethod` | `@dataclass` |
|---|---|---|
| 改变什么 | 方法的**调用约定**(不注入`self`) | **自动生成**`__init__`/`__repr__`/`__eq__` |
| 不用时要手写什么 | 无实质差别 | 得手写`def __init__(self, dim=4096, ...): self.dim=dim; ...`,每个字段重复三遍 |

`@dataclass`让你只写"字段名:类型=默认值"就自动生成构造函数,`ModelArgs(**model_args)`能正确工作,靠的正是这个自动生成的`__init__`按字段名匹配关键字参数。

---

## 12. `nn.Embedding`:可学习参数到底存在哪,以及"tensor vs list"的本质区别

### 12.1 `nn.Embedding`就是一张查找表,数据存在`.weight`这个普通属性里

```python
>>> embedding = nn.Embedding(10, 3)   # 10行(vocab_size)×3列(embedding_dim)的表格
>>> embedding.weight
Parameter containing:
tensor([[ 1.0000,  1.0000,  1.0000],
        [-0.7895, -0.7089, -0.0364],
        [ 0.6778,  0.5803,  0.2678]], requires_grad=True)
```

`num_embeddings=10`→表格10行,`embedding_dim=3`→每行3个数,一开始随机初始化。**这些数字就是一个普通的`(10,3)`张量**,存在`embedding.weight`这个属性里——跟`obj.name`一样,是最朴素的属性访问,没有魔法。

`embedding(input)`做的事情就是"查表":`input`里每个整数是"行号",输出就是把对应那一行的向量抄出来。对`model.py`里`self.tok_embeddings = nn.Embedding(params.vocab_size, params.dim)`(stories15M是`(32000,288)`)来说,`h = self.tok_embeddings(tokens)`就是把`(B,T)`形状的token id,查表变成`(B,T,288)`的向量。

**这跟`run.c`里的写法是同一件事,只是换了层皮**:

```c
float* content_row = w->token_embedding_table + token * dim;   // C:自己手写偏移公式做查表
memcpy(x, content_row, dim*sizeof(*x));
```

### 12.2 参数怎么"被记住"能自动训练——`nn.Module`重写的`__setattr__`,像一本隐形记事本

- `nn.Parameter`是打了特殊标记的张量,标记含义是"我是可学习的"。
- `nn.Module`(`Embedding`、`Transformer`等的共同父类)规定:**只要你把一个`nn.Parameter`赋值成`self`的属性,就会被自动记进这个模块内部的`_parameters`字典**;如果赋值的是另一个`nn.Module`(比如把`Embedding`对象赋给`Transformer`的属性),则记进`_modules`字典。
- 整个模型因此形成一棵树:`Transformer`→`tok_embeddings`(Embedding)→`weight`(真正的`(32000,288)`张量)。`model.parameters()`/`model.state_dict()`只是**递归遍历这棵树**,自动收集树上所有登记过的参数,生成`tok_embeddings.weight`、`layers.0.attention.wq.weight`这类带路径的名字——不需要手动一个个列出来。
- **触发"记一笔"的关键是"赋的值是不是`nn.Parameter`/`nn.Module`类型"**,不是"有没有赋值给`self`"这个动作本身——如果你写`self.my_table = torch.randn(5,3)`(普通张量,不是`nn.Parameter`),不会被记进`_parameters`,训练时不会被优化器更新。

### 12.3 Tensor不是list——表面可以嵌套list构造,但底层永远是"一整块连续内存"

```python
>>> input = torch.tensor([[1,2,4,5],[4,3,2,9]])
>>> input.shape
torch.Size([2, 4])   # 对应(B,T)=(2,4)
>>> embedding(input).shape
torch.Size([2, 4, 3])  # 每个token id被换成对应的3维向量,变成(B,T,C)
```

| | Python `list` | `torch.Tensor` |
|---|---|---|
| 内存布局 | 一堆指针,每个指向别处一个独立对象,可混装不同类型 | **一整块连续内存**,同一种类型的原始数字,没有"指针指向别处" |
| 多维怎么表达 | 靠list嵌套list这个**真实存在**的结构 | 靠flat内存 + shape/stride公式(offset = $i_1\cdot d_2\cdots+i_2\cdots$),跟嵌套结构无关 |
| 构造语法里的嵌套 | 就是真实结构本身 | 只是给`torch.tensor()`看的语法糖,造出来之后嵌套就"拉平"消失了 |
| `x[i]`取到的是什么 | 一个**本来就独立存在**的对象(自己的内存,外层只是存了个指针) | 一个新计算出来的**view**——共享同一块底层内存,只是换了份"从哪个offset开始、按什么形状解读"的元数据,没有拷贝 |

`torch.tensor([[1,2,4,5],[4,3,2,9]])`这个`(2,4)`张量,底层就是一整块内存`[1,2,4,5,4,3,2,9]`加上"形状是`(2,4)`"这份元数据——`input[0,2]`取到`4`,本质是按`offset=0*4+2=2`去这块flat内存取第2个位置的值,跟`run.c`里`w[i*n+j]`、`l*dim*dim`是**同一套底层原理**。这也是为什么`tensor[i]`改了会影响原数据(共享内存的view),而`list[i]`改了通常不会牵连外层(除非本来就共享引用)——两者"看起来都能用`[i]`取子结构",但语义完全不同。

---

## 13. `nn.Module`的注册机制:`__setattr__`/`__getattr__`/`__call__` 三个独立的Python magic method接力完成

### 13.1 普通属性赋值的默认行为——`__dict__`

```python
self.x = 5   # 默认等价于 self.__dict__['x'] = 5
```

任何Python对象默认都有一个`__dict__`,存自己的普通属性。

### 13.2 `__setattr__`——可以被重写的"写"钩子

任何类都可以重写`__setattr__(self, name, value)`,重写后**每一次**`obj.attr = value`都会先经过这个方法,而不是直接进`__dict__`。最小验证:

```python
class Watched:
    def __setattr__(self, name, value):
        print(f"有人想设置 {name} = {value!r}")
        object.__setattr__(self, name, value)   # 真正存下来,靠调用最原始的默认行为

w = Watched()
w.x = 5   # 打印:有人想设置 x = 5
```

`nn.Module`重写的`__setattr__`(简化版核心逻辑):

```python
def __setattr__(self, name, value):
    if isinstance(value, Parameter):
        self._parameters[name] = value      # 是参数 -> 存进_parameters,不进__dict__
    elif isinstance(value, Module):
        self._modules[name] = value          # 是子模块 -> 存进_modules,不进__dict__
    else:
        object.__setattr__(self, name, value) # 其它普通值 -> 才走进__dict__
```

**实测验证**(`t.foo = emb`,`emb`是`nn.Embedding`实例):

```python
>>> 'foo' in t.__dict__
False
>>> 'foo' in t._modules
True
```

**关键纠正点**:`nn.Parameter`/`nn.Module`类型的值**根本不会进`__dict__`**,而是被专门路由到`_parameters`/`_modules`——不是"先进`__dict__`再被记一笔",是直接绕开`__dict__`。`super().__init__()`必须在子类`__init__`第一行调用,就是因为它负责创建空的`_parameters`/`_modules`字典,没有这一步,上面的`__setattr__`试图访问`self._parameters`会直接报错。

### 13.3 `__getattr__`——"读"的兜底钩子,只在默认查找失败时才触发

因为`nn.Parameter`/`nn.Module`不进`__dict__`,正常的属性读取(`self.tok_embeddings`)在`__dict__`里会找不到。`nn.Module`额外重写了`__getattr__`(注意:这是完全独立于`__setattr__`的另一个方法):

```python
def __getattr__(self, name):
    # Python的规则:只有"常规方式在__dict__/类属性里都找不到"时,才会调用这个方法兜底
    if name in self._parameters: return self._parameters[name]
    if name in self._modules: return self._modules[name]
    raise AttributeError(...)
```

**实测验证**(`t._modules['foo']`和`emb`是同一个对象,不是拷贝):

```python
>>> t._modules['foo']._parameters['weight']
Parameter containing: tensor([[ 0.1395, -1.5587, -0.6135], ...], requires_grad=True)
>>> emb.weight
Parameter containing: tensor([[ 0.1395, -1.5587, -0.6135], ...], requires_grad=True)  # 完全相同
```

两条路径(`t._modules['foo']._parameters['weight']`手动模拟查找 vs `emb.weight`触发`__getattr__`自动查找)得到同一份数据,因为`self.foo = emb`存进`_modules`的是**引用**,不是复制。

### 13.4 `__call__`——让对象可以像函数一样被`()`调用,又是第三个独立机制

`self.tok_embeddings(tokens)`里的`(tokens)`,触发的是`nn.Module.__call__`(大致是`return self.forward(*args)`外加一些hook),内部再转发到`Embedding.forward(tokens)`。

**完整链路**:`self.tok_embeddings = nn.Embedding(...)`(写,`__setattr__`拦截存进`_modules`)→ `self.tok_embeddings`(读,`__getattr__`从`_modules`找回来)→ `(tokens)`(调用,`__call__`转发到`forward`)——三个独立的Python magic method接力完成,不是一个机制。

### 13.5 关键纠正:`h`不被追踪/更新,原因是它从未经过`self.xxx=`,不是因为它叫"hidden"

```python
def forward(self, tokens, targets=None):
    h = self.tok_embeddings(tokens)   # 这是 h = ...,普通局部变量赋值,不是 self.h = ...
```

- `__setattr__`只在`obj.attr = value`(属性赋值)时触发,`h = ...`是**局部变量赋值**,压根不会触发`__setattr__`——不是"检查了发现不是Parameter所以被排除",是**这个检查机制从未被触发过**。
- **"hidden"这个名字的来源是深度学习传统术语**("隐藏层":输入层和输出层之间、不直接暴露给外部的中间表示),跟"是否被`_parameters`记录、是否被optimizer更新、是否被存进checkpoint"**没有因果关系**——这是两个完全独立的维度。反证:`tok_embeddings.weight`会被更新保存,但从不叫"hidden";`att`/`hb`等其它activation也不被更新保存,但也不专门叫"hidden"。
- 真正决定"要不要被追踪"的,只有一条规则:**赋值给`self`的某个属性、且这个值的类型是`nn.Parameter`(或`nn.Module`)**。若假设写成`self.h = 普通tensor`,由于普通tensor不是`nn.Parameter`,会走`else`分支进`__dict__`,但依然不会被`optimizer`更新(因为`named_parameters()`只收集`_parameters`/`_modules`树,不看`__dict__`)。

### 13.6 精确一处:真正被更新的是叶子节点的`_parameters`,不是`_modules`这层字典本身

`_modules["foo"]`存的是**整个Embedding对象**;这个对象自己内部还有一份`_parameters`,里面才是真正的`weight`张量。反向传播/`optimizer.step()`改动数值的,永远是`t._modules["foo"]._parameters["weight"]`这个具体张量,`_modules`/`_parameters`本身只是**索引结构(树的节点)**,不是被更新的对象。

---

## 14. RoPE 深入:PyTorch侧实现(`model.py`)+ 数学原理 + 具体算例

这一节是对第2.2节RoPE内容的深入补充,对着`model.py`里`precompute_freqs_cis`/`apply_rotary_emb`/`register_buffer`真实代码,把"为什么用旋转"讲到数学证明层面,并用一个可以手算的小例子把"多频率"这件事钉死。

### 14.1 `register_buffer`是第三种登记方式,同样不出现在`__dict__`里

```python
freqs_cos, freqs_sin = precompute_freqs_cis(self.params.dim // self.params.n_heads, self.params.max_seq_len)
self.register_buffer("freqs_cos", freqs_cos, persistent=False)
self.register_buffer("freqs_sin", freqs_sin, persistent=False)
```

回顾第13节的`_parameters`/`_modules`,`register_buffer`存的是**第三个独立字典`_buffers`**——**同样不会出现在`__dict__`里**(容易误以为"随便一个继承`nn.Module`的属性都能从`__dict__`查到",这是不对的;`_parameters`/`_modules`/`_buffers`这三类都被专门排除在`__dict__`之外)。验证:

```python
>>> 'mask' in t.__dict__
False
>>> 'mask' in t._buffers
True
```

`nn.Parameter` vs `register_buffer`的关键区别:

| | `nn.Parameter`(比如`tok_embeddings.weight`) | `register_buffer`(比如`freqs_cos`) |
|---|---|---|
| 会不会被optimizer更新 | 会,`named_parameters()`能收集到 | **不会**,`parameters()`收集不到 |
| 会不会跟`.to(device)`走 | 会 | 会(这也是为什么不能用普通属性存,普通属性不会自动搬设备) |
| 会不会存进`state_dict()` | 会 | 这里`persistent=False`→**明确设成不存**,因为`freqs_cos`随时能用`(head_dim,max_seq_len,theta)`重新算出来,没必要占checkpoint体积 |
| 为什么需要显式调用注册 | 类型是`nn.Parameter`,`__setattr__`里`isinstance`判断自动路由 | 普通`Tensor`光看类型无法区分"该不该是buffer",必须手动调用`register_buffer`明确表态 |

### 14.2 位置编码方式和causal mask是两件独立的事

绝对位置编码、RoPE,两者都要配合causal mask(`self.mask`的上三角`-inf`,或`is_causal=True`)才能保证"不看未来"——causal mask解决"允许看谁",位置编码方式解决"怎么让模型知道位置关系",这是两条独立的设计决策,不要混在一起理解。

### 14.3 数学核心:为什么"旋转"能让attention score只依赖相对距离

**几何直觉**:旋转矩阵$R(\theta)=\begin{pmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{pmatrix}$只改变一个二维向量的**朝向**,不改变它的**长度**(正交变换的定义性质)。

**核心恒等式**(旋转矩阵的复合性质):

$$R(\alpha)^T R(\beta) = R(\beta-\alpha)$$

(先转$\alpha$再转$\beta$的复合效果等于直接转$\alpha+\beta$;转置$R(\alpha)^T$等价于反着转$R(-\alpha)$。)

**推导**:位置$m$的query先转$m\theta$得到$q'=R(m\theta)q$,位置$n$的key转$n\theta$得到$k'=R(n\theta)k$,两者点积:

$$q'\cdot k' = q^T R(m\theta)^T R(n\theta)k = q^T R\big((n-m)\theta\big)k$$

**结果只剩$(n-m)$,绝对位置$m,n$本身从公式里消失了**——这是"attention score只依赖相对距离"的**代数证明**,不是拍脑袋设计的规律。

**对比绝对位置编码**:$x_m=\text{tok}_m+\text{pos}_m$,点积$q\cdot k$展开是"内容·内容 + 内容·位置 + 位置·内容 + 位置·位置"四项交叉相加,**没有干净的数学结构能保证"只依赖相对距离"**,模型只能在训练里慢慢近似学出类似的规律,不是架构上写死的保证。

### 14.4 RoPE的额外好处(不只是"不用参与梯度更新")

| 好处 | 原因 |
|---|---|
| 数学上**保证**相对位置性质,不是训练近似出来的 | 见14.3的代数推导 |
| 长度外推能力更强 | 角度=位置×频率是连续函数,遇到训练时没见过的位置也能算出合理角度;绝对位置embedding是固定行数的表,超出行数直接没法处理 |
| 不破坏q/k的模长语义 | 旋转是正交变换,不改变$\lVert q\rVert$/$\lVert k\rVert$,只改变朝向;绝对位置是加法,会直接改变模长和方向,和内容信息搅在一起 |
| 多频率同时编码"细粒度"和"粗粒度"位置关系 | 见14.5的具体算例 |

### 14.5 具体算例:`head_dim=4`(2对频率),4个位置,手算旋转过程

```python
>>> freqs = 1.0 / (10000 ** (torch.arange(0,4,2) / 4))
>>> freqs
tensor([1.0000, 0.0100])          # 频率0=1.0(快),频率1=0.01(慢)
>>> t = torch.tensor([0,1,2,3])
>>> freqs = torch.outer(t, freqs)
tensor([[0.0000, 0.0000],
        [1.0000, 0.0100],
        [2.0000, 0.0200],
        [3.0000, 0.0300]])
>>> freqs_cos = torch.cos(freqs)
tensor([[ 1.0000,  1.0000],
        [ 0.5403,  0.9999],
        [-0.4161,  0.9998],
        [-0.9900,  0.9996]])
>>> freqs_sin = torch.sin(freqs)
tensor([[0.0000, 0.0000],
        [0.8415, 0.0100],
        [0.9093, 0.0200],
        [0.1411, 0.0300]])
```

**关键澄清(容易搞混的点)**:`q=[1,0,1,0]`是**一个token、坐在某个位置上**的query向量本身的4个数(`head_dim=4`),**不是"4个不同位置的token id"**——"位置"和"q向量内部的维度"是两条完全独立的轴:
- "位置"决定去`freqs_cos`/`freqs_sin`表里查**第几行**。
- `head_dim`决定`q`自己被拆成**几对**、每对配**第几列**(拆分方式固定,不随位置变)。

假设这个token坐在位置2,取表的第2行:`freqs_cos[2]=[-0.4161, 0.9998]`,`freqs_sin[2]=[0.9093, 0.0200]`。

**配对规则(容易出错的地方)**:必须是**同一个频率自己的cos和sin配一对**,不是"两个频率的cos配一对、sin配另一对":

| | 频率0(快)在位置2的`(cos,sin)` | 频率1(慢)在位置2的`(cos,sin)` |
|---|---|---|
| 正确配对 | `(-0.4161, 0.9093)` | `(0.9998, 0.0200)` |

`q`拆成2对:第0对`(q0,q1)=(1,0)`用频率0,第1对`(q2,q3)=(1,0)`用频率1:

$$\text{第0对}:\begin{pmatrix}-0.4161&-0.9093\\0.9093&-0.4161\end{pmatrix}\begin{pmatrix}1\\0\end{pmatrix}=\begin{pmatrix}-0.4161\\0.9093\end{pmatrix}$$

$$\text{第1对}:\begin{pmatrix}0.9998&-0.0200\\0.0200&0.9998\end{pmatrix}\begin{pmatrix}1\\0\end{pmatrix}=\begin{pmatrix}0.9998\\0.0200\end{pmatrix}$$

拼回4维:`q`从`[1,0,1,0]`变成`[-0.4161, 0.9093, 0.9998, 0.0200]`。

**高频/低频的具体体现**:同一个位置(2),第0对(频率1.0)转了2.0弧度(约114.6°,朝向变化很大),第1对(频率0.01)只转了0.02弧度(约1.15°,几乎没变)——**高频对相邻位置的细微差异敏感,低频对只有隔很远的位置才会有明显差异**,类似二进制多个bit位同时表达不同数量级的信息。

### 14.6 最核心的一句话总结

**位置信息在"建频率表"(`torch.outer(t, freqs)`)这一步就已经烘焙进`freqs_cos`/`freqs_sin`里了**——`apply_rotary_emb`里的旋转公式本身是通用的、不知道"位置"这个概念的纯数学运算,它只是老实地拿"查表查出来的某一行cos/sin"去转`q`/`k`。`register_buffer`存的正是这张"提前算好、位置信息已经编码在内"的表,之后每次forward只是**查表复用**,不需要重新计算。

---

## 15. `Transformer.forward`里两个容易忽略的细节:切片 vs 查表、`__call__`到`forward`的转发

### 15.1 `freqs_cos[:seqlen]`是**切片(slice)**,不是像`token_embeddings`那样的**任意下标查表(gather)**

```python
h = self.tok_embeddings(tokens)          # gather:tokens里的id可以是任意值、任意顺序、可重复
freqs_cos = self.freqs_cos[:seqlen]      # slice:永远是"第0行到第seqlen-1行"这一段连续区间
```

| | `tok_embeddings(tokens)` | `freqs_cos[:seqlen]` |
|---|---|---|
| 访问方式 | gather——下标由`tokens`里的值决定,可以是`0`到`vocab_size-1`任意值 | slice——固定取前`seqlen`行,顺序连续 |
| 为什么能这样简化 | token id本来就是任意的,必须真正按值查 | 这次forward处理的这批token,默认就是"从位置0开始连续排列"的,所以"第i个token对应第i行"是固定死的映射,直接切片就够 |

**对比`run.c`**:`run.c`显式维护`pos`变量,因为它是逐token增量生成(KV cache已经攒了N个,新token的位置就是N,不是从0开始)。`model.py`这边`forward()`(训练和`generate()`都一样)**每次都是把当前这整段序列从头到尾重新完整算一遍**(注释里也写了"没有KV cache"),所以"这批token的位置"永远是"从0数到seqlen-1",不需要单独维护一个"起始位置"变量,切片`[:seqlen]`天然对应。

### 15.2 `layer(h, freqs_cos, freqs_sin)`——`__call__`是Python语言机制,但"转发到`forward`"是`nn.Module`自己的约定

```python
for layer in self.layers:
    h = layer(h, freqs_cos, freqs_sin)   # 触发 layer.__call__(...)
```

拆成两层看,不要混在一起:

| 层次 | 谁负责 | 内容 |
|---|---|---|
| **通用机制**:对象加`()`能不能被调用 | Python语言本身 | 任何类只要定义了`__call__`这个magic method,实例就能像函数一样被调用——跟PyTorch无关,纯语言特性 |
| **具体约定**:调用后去执行一个叫`forward`的方法 | `nn.Module`自己的设计 | `__call__`的实现内部选择调用`self.forward(...)`(外加一些hook),这是PyTorch框架约定,Python的`__call__`协议本身不要求方法必须叫`forward` |

**纠正一个容易想错的点**:"如果`TransformerBlock`没有定义`forward`,应该没办法调用"——**不对,是能调用,但调用后会在运行时报错**。因为`nn.Module`基类自己提供了一个占位版本:

```python
class Module:
    def forward(self, *input):
        raise NotImplementedError(f'Module [{type(self).__name__}] is missing the required "forward" function')
```

`layer(...)`这行代码本身永远能正常执行(`__call__`是继承来的,始终存在),但如果子类没重写`forward`,顺着继承链找到的就是这个基类占位版本,一执行就`raise NotImplementedError`——失败发生在**运行时调用的那一刻**,不是"语法上不能调用"。这是PyTorch常见的"手写抽象方法"模式,不是用Python正式的`abc.abstractmethod`机制。

---

## 16. 待办 / 下一步方向

- [ ] 用C++重写`run.c`时,考虑用非拥有型`span`/view类封装偏移公式(单一数据源),而不是像`run.c`那样在多处手写`l*dim*dim`。
- [ ] 继续对照`train.py`训练循环剩余部分(`estimate_loss`、`get_lr`余弦调度、`configure_optimizers`的weight decay分组细节、`model.py`里的`configure_optimizers`/`estimate_mfu`)。
- [ ] 有空验证:SSD上mmap vs read+malloc的性能差异是否如预期比HDD小很多。
- [ ] PyTorch autograd机制本身(`loss.backward()`如何根据前向计算图自动求导)——`model.py`里没有手写的backward代码,这是另一条独立的学习线,跟读`forward()`代码不是一回事。
