> [[Prefix Cache和RadixAttention：共享前缀KV#Radix Attention]] 已经概述了
> 基于压缩前缀树的前缀缓存结构




## 结构和工作机制
![[radix结构.excalidraw|1000]]

### radix树结构
由图可知，每个树节点的结构为：
```python
class RadixTreeNode:
    _counter = 0

    def __init__(self, key_fn: KeyFn, tic: int | None = None) -> None:
        self.key_fn = key_fn
        self.children: dict[Hashable, RadixTreeNode] = {}
        self._parent: RadixTreeNode | None = None
        self.ref_count = 0
        self.uuid = RadixTreeNode._counter
        RadixTreeNode._counter += 1
        self.timestamp = time.monotonic_ns() if tic is None else tic

        self._key: torch.Tensor
        self._value: torch.Tensor
        self._length: int
```
包含自己的node_id、parent、children节点
key为存储的token片段序列，value则为相应的物理cache slot序列

> 由此可知，radix tree **从root出发的任意一条路径组成的token序列。**
> 都是一段被引用的前缀缓存
> （注意一定是从root出发）

### 匹配match（新请求到达时）
新请求到达时，**调用 `match_prefix` 从根节点遍历，寻找与请求 token 序列的最长公共前缀。**
由radix tree的结构特性可知，
	比较的规则，**一定是将当前处理的seq的第一个token。**
	**和root下的所有children节点的第一个token比较**
	只有第一个token匹配，才继续往下走

#### 节点完全匹配情况
完全匹配，指的是
	处理的seq的match_prefix 刚好覆盖radix tree中的某条完整分支
	即该分支的最后一个节点的token序列也被完全覆盖

这种情况下，
	命中分支的所有节点ref_count+=1
	同时拿出seq没命中缓存的后缀部分，进行schedule

#### 节点不完全匹配情况
指的是
	处理的seq的match_prefix 覆盖radix tree中的某条分支
	但是该分支的最后一个节点的token序列没有被完全覆盖

假设 节点分支为：a-bc-de，而seq的前缀为abcdf
	虽然命中了前缀 abcd，但是最后一个命中节点的token序列不是被完全覆盖
	此时需要进行分裂：

- 分裂
	将node中的token序列，分为命中的前缀部分，和未命中的后缀部分。
	那么将这两部分分裂为两个node，且后缀node.parent = 前缀node


### 插入insert（请求完成了prefill/生成）
一个seq完成了prefill/genertae后，未命中缓存/新生成的部分。
就需要插入radix tree中。

#### prefill完成
本质上，是将prefill前不match的后缀部分进行了model.forward并算出了KV
并将新算出的KV，接入原本的分支末尾的操作。

继续abcdf的例子，f是匹配过程发现的新尾缀，那么会进入batch进行KV计算。
	prefill结束后，f的KV计算出来，
	则会new node(f)后，接入node(abcd)的末尾，与node(e)成为兄弟节点

#### generate完成
则是该seq完全结束了生成，包含了decode阶段生成的新token序列和对应的物理序列。
这时候则将这段序列new node，并插入prefill完成后的new node后面

### 逐出evict
当显存紧张时，会将ref_count = 0 的叶子节点清除。清理显存空间

可被evict的前提：
1. **该节点的 KV 数据确实在设备上存在**（未被逐出过）；
2. **`lock_ref == 0`**，即没有正在运行的请求持有它；
3. **没有仍持有 KV 数据的子节点**（它必须是叶子）。

#### 收集方式：自底向上，递归回收
Evict 的遍历不是从根往下扫，而是**从叶子向根回溯**。典型流程是：

1. 收集当前所有可逐出的叶子节点，放入一个按优先级排序的堆（默认按 LRU 时间戳）。
2. 弹出优先级最高的叶子（即最该被逐出的那个），调用回调释放其物理 slot。
3. 从父节点的 children 列表中删除这个叶子。
4. **如果父节点此时没有任何 children 了，父节点就变成了新的叶子**，被推回堆中，参与后续逐出。
    
所以一次 evict 操作可能沿着一条分支连续向上回收多个节点，直到释放够 `num_tokens` 或堆空为止。

#### 逐出策略：默认LRU
出哪个叶子由策略决定。SGLang 默认使用 **LRU**：最久未被访问的叶子最先被逐出。这是大多数服务场景的合理默认，因为前缀复用的价值通常随时间衰减。[](https://docs.sglang.io/docs/advanced_features/radix_eviction_policy.md)[](https://github.com/rohitg00/ai-engineering-from-scratch/blob/59d8093db6e17bb8c7371edca2c4eaebbd02581a/manuals/sglang-101/sections/3-5-eviction-policies-and-hicache.md#1)

SGLang 也提供了多种可选策略，通过 `--radix-eviction-policy` 切换：[](https://docs.sglang.io/docs/advanced_features/radix_eviction_policy.md)

|策略|优先逐出|适用场景|
|---|---|---|
|`lru`（默认）|最久未使用的|通用服务|
|`lfu`|命中次数最少的，再按 LRU 兜底|一小批 prompt 被反复复用，其余是一次性请求|
|`slru`|命中次数低于阈值的“试用期”前缀，再按 LRU|类似 LFU，但对一次性请求的驱逐有硬性限制|
|`priority`|最低优先级请求对应的前缀|配合优先级调度使用|
|`tlru`|多轮对话中“超出下一轮 TTFT 预算”的尾部|Agent / 多轮场景，关注尾延迟而非原始命中率|
|`hpt`|每 token 复用次数最低的（命中数/大小）|前缀大小差异大、显存压力大的异构流量|

这些策略的得分计算方式不同，但**逐出候选集和自底向上遍历的机制是共享的**。

> 一个 Radix 树节点可能包含多个 token。Evict 一次处理一个**叶子节点**，释放的是该节点覆盖的整个 token span 对应的 KV slot。
> 如果叶子节点的 key 有 N 个 token，回调就会释放这 N 个 token 的物理资源，`num_evicted` 增加 N。
> 因此 evict 循环的终止条件通常是“已释放的 token 数 ≥ 请求的 token 数”，而不是“已逐出的节点数”。


## 如何融入Inference过程？
### 1. prefill的schedule_next_batch：缓存匹配
prefillManager的prefillAdder，会将seq的input_ids交给radixeCache
	进行match匹配的过程，得到cache_len
	将cache_len对应的物理槽位信息，从radixCache写入seq 的页表
	并将device_len - cache_len，作为本轮调度的token序列


### 2. forward执行和decode阶段：缓存读取
在 prefill 的 forward 中，
attention kernel 直接读取 GPU 上已命中的 KV slot，只为未命中后缀计算新的 K/V。

请求进入 decode 后，`lock_ref` 继续保护其依赖的共享前缀，
同时请求自己新生成的 token 对应的 KV slot 由 allocator 独占管理，不在 free 列表中，天然不会被 evict 碰到。

两部分合起来保证了正确性：**forward 时请求依赖的所有 KV 必定驻留在 GPU 上**。


### 3. prefill/generate结束：缓存写入
prefill/generate结束后，cacheManger执行cache_req(new_inputs)
将新的token信息插入到缓存树中

`insert` 从根开始逐段匹配已有树：
	已有部分被吸收（不重复创建节点），剩余未覆盖的部分才新建节点挂上。