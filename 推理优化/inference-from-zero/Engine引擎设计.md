> 推理引擎参与推理的全过程：
> 	上游对接scheduler：拿到下一次运行的batch
> 	执行对接指定model：执行实际前向和KV Cache读写



## 结构设计

![[推理引擎结构.excalidraw]]

其中page_table，是全局的页表，维护当前batch的所有req的各自页表映射
形如：
```
page_size = 4，某请求占用了物理页 7、9、3 ...

pos:    0  1  2  3 | 4  5  6  7 | 8  9 10 11 | 12 ...
value: 28 29 30 31 | 36 37 38 39 | 12 13 14 15 | 0 0 ...
       └── 页7 ──┘   └── 页9 ──┘   └── 页3 ──┘   └ 未使用

```

由图可知，除了设备、精度、模型等基础参数，
还包含一个推理上下文、页分配器、物理槽位分配器三个重要组件

### Context推理上下文
**避免穿透式传参**：

- **attention 算子、KV cache 读写、采样器都需要知道当前 batch 的 page_table、seq 元信息**。
    
- 如果每层函数都加 `batch` 参数，签名会非常臃肿，且大量算子其实只关心“当前是谁”。
    
- 用 `Context` 做**线程/协程内的隐式上下文**（类似 Flask 的 `g`、PyTorch 的 `torch.no_grad`），算子直接 `ctx.batch` 取用。

### CacheManager：为requst分配KV页
**内部做 页面和token槽位的双向换算**

#### 分配allocate_paged
1. 对batch中的每个req：
	计算needed_page页数:(device_len - cache_len) / page_size
	从而得到batch所需的新页数

2. 一次性allocate
	首先从free_slots中取出页面
	不够就从prefix_cache中取前缀缓存:  `prefix_cache.evict(缺页数 * page_size)`
	仍然不够报错

3. 写进页表
	把页号 `_page_to_token` 展开成 token 槽位，
	再按每个请求的 `[first_page, last_page)` 区间写回 `page_table` 的 `[first_pos, last_pos)` 段
	（`_write_page_table`）。




## 核心过程
### forward前向做了什么？
**在真正调用模型前向之前，还需要搭配kv_cache进行读写**
所以

#### 模型前向之前：页表分配、batch构造、上下文信息
1. 页表分配
	将当前batch的所有req交给CacheManager
	Manager分配空闲页，并记录好每个req，本次要写入的物理槽位信息
	（注意：不是真正写入，而是把页表的逻辑 -> 物理信息记录好）

2. batch构造
	将batch中所有的req，拼接为一个一维的输入，
	（所有如 MLP、Norm等线性运算，可以融合为一个大GEMM）
	记录好本轮要算的token，和KV要写入的位置

3. 填充全局上下文Context
	Context包含kv_cache、page_table、attn_backend、当前_batch的对象指针
	forward前要写入所有必要信息

#### 核心前向过程：调用模型+注意力后端读写KV Cache
真正的KV Cache写入，发生在实际的注意力后端中。
1. engine根据上下文context，拿到对应的注意力后端对象
2. 注意力后端中
	先写入最新token 的KV，
	再读取完整的KV缓存，进行一次自回归

#### 模型前向之后：
1. 拿到logits
	拿到每个req最后一个token的logits，
	用于下一次前向

2. 采样器进行采样
	感觉配置类指定的采样策略，将每个req的logits转换为新token
	并返还给调度器scheduler