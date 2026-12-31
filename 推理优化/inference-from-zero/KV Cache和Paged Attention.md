> KV Cache让某个layer 在 prefill过程，记录seq所有token的KV值，
> 似的decode阶段的attention计算，不再需要重算KV

> Paged Attention 则参考os的页表结构
> 每个seq，记录好自己某个token所在的物理显存位置


## KV Cache的设计
![[KV Cache设计.excalidraw|1000]]

![[KV Cache结构 | 1000]]
### 结构设计
由图可知，Cache的设计角度包括粒度、尺寸、特征维度，
所以一个KV_Buffer设计为：

```python
self._kv_buffer = torch.empty(
	(2, num_layers, self._num_pages, page_size, num_kv_heads, head_dim),
	device=device,
	dtype=dtype,
)
```
第一个维度的2，代表k和v两个cache

物理存储的最小可寻址单元是：
	 `(layer, page, slot, head, dim)` 这个五元组

### 一次写入的过程（store_kv）？
接收要写入的KV值、层id、token对应的物理下标索引

1. `self._k_buffer[layer_id]` 的形状是：
	(num_pages, page_size, num_kv_heads, head_dim)


2. `view(shape)` 把前两个维度 `(num_pages, page_size)` **合并**成一个维度：
	(num_pages * page_size, num_kv_heads, head_dim)
	
	页表寻址转换为一维数组的索引寻址（类别cuda kernel）

2. 参考out_loc存储一维的物理槽位索引
	out_loc[i] = 第i个token的物理槽位
	所以k_cache v_cache直接读取后写入k、v值


## 具体的层级和实现类
### TableManager页表管理器
全局单例的页表管理器，每一行维护一个req的页表映射
	形状大致为`[table_id, [cache_idx1, cache_idx2]]`
	对应的req维护页表id，
	其中的子结构，代表第i个位置的token，映射到物理cache的cache_idx下标位置
	（注意：页表管理器只分配和维护页表，映射的写入依靠缓存管理器）

### CacheManager缓存管理器
真正调度物理页，记录页尺寸、空闲页数等元数据
	根据元数据情况，依据通过`(device_len -  cache_len) // page_size `进行调度后，
	将分配结果写入对应req的页表中，记录好物理映射
	