> 调度器负责产出每次要处理的prefill/decode batch，
> 提供给推理引擎Engine进行model forward


## 一次调度的基本过程？
一次调度的基本过程，贯穿了调度器的所有组件：
	prefill/decode manager加工input_ids，产出`batch[req]`
	cache manager对每个req，根据本轮要新计算的token数，分配物理page
	engine做核心的model forward，并调用具体的注意力后端读写kv cache

![[调度器循环处理.excalidraw|1000]]


### prefill/decode Manager：一个batch的产生
两个manger都只暴露`schedule_next_batch`这一个公共方法
其中prefill的过程，需要额外考虑对初识的prompts:str 进行分配页表、记录页表映射的操作
#### prefill
即一个seq序列的预编码，
	一次model.forward需要对当前序列里的所有token记录KV Cache
	-> batch调度前，每个请求要分配页表，并记录物理映射

prefillManager维护一个FCFS的pending 队列，
	每次schedule，按照顺序取出一个pending请求
	分别调用[[KV Cache和Paged Attention#TableManager页表管理器]] 和 [[KV Cache和Paged Attention#CacheManager缓存管理器]] 
	给pending分配页表，并记录token_id的映射
	放进本次的bench中

![[schedule_next_batch.excalidraw|1000]]

##### chunked prefill
目前触发的条件在于：
	**当前prefill batch剩余的token预算 < 当前处理的seq长度**
	**则当前序列进行chunk 切块**
	并且加入chunked_list

下一次batch调度，会把chunked_list中的req放到队头优先处理



#### decode（默认优先）
由于decode阶段，
	每次调度每个req只产出一个新token，
	并且每个req都已经完成了prefill，写入了kv cache

所以为了保证decode未来有足够的Cache空间可以写入，默认先进行decode schedule
	并且计算出当前decode队列的未来总预算：
	`inflight_tokens = sum(req.remain_len for req in running_reqs )`

相应的
	prefill_schedule的预算`token_budet = config.max_tokens - inflight_tokens`


### Cache Manager：为req分配KV Cache的物理槽位
上一步schedule，只是为batch中的各个req分配了页表。
cacheManager则为reqs，分配物理槽位并在页表中记录物理映射

```python
   def _write_page_table(
        self,
        allocated: torch.Tensor,
        allocation_info: list[tuple[int, int, int]],
    ) -> None:
        offset = 0
        for table_idx, first_page, last_page in allocation_info:
            first_pos = first_page * self.page_size
            last_pos = last_page * self.page_size
            length = last_pos - first_pos
            self.page_table[table_idx, first_pos:last_pos] = allocated[offset : offset + length]
            offset += length
        assert offset == len(allocated), "allocated token count does not match page table writes"
```


