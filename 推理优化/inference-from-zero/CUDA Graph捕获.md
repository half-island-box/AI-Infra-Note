> CUDA Graph是cpu在执行torch代码时，解析出的一个cuda kernel的操作序列
> 不同于prefill阶段可能接受任意长度的输入序列，
> decode阶段，每次执行操作都固定输出一个token -> kernel的操作序列保持一致
> 所以通过提前捕捉不同batch大小的decode graph，并在需要时直接重放replay，
> 可以提高decode过程的推理速度


## 前置概念理解 
### CUDA Stream（Graph的录制和重放载体）
CUDA Steam，可以认为是GPU执行过程接受接收指令的一个异步队列结构。
	CPU执行一个kernel的launch函数后，立即返回，指令被放入stream
	GPU通过从steam中异步不断取出要执行的kernel给gpu core，
	执行相应的计算任务

**所有未指定cuda.stream的操作命令，都会放在同一个默认steam中**

#### 侧流Steam
**非默认 stream** 需要显式创建，用于隔离并发任务，

- 非默认steam统称为侧流，是许多优化方案的基础：
	cuda graph捕获、计算overlap、多请求并发等等

### CUDA Graph：一系列kernel操作序列的固化录制
Graph 的“编排图”本质上是**某个 stream 上操作序列的静态快照**。


## Graph的捕获和重放
### Graph捕获
由于一条序列的decode的动作固定，唯一变量在于推理引擎单个batch的大小，
	所以只需要针对不同的batch_size，
	都分别录制一次执行流程，并用一个字典维护。
	就可以针对任意的batch_size输入，进行replay重放

#### 捕获的过程
因为捕获一个cuda graph，本质是一段动作序列的录制，
	所以**需要保证每次重放时的输入和输出位置固定**
	通过**初始化一块固定的显存区域，作为重放时的数据输入输出位置，**
	即可实现后续的重放


### Graph重放
重放replay操作被实际应用的时机，
	发生在engine.forward_batch，模型前向被真正调用时。

具体顺序大致为：
1. 传入batch_size 给Graph Buffer，
	buffer根据size，执行padding后返回对应的graph

2. engine用取到的graph对应的stream
	并将batch的真实数据，拷贝到对应的静态显存区域
	
3. 执行replay操作



