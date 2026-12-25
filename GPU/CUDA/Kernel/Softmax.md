
## Softmax的概念
对于输入向量 `x = (x0, x1,x2, ..., xN-1)`， 输出为：
![[Pasted image 20261119163809.png]]
**即该元素的指数，除以向量全部元素的指数和**

### 数值溢出问题
Softmax 的公式涉及指数运算 exi 这在浮点数表示中极易溢出：

- **FP32**：最大可表示值约为 3.4×1038，对应 e88.7当 xi>88.7 时，exiexi​ 就变成 `+inf`
- **FP16**：最大值约为 6.55×104，对应 e11.09。当 xi>11xi​>11 时即溢出
- **下溢同样危险**：当 xi​ 很小（如 −100）时，exi≈0，分母可能下溢为 0，导致 `NaN`

在实际的 Attention 计算中，QKT的值可以轻松超过 88（尤其是在大 dk 且未做缩放的情况下），朴素实现必然崩溃。

### 解决方案：Safe_Softmax

学上可以证明，对输入向量的每个元素减去同一个常数 c，不改变 Softmax 的输出：
![[Pasted image 20261119164023.png]]

选 c=max⁡(x)后，所有指数的参数都 ≤0，结果落在 (0,1] 之间，彻底消除上溢风险。
这就是 **Safe Softmax**（数值稳定 Softmax）的核心。

### 性能瓶颈分析：三遍扫描
Safe Softmax 的计算自然分为**三遍扫描**（Three-Pass）：

|遍次|操作|数学表达|
|---|---|---|
|第 1 遍|求行最大值|m=max⁡j(xj)m=maxj​(xj​)|
|第 2 遍|指数求和|d=∑jexj−md=∑j​exj​−m|
|第 3 遍|归一化|yi=exi−m/dyi​=exi​−m/d|

每一遍都需要读取整行数据，对于长度为 N 的向量，总共需要 3N 次全局内存读取。
Softmax 的计算强度很低（每次读取对应 1-2 次浮点运算），**属于典型的 Memory-Bound 操作，**
优化目标是**减少内存访问次数**和**提升带宽利用率**。

### 解决方案： online softmax
关键思想是：
	max和sum可以在一遍扫描中同时维护，
	代价只是在发现最大值时，“修正”之前累积的sum

之前每个人的expr(x_i - max_old) -> expr(x_i - max_new)
所以总和sum，只需要乘上一个修正因子: expr(max_old - max_new)
**用乘法修正，代替了sum的重新计算**

#### 公式推导
![[Pasted image 20261120161829.png]]

## Safe_softmax
> 最朴素的思路，是每个线程负责一行
> 串行求出最大值、指数和，并归一化


### 一个Block处理一行
朴素思路的问题在于，一行的元素个数N较大时，并行效率极低。
**可以优化为一个Block负责一行，**
**block内的元素再通过规约求最大值和加和**

```cpp
// V1: 一个 Block 处理一行，Block 内并行规约
__global__ void softmax_v1(float* input, float* output, int M, int N) {
    extern __shared__ float smem[];  // 用于规约

    int row = blockIdx.x;
    int tid = threadIdx.x;

    float* x = input  + row * N;
    float* y = output + row * N;

    // Pass 1: 并行求最大值
    float max_val = -INFINITY;
    for (int i = tid; i < N; i += blockDim.x) {
        max_val = fmaxf(max_val, x[i]);
    }
    smem[tid] = max_val;
    __syncthreads();

    // Shared Memory 规约求全局最大值
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] = fmaxf(smem[tid], smem[tid + s]);
        }
        __syncthreads();
    }
    max_val = smem[0];
    __syncthreads();

    // Pass 2: 并行求指数和
    float sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        sum += expf(x[i] - max_val);
    }
    smem[tid] = sum;
    __syncthreads();

    // Shared Memory 规约求总和
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }
    sum = smem[0];
    __syncthreads();

    // Pass 3: 归一化写出
    float inv_sum = 1.0f / sum;
    for (int i = tid; i < N; i += blockDim.x) {
        y[i] = expf(x[i] - max_val) * inv_sum;
    }
}

```

### Warp Shuffle优化规约
**上版本的问题在于，所有规约操作，都依赖于Warp间的共享内存**
导致数据需要"寄存器 -> SMEM -> 寄存器"往返， 并且syncthreads同步开销太大

可以优化为，
**同个Warp内的线程，先用shuffle得到warp级规约，**
**再将warp级数据写进共享内存，进行二次规约。**

两级规约示例：
```cpp


// 两级规约：Block 内 Sum
__device__ float blockReduceSumShuffle(float val) {
    __shared__ float warp_sum[32];

    int lane = threadIdx.x % 32;
    int wid  = threadIdx.x / 32;

    val = warpReduceSum(val);

    if (lane == 0) warp_sum[wid] = val;
    __syncthreads();

    int num_warps = blockDim.x / 32;
    val = (lane < num_warps) ? warp_sum[lane] : 0.0f;
    if (wid == 0) val = warpReduceSum(val);

    __shared__ float block_result;
    if (threadIdx.x == 0) block_result = val;
    __syncthreads();
    return block_result;
}

```

### 向量化加载 float4
每次循环中，每个线程只加载 1 个 `float`（4 字节），指令调度开销相对于数据吞吐比例偏高。
使用 `float4` 向量化加载，每条指令搬运 16 字节（4 个 float），可以：

- 减少加载指令总数（减少 4 倍的循环迭代）
- 提升内存事务的利用效率
- 增加指令级并行（ILP）



## online_softmax
### 一个线程负责一行

注意核心更新公式
```cpp
// v0: 一个线程负责一行

__global__ void online_softmax_v0(float* input, float* output, int M, int N) {

int row = blockIdx.x * blockDim.x + threadIdx.x;

if (row >= M) return;

  

float* x = input + row * N;

float* y = output + row * N;

  

//1. 扫描同时确定max和sum

float max = -INFINITY;

float sum = 0.0f;

  

for (int i = 0; i < N; i++) {

float xi = x[i];

float max_new = fmaxf(max, xi);

  

sum = sum * expf(max - max_new) + expf(xi - max_new);

max = max_new;

}

  

//2. 归一化

float inv_sum = 1.0f / sum;

for (int i = 0; i < N; i++) {

y[i] = expf(x[i] - max) * inv_sum;

}

  

}
```

### Block负责一行 + 两级规约
大致思路：
	当前线程遍历 `tid + k * blockDim.x` 的数据 用online公式得到线程级sum、max
	一级规约：warp内，用online公式规约得到warp级 sum、max
	二级规约：每个warp的lane 0 写入smem，warp0的每个线程读取smem[lane]
		然后再次调用warp 内规约，得到全局级的sum、max
	广播结果	

warp内规约示例：
```cpp
__device__ void warpReduceOnline(float& max1, float& sum1, const int Warp_Threads = 32) {

for (int offset = Warp_Threads / 2; offset > 0; offset >>= 1) {

float max2 = __shfl_down_sync(0xffffffff, max1, offset);

float sum2 = __shfl_down_sync(0xffffffff, sum1, offset);

  

float max_new = fmaxf(max1, max2);

sum = sum1 * expf(max_new - max1) + sum2 * expf(max_new - max2);

max1 = max_new;

}

}


```

### Grid-Stripe-Loop
当矩阵的行数M过大时，会产生过多的block
导致grid过大

可以用 grid-stripe-loop处理：
	每个线程遍历处理 `tid + k* gridDim.x` 行的数据
	每个循环进行上述处理

### 寄存器优化：只扫描一遍
当前online_max对输入input 扫描两遍：
	第一遍扫描input，确定负责行的max 和 sum
	第二遍input，配合max和sum，将归一化结果写入output

寄存器优化的思想：
	是第一次扫描时，将input的所有行数据
	存储到一个cache数组变量中

	第二次归一化时，直接从cache中读取数据
	适用于N数值不太大的时候

每个线程使用 `MAX_ELEMS_PER_THREAD` 个 float 寄存器来缓存数据：

| blockDim | NN 上限           | 每线程寄存器（仅缓存部分）  |
| -------- | --------------- | -------------- |
| 256      | 256 × 32 = 8192 | 32 × 4B = 128B |
| 256      | 256 × 16 = 4096 | 16 × 4B = 64B  |
| 128      | 128 × 32 = 4096 | 32 × 4B = 128B |
