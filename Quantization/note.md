* *Why do we need quantization?

reduce weight size (and activation/KV cache size). decode is memory-bound: every step has to move weights + KV cache from HBM to the compute cores, and that's the bottleneck, not FLOPs. fewer bits per value -> fewer bytes to move -> faster decode. (prefill is compute-bound, so weight-only quantization barely helps there — you need to quantize activations too, e.g. FP8/INT8 matmul.)

* what is quantization

represent values of similar range with smaller number of bits
x = round(x/s) * s
s: scaling factor
e.g., 0.23, s=0.1, -> 0.2
-0.48, s=0.1 -> -0.5

* Downside of quantization
The scaling factor s is usally like this: s = max|x| / 127
Outlier features push up the scaling factor, which increase the granularity. It especially hurt the precision of small values.
[0.2,\;-0.5,\;60,\;0.3]
s = 60/127 = 0.472
-> [0,\;-0.472,\;60,\;0.472]

* LLM.int8()
1. vector-wise quantization: set dedicated s (scaling factor) per row of activations and per column of weights, instead of a single s for the whole matrix
2. mixed-precision decomposition
  * outliers aren't random: they show up consistently in a small number of fixed feature dimensions (columns), across almost every token, once a model is large enough
  * pick out the columns where |x| exceeds a threshold (paper uses 6.0), compute those in FP16 matmul; the rest (>99.9% of values) stays INT8. so the outliers never get folded into the scaling factor s, and normal values keep their precision

  | format | bits/elem | layout | range / representation | common use in LLMs |
|---|---:|---|---|---|
| **FP16** | 16 bit | float: 1／5／10 | max finite ≈ **65,504**; ~3–4 decimal digits of precision | training, inference, and high-precision branches |
| **BF16** | 16 bit | float: 1／8／7 | max finite ≈ **\(3.39\times10^{38}\)**; range close to FP32, less precision than FP16 | LLM training, inference |
| **FP8 E4M3** | 8 bit | float: 1／4／3 | common E4M3FN variant max finite = **448**; higher precision, smaller range | weights and activations in low-precision training/inference |
| **FP8 E5M2** | 8 bit | float: 1／5／2 | max finite = **57,344**; larger range, lower precision | low-precision training where you need more range, e.g. gradients |
| **INT8** | 8 bit | signed int | raw int range **−128~127**; quantization usually represented as \(x\approx s(q-z)\) | weight and activation quantization, e.g. W8A8 |
| **INT4** | 4 bit | signed int | raw int range **−8~7**; used with a scale and optional zero point; some schemes use unsigned 0~15 encoding instead | weight-only quantization, commonly **W4A16**, e.g. AWQ |

W8A8: quantize weights and activation both to FP8
W4A16： weight use INT4 and keep activation FP16／BF16
Why: usually activation has higher variance, larger range values, larger outliers. 4-bit precision hurt the precision too much
How: INT4 -> dequant to BF16 -> BF16 weights x BF16 activation in tensor core
Note: two operants in tensor core has to be the same data type

GPTQ: quantize some weights, and adjust other weights to reduce the outcome error
AWQ: identifying and protecting the tiny fraction of weights tied to large input activations, scaling them up before quantization to prevent accuracy loss.

