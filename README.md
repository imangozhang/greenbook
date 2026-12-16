# greenbook

## 获取 Fashion-MNIST 数据集

### 直接下载 CSV

[下载 Greenbook 配套数据包（ZIP，约 41 MB）](https://raw.githubusercontent.com/imangozhang/greenbook/main/datasets/fashion-mnist-csv.zip)，解压到运行 Python 的工作目录，保留 data 文件夹。两份文件可直接用 pandas.read_csv 读取。

### 自己动手把 IDX 转成 CSV

① 下载原始文件。打开 [Zalando 官方下载说明](https://github.com/zalandoresearch/fashion-mnist#get-the-data)，或从[官方数据目录](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion)下载以下四个文件，放到工作目录的 data 文件夹下。train 是训练集，t10k 是测试集。

训练集　[train-images-idx3-ubyte.gz](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-images-idx3-ubyte.gz)　[train-labels-idx1-ubyte.gz](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-labels-idx1-ubyte.gz)

测试集　[t10k-images-idx3-ubyte.gz](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-images-idx3-ubyte.gz)　[t10k-labels-idx1-ubyte.gz](https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-labels-idx1-ubyte.gz)

② 解压并读文件头。.gz 是压缩格式，里面的 IDX 文件先记录数据的类型和维度，再存放实际数据。用 gzip.open 边读边解压，无须手动解压。

图片文件的前 16 字节依次是文件标识（2051）、图片数、高度和宽度。标签文件的前 8 字节是文件标识（2049）和标签数。每个数占 4 字节，按大端序存放，所以用 struct.unpack 的 >4I 和 >2I 分别读出 4 个和 2 个无符号整数。

③ 把同一张图的标签和像素写在一行。读完文件头后，每次从标签文件取 1 字节，从图片文件取 28 × 28 = 784 字节。像素已经按从左到右、从上到下的顺序排列，直接把标签放在最前面即可。

下面的代码只用 Python 标准库。请在 data 的上一级目录运行，同名 CSV 会被覆盖。

```python
import csv
import gzip
import struct
from pathlib import Path

data = Path("data")

def convert(prefix, split):
    with gzip.open(data / f"{prefix}-images-idx3-ubyte.gz") as images, \
         gzip.open(data / f"{prefix}-labels-idx1-ubyte.gz") as labels:
        magic, n, h, w = struct.unpack(">4I", images.read(16))
        kind, count = struct.unpack(">2I", labels.read(8))
        if (magic, kind) != (2051, 2049) or n != count or (h, w) != (28, 28):
            raise ValueError("请检查 IDX 文件类型、样本数和图片尺寸")

        path = data / f"fashion-mnist_{split}.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["label"] + [f"pixel{i}" for i in range(1, h*w + 1)])
            for i in range(n):
                label = labels.read(1)
                pixels = images.read(h*w)
                if len(label) != 1 or len(pixels) != h*w or label[0] > 9:
                    raise ValueError(f"样本 {i} 数据异常")
                writer.writerow([label[0], *pixels])
        print(path, n, 1 + h*w)

convert("train", "train")
convert("t10k", "test")
```

④ 核对结果。data 目录下应有 fashion-mnist_train.csv 和 fashion-mnist_test.csv。除表头外，前者有 60,000 行，后者有 10,000 行，两者都是 785 列。还可以核对测试集索引 9174（从 0 开始），它的标签应为 1，也就是裤子。

数据来源为 Fashion-MNIST，Copyright © 2017 Zalando SE。保留官方样本顺序与灰度值，[许可](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE)随包附上。

ZIP SHA-256 `0e6c72d4aa75b35df0d12b9922b6fa1946e0e4b99666de231626ec34415d8f27`
