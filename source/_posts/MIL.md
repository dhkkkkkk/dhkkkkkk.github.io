---
title: 多实例学习与ABMIL
date: 2026-11-03 15:45:03
tags: 深度学习
---

# Multiple Instance Learning 多实例学习

本文以问题清单记录学习过程，后续在各问题下补充自己的理解、例子和实验结果。

主要阅读材料：Carbonneau 等，*Multiple Instance Learning: A Survey of Problem Characteristics and Applications*。

> 阅读定位：当前使用的是 arXiv:1612.03365v1（2016 年初稿，共 37 页），下文页码对应这一版本。其期刊版本发表于 2018 年。综述中的方法比较和未来方向应结合当时背景理解。

## 为什么需要多实例学习

多实例学习（MIL）是一种**弱监督学习方式**，其中训练实例被组织成集合，称为包，并且为整个包提供一个标签，通俗来说，就是**一个包被视为一个带标签的样本**，而包又由若干不同实例组成，而不是像图像一样仅分为不同通道，由于每个实例并没有对应标签，因此其是弱监督学习。

多实例学习主要解决的也是标签标注问题，普通监督学习采用的是样本-标签一一对应的组合，当样本增多，标注成本也会极高，同时，在一些场景中，我们也无法获得每个样本的标签；而多实例学习中，我们只需要“包”的标签，以病理图像分类为例：一张切片（包）可能被切成上千个小图块（实例）。我们**只知道整张切片“有癌”或“无癌”<u>（包标签）</u>，但不知道哪些图块含有癌细胞<u>（实例无标签，含有癌细胞的图块为正实例，其余为负实例，一个包可能为全负）</u>**。多实例学习利用这种**切片级标签**来训练模型，最终判断整张切片是否有癌。

MIL的问题特性可分为四大类：

* 预测层面
* 包组成
* 数据分布
* 标签不确定性（主要包括噪声和歧义，本文暂不展开）

## MIL 对包与实例的关系作了什么假设

<u>标准的MIL假设</u>认为所有负包都只包含负实例，而正包至少包含一个正实例。这些正实例通常被称为**<u>witness</u>**。
设一个包为 $X=\{x_1,x_2,\ldots,x_N\}$，其中 $x_i$ 是第 $i$ 个实例，$y_i\in\{-1,+1\}$ 是其真实标签，$Y\in\{-1,+1\}$ 是包标签，则标准 MIL 假设可表示为：
$$
Y =
\begin{cases}
+1, & \text{if } \exists i\in\{1,\ldots,N\},\; y_i=+1, \\
-1, & \text{if } \forall i\in\{1,\ldots,N\},\; y_i=-1.
\end{cases}
$$

其中，Y为包X的标签，+1 表示正类，-1 表示负类；y为实例x的标签。

当然，标准假设在某些情况下是需要放宽的，例如在一些情况下，**包的标签不能仅通过单个实例就决定**，比如对于沙滩图像的分类，需要同时存在“沙漠”和“海洋”实例**（多实例交互）**；在道路交通检测中，只有出现多个“车”（正实例）时，才能被判断为堵车**（多个正实例数量）**。这种假设称为**<u>collective assumption</u>**。

## 到底要预测包还是预测实例

对于MIL在分类任务中的使用，可以分为**实例级（Instance-level，后续简称IL）和包级（Bag-level，BL）**，需要注意的是，实例分类和包分类的决策是不同，因为训练虽是以数据集的形式进行，但实例级目标是对每个实例单独分类，因此两种预测方式所对应的优化目标（loss）是不同的。

这两个任务的主要区别在于对于**<u>错误实例</u>**的分类成本。在标准MIL假设下，BL的一个包中只要包含一个正实例就会被标记为正包，也就是说我们只要在若干实例中找到1个正实例即可，**其他实例的预测正确与否不会影响BL正包的预测结果（会出现包预测正确，但实例出现大量错误的情况）**；同样地，对于负包，**只要有一个实例被误判为正，整个负包就会被错误预测为正包**。因此，**<u>使用包准确率作为优化目标的算法，可能会学习到次优的分类边界</u>**。

## 包的组成与影响学习难度的因素

### Witness Rate

对于BL预测，可以理解为是**将实例提供的信息通过某种方式进行<u>汇总</u>**。因此可以分为两个思路：1.分别预测每个实例标签，再聚合为包预测结果（这在训练中需要提供实例标签，其实本质就是监督任务+聚合）；2.将各实例在特征层就聚合，最后输出一个包预测。

无论是哪种方法，都会受到一个关键参数的影响，即刚刚提到的Witness在包内的比例-WR。对于WR高的情况，基本可以假设实例标签与包标签相同，即当前多实例问题变为一个带噪声的普通监督任务，此时任务也较简单，因为基本仅通过将实例（无论是标签还是特征）**通过平均聚合的方式，就可以实现BL**；但是当WR较低时，意味着此时实例出现严重的类别不平衡，**简单的平均聚合方式就十分有限**，而如果我们降低约束条件，例如仅通过一个正实例即认为满足约束，就会出现上一节提到的情况，在WR较高时，负包的预测容易出现错误。因此更好的方式是**<u>使用更加高级的聚合手段</u>**。

### 包内相似性

对于MIL的一个包，我们当然是希望正负实例的分布是独立的，但面对大部分任务，这都是不可能的。通常在同一个包中，部分实例之间会共享一些相似性（例如人脸识别中可能会有多个patch都截取到了人脸部分，STFT频谱中每一时间帧之间也会因为overlap存在相似性等），而这些相似性也可能不会普遍存在，而只存在于部分包中。这些相似性会导致**<u>每个包之间的正、负实例出现不同的分布</u>**，从而对学习造成困难。

### 实例共现，一把双刃剑

在一些情况下，部分实例会共享某种语义关系，例如刀和叉经常一起出现，熊通常出现在自然环境中。实例共现在很多情况下对提升准确率有帮助，很多算法也都间接地利用了共现现象，但共现也会在一些情况下造成干扰。举个例子，我们现在想判断一段录音中是否出现鸟A的叫声，并且已知鸟A和鸟B生活在同一场合，经常一起出现。**<u>因此鸟B的叫声可以作为辅助线索帮助判断鸟A，但同时，算法也可能直接将鸟B当作鸟A。</u>**总结一下，在BL层预测上（判断录音是否有鸟A），该共现起到了帮助；但是在IL层（哪一段是鸟A），该共现会引入干扰。

### 实例之间的空间、时间或其他结构

除了共现，实例之间还可能存在其他的空间、时间结构。例如对于一段人走路的视频，如果不考虑帧之间的时间关系，很难区分一个人是再向哪个方向走。这些结构关系也可以被利用于预测，这里不再更多展开了。

## 数据分布

### 正实例的多模态分布

一些MIL算法假设正样本位于特征空间的单个簇或区域中，然后寻找一个区域使其包含的正实例最多以此完成分类等任务，这个假设在简单MIL任务中是合理的，但不是所有任务都适用。例如，在对蚂蚁分类的图像任务中，蚂蚁可以是黑色、红色或黄色，它们可能有翅膀，身体形状也会因种类和阶级而不同，它们的外观还会随着观察角度变化。因此**不太可能在特征空间中有一个紧凑的区域能涵盖所有这些变化**。因此，现在也有不少MIL算法可以对多个正向簇进行建模。

### 负实例的建模问题

对于MIL来说，正实例在训练和测试中的分布应该是相同的，但是训练集中的负实例却不能完全代表实际负实例分布。例如，在识别人类的任务中，算法可以建模各种人类（正实例）的分布，但是**却不可能建模所有负实例**，因为人类几乎可以出现在各种不同场景中，而训练集不可能涵盖所有场景，因此负实例的这种特性会**导致一些全局建模MIL算法在某些场景下的性能下降**。针对这个问题，很多MIL算法提出了**仅建模正实例**的方法，通过充分的正实例学习，当建模负实例时，其在特征空间上分布应离正实例区域较远，因此可以判定为负实例。

# Attention-based Deep MIL（ABMIL）

后续阅读材料为 Ilse、Tomczak 和 Welling 的 *Attention-based Deep Multiple Instance Learning*（ICML 2018）。以下公式按列向量记法书写，实验结果来自原论文。 [原论文](https://proceedings.mlr.press/v80/ilse18a.html)

## 为什么实例数量可变？什么是对实例排列不变的聚合？

如果只交换包内实例的排列，每个实例的特征和注意力权重会一起换位。softmax 的分母与加权求和的结果都不变，所以包预测不变。**简单来说，就是每个实例单独生成分数，并且最后和都会对应加权并求和为最终表示包预测的一维表示，因此包预测跟实例数量是无关的。**

## 平均池化与最大池化怎样得到包表示？各有什么局限？

在特征层做平均池化时，有：
$$
z=\frac{1}{K}\sum_{k=1}^K h_k
$$
最大池化则对每个特征维度分别取最大值，即：
$$
z_m=\max_k h_{k,m}
$$
后一种方式得到的各维最大值可能来自不同实例。原论文也比较了先预测实例分数、再对分数做平均或取最大值的 instance-based 路径。

以一个含 1 张 9 和 19 张其他数字的包为例，平均池化只给每张图 1/20的权重，导致唯一正实例的信号可能被稀释，**这对于正实例比例偏小的包预测是不利的**。最大池化对实例分数取最大值契合“至少有一个正实例”的标签规则，但一次高分误判就可能把负包判成正包，**鲁棒性差**。两种池化的规则固定，注意力则学习如何分配权重。 

## 为什么不能直接把注意力权重当成实例为正的概率或真实标签

最直接的例子是一个只含数字 `3` 的负包。**<u>包内只有一张图，softmax 后它的注意力权重必然是 1</u>**。这表示包向量完全由这张图的特征构成。分类器仍然可以根据这个特征把包判为负类。

总的来说，注意力权重**<u>只能反映当前包内的实例的相对关注情况</u>**，可以把高注意力实例当作**优先检查的候选**，但不能直接对应真实标签。

## 一个简单ABMIL模型代码阅读

[AMLab-Amsterdam/AttentionDeepMIL: Implementation of Attention-based Deep Multiple Instance Learning in PyTorch](https://github.com/AMLab-Amsterdam/AttentionDeepMIL)

```python
class Attention(nn.Module):
    def __init__(self):
        super(Attention, self).__init__()
        self.M = 500
        self.L = 128
        self.ATTENTION_BRANCHES = 1

        #统一特征提取层
        self.feature_extractor_part1 = nn.Sequential( 
            nn.Conv2d(1, 20, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2),
            nn.Conv2d(20, 50, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2)
        )
		
        #实例编码，将每个实例统一投影到隐藏层
        self.feature_extractor_part2 = nn.Sequential(
            nn.Linear(50 * 4 * 4, self.M),
            nn.ReLU(),
        )

        #注意力分数计算，将每个实例投影为1个分数（分数数量由ATTENTION_BRANCHES参数控制）
        self.attention = nn.Sequential(
            nn.Linear(self.M, self.L), # matrix V
            nn.Tanh(),
            nn.Linear(self.L, self.ATTENTION_BRANCHES) # matrix w (or vector w if self.ATTENTION_BRANCHES==1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(self.M*self.ATTENTION_BRANCHES, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = x.squeeze(0)

        H = self.feature_extractor_part1(x) #in:[K, 1, 28, 28], out:[K, 50, 4, 4]
        H = H.view(-1, 50 * 4 * 4)
        H = self.feature_extractor_part2(H)  # Kx500

        A = self.attention(H)  # Kx1 (ATTENTION_BRANCHES = 1)
        A = torch.transpose(A, 1, 0)  # 1xK,对应每个实例的分数
        A = F.softmax(A, dim=1)  # softmax包内实例得分

        Z = torch.mm(A, H)  # 根据K个分数，对K个隐藏层进行加权求和，得到1x500的最终聚合特征

        Y_prob = self.classifier(Z)	#将聚合特征投影为1维概率
        Y_hat = torch.ge(Y_prob, 0.5).float() #概率>0.5表表示包为正包

        return Y_prob, Y_hat, A

    # 简单计算预测误差
    def calculate_classification_error(self, X, Y):
        Y = Y.float()
        _, Y_hat, _ = self.forward(X)
        error = 1. - Y_hat.eq(Y).cpu().float().mean().data.item()

        return error, Y_hat

    # 二元交叉熵计算
    def calculate_objective(self, X, Y):
        Y = Y.float()
        Y_prob, _, A = self.forward(X)
        Y_prob = torch.clamp(Y_prob, min=1e-5, max=1. - 1e-5)
        neg_log_likelihood = -1. * (Y * torch.log(Y_prob) + (1. - Y) * torch.log(1. - Y_prob))  # negative log bernoulli

        return neg_log_likelihood, A
```

以上就是一个简单的基于CNN的ABMIL，其实其中的MIL就可以理解为在普通模型最后添加了某种聚合算法。以上代码中，输入为[K, 1, 28, 28]，k为实例个数（也就是说该模型输入就是已经划分好的实例，而不是整包），而不是batchsize，这意味着该模型每次forward都只能计算一个包，而无法直接设置大于1的batchsize。也就是说，在CNN阶段，实例个数k可以被视作是batchsize。而对于该模型，最简单的方式是通过梯度积累的方式训练模型，虽然效率不会太高。

btw，该代码还提供了另一个注意力计算方式，采用门控的方式，计算更加灵活：

```python
......
    
    self.attention_V = nn.Sequential(
        nn.Linear(self.M, self.L), # matrix V
        nn.Tanh()
    )

    self.attention_U = nn.Sequential(
        nn.Linear(self.M, self.L), # matrix U
        nn.Sigmoid()
    )

    self.attention_w = nn.Linear(self.L, self.ATTENTION_BRANCHES) # matrix w (or vector w if self.ATTENTION_BRANCHES==1)

    self.classifier = nn.Sequential(
        nn.Linear(self.M*self.ATTENTION_BRANCHES, 1),
        nn.Sigmoid()
    )

def forward(self, x):
    x = x.squeeze(0)

    H = self.feature_extractor_part1(x)
    H = H.view(-1, 50 * 4 * 4)
    H = self.feature_extractor_part2(H)  # 相同的隐藏层

    A_V = self.attention_V(H)  # KxL 注意力特征，使用tanh表示特征
    A_U = self.attention_U(H)  # KxL 注意力门控，使用sigmoid表示门控，压低低值，保留高值
    A = self.attention_w(A_V * A_U) # Kx1  将门控结果（逐元素相乘）进行打分
    A = torch.transpose(A, 1, 0) 
    A = F.softmax(A, dim=1)  # softmax
    Z = torch.mm(A, H)  # 1x500，所有实例的聚合特征
    
......
```



## 参考文献

1. Carbonneau, M.-A., et al. *Multiple Instance Learning: A Survey of Problem Characteristics and Applications*. [arXiv 预印本](https://arxiv.org/abs/1612.03365)；期刊版本：Pattern Recognition, 77, 329–353, 2018。
2. Ilse, M., Tomczak, J., & Welling, M. *Attention-based Deep Multiple Instance Learning*. ICML 2018, 2127–2136. [论文与 PDF](https://proceedings.mlr.press/v80/ilse18a.html)。
