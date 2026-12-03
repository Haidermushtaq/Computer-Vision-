# Lab 13: Answers

Haider Mushtaq (FA23-BAI-044)

Part 01 is the notebook and its results. See [`README.md`](README.md).

This file explains what Part 02 and Part 03 worked out. Part 02 is a hand trace
on a tiny 3-patch example. Part 03 is four conceptual questions.

Personalization: the roll part 044 has non-zero digits 4 and 4, so d1 = 4, d2 = 4
and random_seed = (4 x 10) + 4 = 44.

---

## Part 02: Handwritten analytical trace

The worked example uses three 1 x 2 patch vectors, a 2 x 2 embedding matrix, a CLS
token and a 4 x 2 positional embedding matrix.

$$x_1 = [4\ 0],\quad x_2 = [0\ 4],\quad x_3 = [1\ 1],\quad E = \begin{bmatrix}1&1\\2&0\end{bmatrix},\quad z_0 = [1\ 0]$$

Rows of every 4 x 2 matrix are ordered CLS, Patch 1, Patch 2, Patch 3.

### Q1. Linear projection and positional encoding

Each patch is projected with $z_i = x_i E$, giving $z_1 = [4\ 4]$, $z_2 = [8\ 0]$ and
$z_3 = [3\ 1]$. The CLS token is prepended as a row, then the positional embeddings
are added element by element.

$$Z_0 = \begin{bmatrix}1&0\\4&4\\8&0\\3&1\end{bmatrix} + \begin{bmatrix}0&0\\1&0\\0&1\\1&1\end{bmatrix} = \begin{bmatrix}1&0\\5&4\\8&1\\4&2\end{bmatrix}$$

That 4 x 2 matrix is the encoder input.

### Q2. Scaled self-attention score matrix

With $W_Q = I$ the query matrix is unchanged, so $Q = Z_0$. The key matrix uses
$W_K = \begin{bmatrix}1&0\\0&0\end{bmatrix}$, which keeps the first column and zeroes the
second, so each row $[a\ b]$ becomes $[a\ 0]$.

Because every key has a zero second coordinate, each score reduces to the product of
the two first coordinates. Dividing by $\sqrt{d_k} = \sqrt{2}$ gives the score matrix.
The CLS row is:

| CLS attends to | CLS | Patch 1 | Patch 2 | Patch 3 |
|---|---|---|---|---|
| Score | 0.71 | 3.54 | 5.66 | 2.83 |

The matrix is symmetric in this example, which follows from $Q = Z_0$ and the
particular $W_K$ used.

### Q3. Positional permutation analysis

Swapping the positional rows of Patch 1 and Patch 2 changes the encoder input to:

$$Z'_0 = \begin{bmatrix}1&0\\4&5\\9&0\\4&2\end{bmatrix}$$

Patch 1 goes from $[5\ 4]$ to $[4\ 5]$ and Patch 2 from $[8\ 1]$ to $[9\ 0]$. No patch
content changed. Only the position information moved. Recomputing the scores:

| CLS attends to | CLS | Patch 1 | Patch 2 | Patch 3 |
|---|---|---|---|---|
| Original | 0.71 | 3.54 | 5.66 | 2.83 |
| After swap | 0.71 | 2.83 | 6.36 | 2.83 |
| Change | 0 | $-1/\sqrt{2}$ | $+1/\sqrt{2}$ | 0 |

The reason is narrow and easy to state. $W_K$ zeroes the second column and the CLS
query is $[1\ 0]$, so every CLS score is just the first coordinate of the key divided
by $\sqrt{2}$. The swap moves the positional $+1$ in that first column from Patch 1 to
Patch 2, so one key drops from 5 to 4 and the other rises from 8 to 9. Patch 1 now
ties with Patch 3.

After softmax the CLS attention goes from about [0.006, 0.101, 0.843, 0.050] to
about [0.003, 0.027, 0.942, 0.027], so CLS concentrates even harder on Patch 2.
The conclusion is that positional embeddings directly control where CLS looks, even
when no patch content changes at all.

---

## Part 03: Conceptual analysis

### Q1. The inductive bias trap

Shuffling the 4 x 4 grid destroys global layout but leaves the inside of each 8 x 8
block intact. A CNN uses 3 x 3 filters with shared weights, so it mainly learns local
detectors such as fur, feathers, metal edges and sky. Those local patterns survive
shuffling, and CNNs are known to lean on texture more than overall shape, so in theory
they lose less. A ViT adds a learned positional embedding to every patch and connects
all patches through self-attention from the first layer, so it learns global
relationships such as "head above body". Shuffling creates content and position pairs
the model never saw, so in theory it should fall further.

The answer flags honestly that this lab's run went the other way, and gives the reason:
each 8 x 8 shuffled block still contains four whole 4 x 4 ViT patches, and a small ViT
trained on little data may never have learned to use position strongly. The Part 01
numbers back this up, with the CNN dropping 23.00 points and the ViT dropping 1.20.

### Q2. Small-data regime bottleneck

A ViT starts with almost no assumptions about images. Attention can link any patch to
any other, and positional embeddings start random, so the model does not begin by
knowing that neighbouring pixels belong together. It has to learn that from data, which
is why ViTs normally need large-scale pre-training or heavy augmentation. With 500
images per class there is not enough signal, so it fits the training set and
generalises poorly.

A CNN gets two spatial biases for free:

* Locality. Each neuron sees only a small neighbourhood, because nearby pixels are
  related. Wider context is built up through layers and pooling.
* Translation equivariance. The same kernel runs at every position, so a feature is
  found wherever it appears. Pooling adds some translation invariance on top.

A ViT has neither by design. Only the patch split gives it weak locality.

### Q3. Ablating positional embeddings

With $E_{pos} = 0$ the encoder becomes permutation equivariant in its patch tokens and
the CLS prediction becomes permutation invariant. Shuffling the input patches then gives
exactly the same output.

The derivation uses a permutation matrix $P$ with $P^\top P = I$. Patch embedding acts
per row, so $(PX)E = P(XE)$. For attention:

$$\text{softmax}\left(P A P^\top\right) P V = P\,\text{softmax}(A)\,V = P \cdot \text{Attn}(X)$$

LayerNorm, the MLP and the residual connections all act on each token separately, so
they commute with $P$ as well. The CLS output is a weighted sum over all tokens, and a
sum does not care about the order of its terms, so the final prediction is unchanged.

The framing is that an ordered sequence (a, b, c) differs from (c, a, b), but the set
{a, b, c} does not. Without positional embeddings the ViT only sees which patches are
present, not where. It is a bag of patches. Positional embeddings are what turn the set
back into an ordered sequence. Accuracy can still stay high on texture-dominated data,
because the class is often guessable from which local patterns exist.

### Q4. Quadratic memory scaling

With patch size 4, the token count is $N = (H/4) \times (W/4)$.

| Image | Tokens | Attention entries ($N^2$) |
|---|---|---|
| 32 x 32 | 8 x 8 = 64 | 4,096 |
| 64 x 64 | 16 x 16 = 256 | 65,536 |

The attention matrix grows by a factor of 16, since $65{,}536 / 4{,}096 = 16 = 4^2$.
Counting the CLS token gives $65^2 = 4{,}225$ against $257^2 = 66{,}049$, a factor of
about 15.6, which approaches 16.

The cause is that every query is compared with every key, so there are $N^2$ dot
products and all $N^2$ scores must be stored for the softmax and for backpropagation.
Memory is $O(N^2)$ and compute is $O(N^2 d)$. Because $N$ itself grows with the square
of the image side, doubling the side multiplies the attention cost by 16. That is why
high-resolution ViTs use larger patches or windowed attention.
