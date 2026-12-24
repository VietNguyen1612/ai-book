[Back to chapter](README.md) | [Back to book](../../README.md)

# 7.4 Transformer blocks and mixture of experts

A transformer block adds the output of attention and then of a feed-forward network to a running vector for each token. Mixture-of-experts models replace the feed-forward network with many, and use only a few per token.

[Lesson 7.2](attention-and-position.md) covered attention, the part of a transformer that moves information *between* tokens. Attention is only half of each layer, and in most models it holds the smaller half of the parameters. This lesson assembles the whole block, counts its parameters, and explains the design behind model descriptions such as “400 billion parameters, 17 billion active”. You need that vocabulary to estimate what a model will cost to run.

## Learning objectives

After this lesson you can:

- trace one token's vector through a transformer block, including residual connections and normalization;
- apply layer normalization by hand;
- count the parameters of a block and say where most of them are;
- explain how a mixture-of-experts layer routes tokens, and why total and active parameters matter for different costs.

## Anatomy of a block

Each token enters the block as a vector x of size d and leaves as a vector of the same size. The block has two sublayers:

```
x ──┬──► normalize ──► attention ─────► (+) ──┬──► normalize ──► feed-forward ──► (+) ──► to the next block
    └──────────── residual ─────────────►┘    └──────────── residual ─────────────►┘
```

In equations:

```
x = x + Attention(Norm(x))      tokens exchange information
x = x + FeedForward(Norm(x))    each token is processed on its own
```

A model stacks tens of these blocks. After the last one, a final normalization and a dense layer turn each vector into logits over the vocabulary (lesson 7.3).

### Residual connections

Each sublayer *adds* to x instead of replacing it. That has two benefits:

- **Gradients survive depth.** The derivative of x + F(x) is 1 + F′(x), so some gradient always passes straight through, even when F′ is tiny. This addresses the vanishing gradients of [lesson 5.2](../05-deep-learning/activations-and-backpropagation.md).
- **Each layer learns a correction.** A layer with nothing useful to add can output values near zero and leave x unchanged.

It helps to picture x as a shared notepad. Every sublayer reads it and writes a small update.

### Normalization

Adding updates layer after layer lets the numbers drift to very different scales, which makes training unstable. **Layer normalization** rescales each token's vector before a sublayer reads it:

```
LayerNorm(x) = g × (x − mean(x)) / √(variance(x) + ε) + b
```

The mean and variance are taken over the coordinates of *one token's* vector, and g and b are learned per coordinate. Because it never looks at other examples, it behaves the same in training and evaluation, unlike the batch normalization in [lesson 5.3](../05-deep-learning/training-and-regularization.md). Many recent models use **RMSNorm**, a cheaper version that skips the mean and divides by the root mean square.

### The feed-forward network

The second sublayer is the dense network from Chapter 5, applied to each token separately:

```
FeedForward(x) = W₂ · activation(W₁ · x)      W₁: d → 4d,   W₂: 4d → d
```

It widens the vector, applies a nonlinearity and narrows it again. The factor of 4 is traditional. Many models use a gated variant with a slightly different width, but the role is the same: attention gathers context, and the feed-forward network works on what was gathered.

## Counting parameters

Ignoring biases and the small normalization parameters, a standard block has:

| Part | Matrices | Parameters |
|---|---|---|
| Attention | Query, key, value and output, each d × d | 4d² |
| Feed-forward | d × 4d and 4d × d | 8d² |
| **Block** | | **12d²** |

So two thirds of the block is feed-forward. For d = 768 and 12 blocks, that is 12 × 12 × 768² ≈ 85 million parameters. A 50,000-token vocabulary adds an embedding table of 50,000 × 768 ≈ 38 million, for about 123 million in total.

## Mixture of experts

A larger feed-forward network stores more, but every token pays for all of it. A **mixture-of-experts (MoE)** layer breaks that link. It holds several feed-forward networks, called **experts**, and a small **router** that picks a few of them for each token:

1. The router, a dense layer, scores every expert for this token.
2. Softmax turns the scores into weights, and only the top k experts are kept (often 1 to 8).
3. The chosen experts process the token, and their outputs are mixed using the weights.

Experts are not hand-assigned topics. There is no “billing expert”. The router and the experts learn together, and the split that emerges is often hard to interpret.

### Keeping experts balanced

Left alone, a router tends to favour a few experts. Those get more training, so they get chosen even more. Training therefore adds a **load-balancing loss** that is lowest when tokens spread evenly. Some designs also cap how many tokens one expert accepts per batch, and tokens over the cap skip the layer through the residual connection.

### Total versus active parameters

| Cost | Depends on | Why |
|---|---|---|
| Memory to host the model | **Total** parameters | Any token may need any expert, so all must be loaded |
| Compute per token | **Active** parameters | Only the chosen experts run |
| Quality | Both, and the training data | A sparse model is usually weaker than a dense one of the same total size, and stronger than a dense one of the same active size |

If you call a hosted model, this mostly explains prices and speeds. If you host one yourself, plan memory from the total and speed from the active count. An MoE model with few requests wastes a lot of memory on idle experts.

## Worked example

A block with d = 1,024 has 12.6 million parameters. Replacing its feed-forward network with eight experts and using two per token raises the total to 71.3 million but the active count to only 21.0 million.

**Counting.** Attention has 4 × 1,024² = 4,194,304 parameters, and one feed-forward network has 8 × 1,024² = 8,388,608.

| Design | Total | Active per token |
|---|---|---|
| Dense | 4.19M + 8.39M = **12.6M** | 12.6M |
| MoE, 8 experts, top 2 | 4.19M + 8 × 8.39M = **71.3M** | 4.19M + 2 × 8.39M = **21.0M** |

The router adds 1,024 × 8 = 8,192 parameters, which is negligible. Compared with the dense block, memory grows 5.7 times and compute per token 1.7 times.

**Routing one token.** Suppose the router gives four experts the weights 0.5, 0.25, 0.125 and 0.125.

1. Keep the top 2: 0.5 and 0.25.
2. Renormalize: 0.5 / 0.75 = 2/3 and 0.25 / 0.75 = 1/3.
3. If those experts output 6 and 3 for some coordinate, the layer outputs 2/3 × 6 + 1/3 × 3 = **5**.

Designs differ in step 2. Some use the original weights without renormalizing.

**Normalizing one vector.** For x = (2, 2, 6, 6), the mean is 4 and the variance is 4, so the standard deviation is 2 and the normalized vector is (−1, −1, 1, 1), before the learned g and b. If the sublayer then outputs (0.5, 0, 0, −0.5), the residual connection adds it to the *original* x, giving (2.5, 2, 6, 5.5).

## In Python

```python
import math


def layer_norm(x, eps=1e-5):
    mean = sum(x) / len(x)
    var = sum((v - mean) ** 2 for v in x) / len(x)
    return [(v - mean) / math.sqrt(var + eps) for v in x]


def with_residual(x, sublayer):
    """Pre-norm residual step: the update is added to the original x."""
    return [a + b for a, b in zip(x, sublayer(layer_norm(x)))]


x = [2, 2, 6, 6]
print([round(v, 2) for v in layer_norm(x)])                # [-1.0, -1.0, 1.0, 1.0]
print(with_residual(x, lambda h: [0.5, 0.0, 0.0, -0.5]))  # [2.5, 2.0, 6.0, 5.5]


def block_params(d, experts=1, active=1):
    attention, feed_forward = 4 * d * d, 8 * d * d
    router = d * experts if experts > 1 else 0
    return (attention + experts * feed_forward + router,
            attention + active * feed_forward + router)


print(block_params(1024))                       # (12582912, 12582912)
print(block_params(1024, experts=8, active=2))  # (71311360, 20979712)


def moe(weights, expert_outputs, k):
    top = sorted(range(len(weights)), key=lambda i: -weights[i])[:k]
    total = sum(weights[i] for i in top)
    return sum(weights[i] / total * expert_outputs[i] for i in top)


print(round(moe([0.5, 0.25, 0.125, 0.125], [6, 3, 99, 99], k=2), 2))  # 5.0
```

The outputs of 99 never matter. Those experts were not chosen, so a real system would not have computed them.

## Common pitfalls

- **Adding the residual to the normalized vector.** The update is added to the original x. Normalization only affects what the sublayer reads.
- **Confusing layer and batch normalization.** Layer normalization works within one token's vector and does not depend on the batch.
- **Sizing hardware from active parameters.** Every expert must be in memory, even if each token uses two.
- **Comparing models by total parameters alone.** A dense and a sparse model with the same total have very different costs and quality.
- **Assuming experts match human topics.** Do not build product logic on which expert was chosen.

## Key takeaways

- A block is attention plus a feed-forward network, each reading a normalized copy of x and adding its output back to x.
- Residual connections keep gradients flowing, and normalization keeps scales stable.
- A standard block has about 12d² parameters, two thirds of them in the feed-forward network.
- Mixture of experts stores many feed-forward networks but runs a few per token: memory follows total parameters, compute follows active ones.

## Check your understanding

1. A sublayer outputs all zeros. What does the block step return, and why is that useful in a very deep network?
2. Normalize x = (1, 1, 5, 5) with layer normalization, ignoring g, b and ε.
3. A block has d = 2,048. How many parameters are in its attention, its feed-forward network and the whole block?
4. A model is described as 400 billion parameters with 17 billion active. At 2 bytes per parameter, how much memory do the weights need? Which figure tells you about speed?

<details markdown="1">
<summary>Answers</summary>

1. It returns x unchanged, because x + 0 = x. Extra layers can start out harmless and learn a useful correction gradually, and the gradient still passes through the addition.
2. The mean is 3 and every coordinate is 2 away from it, so the standard deviation is 2 and the result is **(−1, −1, 1, 1)**.
3. d² = 4,194,304. Attention is 4d² ≈ **16.8 million**, the feed-forward network is 8d² ≈ **33.6 million**, and the block is 12d² ≈ **50.3 million**.
4. All 400 billion must be loaded: 400 × 10⁹ × 2 bytes = **800 GB**. The 17 billion active parameters indicate the compute per token, and therefore speed.

</details>

*Last reviewed: 2026-12-24*

**Next** → [7.5 Reasoning and multimodal models](reasoning-and-multimodal-models.md)
