[Back to chapter](README.md) | [Back to book](../../README.md)

# 3.2 Linear and logistic models

Linear regression predicts a numeric target such as wait time. Logistic regression passes a weighted sum through a sigmoid to estimate a binary outcome probability.

Linear models are the workhorses of applied machine learning. They train in seconds, their weights can be read and explained, and they are surprisingly hard to beat on well-engineered features. They are also the building block of every neural network layer (Chapter 5), so the intuitions here carry forward.

## Learning objectives

After this lesson you can:

- write the prediction formula for linear and logistic regression;
- convert between probabilities, odds and logits;
- interpret a logistic weight as a multiplicative change in odds;
- explain what the training loss rewards and why regularization helps.

## Linear regression

Linear regression predicts a number as a weighted sum of features plus a bias:

```
ŷ = w · x + b = w₀x₀ + w₁x₁ + … + b
```

To predict resolution time in hours, the features might be the number of attachments, a billing indicator and the customer's prior ticket count. Training chooses w and b to minimize **mean squared error** over the training rows:

```
MSE = (1/n) Σ (ŷᵢ − yᵢ)²
```

This is the loss from [lesson 1.3](../01-mathematics-for-ai/gradients-and-learning-rates.md), summed over many examples. Each weight has a direct reading: *holding the other features fixed*, one more attachment adds w₀ hours to the prediction.

## Logistic regression

For a yes/no outcome such as “is this ticket urgent?”, a raw weighted sum can be any number, but a probability must lie between 0 and 1. Logistic regression computes the weighted sum, called the **logit** z, and squashes it with the **sigmoid**:

```
z = w · x + b
p = σ(z) = 1 / (1 + e^(−z))
```

Key values of the sigmoid:

| z | σ(z) |
|---|---|
| −∞ | 0 |
| −ln 3 ≈ −1.10 | 0.25 |
| 0 | 0.5 |
| ln 3 ≈ 1.10 | 0.75 |
| +∞ | 1 |

### Odds and logits

The **odds** of an event are p / (1 − p). A probability of 0.75 has odds 3 (“3 to 1”). The logit is the natural log of the odds:

```
z = ln(p / (1 − p))
```

This is why logistic regression is easy to interpret: the model is *linear in log-odds*. Adding w to z multiplies the odds by e^w. A weight of ln 3 ≈ 1.10 triples the odds, and a weight of −ln 2 halves them.

## Worked example

A logit of zero maps to 0.5. Adding a feature with weight ln(3) triples the odds, moving that prediction to 0.75. The same feature shifts a starting probability of 0.25 to 0.5.

Step by step:

1. **Start at z = 0.** p = σ(0) = 0.5, odds = 0.5 / 0.5 = 1.
2. **The word “outage” appears once,** weight ln 3. Now z = ln 3, so the odds are 1 × 3 = 3 and p = 3 / (3 + 1) = **0.75**.
3. **A different ticket starts at p = 0.25,** odds = 0.25 / 0.75 = 1/3 and z = −ln 3. Adding ln 3 gives z = 0, odds 1, p = **0.5**.

The same feature added 0.25 probability points in the first case and 0.25 in the second, but that is a coincidence of symmetric numbers. Start at p = 0.9 (odds 9) and tripling the odds gives 27, so p = 27/28 ≈ 0.964, only 0.064 higher. **The effect is constant in odds and varies in probability.** Near 0 or 1, the same evidence moves the probability less.

## Training logistic regression

The model is trained by minimizing **log loss** (also called binary cross-entropy):

```
loss = −[y ln p + (1 − y) ln(1 − p)]
```

For an urgent ticket (y = 1), the loss is −ln p. Predicting p = 0.9 costs 0.105, while p = 0.1 costs 2.303. Confident mistakes are punished heavily. The gradient with respect to the logit is simply p − y, so the update pushes z up for positives that were under-predicted and down for negatives that were over-predicted.

### Regularization

With many sparse features, such as one per word, the model can memorize: it assigns a huge weight to a word that appeared in only two urgent training tickets. **L2 regularization** adds λ Σ wⱼ² to the loss and pulls all weights toward zero. **L1 regularization** adds λ Σ |wⱼ| and drives many weights to exactly zero, which yields a sparse, more readable model. The strength λ is tuned on validation data. In scikit-learn the parameter is `C = 1/λ`, so *smaller* C means *stronger* regularization.

## In Python

```python
import math


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def logit(p):
    return math.log(p / (1 - p))


def predict(weights, bias, x):
    z = sum(w * xi for w, xi in zip(weights, x)) + bias
    return sigmoid(z)


print(sigmoid(0))                              # 0.5
print(round(sigmoid(math.log(3)), 2))          # 0.75
print(round(sigmoid(logit(0.25) + math.log(3)), 2))  # 0.5
print(round(sigmoid(logit(0.9) + math.log(3)), 3))   # 0.964


# A few steps of gradient descent on one urgent ticket with one feature.
w, b, lr = 0.0, 0.0, 0.5
x, y = 1.0, 1
for step in range(3):
    p = predict([w], b, [x])
    w -= lr * (p - y) * x
    b -= lr * (p - y)
    print(step, round(p, 3), round(w, 3))
```

## Common pitfalls

- **Reading weights of correlated features.** If “refund” and “refunded” always co-occur, the model can split the weight between them arbitrarily. Neither weight alone means much.
- **Comparing weights across unscaled features.** A weight per day of account age and a weight per attachment are in different units. Standardize first if you want to compare magnitudes.
- **Treating outputs as calibrated by default.** Regularization and class reweighting distort probabilities. Lesson 4.2 shows how to check.
- **Forgetting interactions.** “Charge” means different things for billing and hardware products. A linear model needs an explicit `product × charge` feature to capture that, which motivates trees in the next lesson.

## Key takeaways

- Linear regression predicts numbers with a weighted sum. Logistic regression turns that sum into a probability with the sigmoid.
- The logit is log-odds. A weight w multiplies the odds by e^w.
- The same weight moves probabilities by different amounts depending on the starting point.
- Log loss punishes confident errors, and regularization keeps weights from memorizing rare features.

## Check your understanding

1. What happens to the odds when the feature appears twice in a count model?
2. A ticket has p = 0.2. A feature with weight ln 2 is added. What is the new probability?
3. Why is log loss for p = 0.01 on a positive example so much larger than for p = 0.4?
4. Your model has 50,000 word features and 2,000 training tickets. Which regularization would you try first, and why?

<details markdown="1">
<summary>Answers</summary>

1. The logit increases by 2 ln 3, so the odds are multiplied by 3² = **9**. A count feature contributes once per occurrence, which is why repeated words can dominate. Consider capping counts or using presence (0/1) features.
2. The odds go from 0.25 to 0.5, so p = 0.5 / 1.5 = **1/3 ≈ 0.33**.
3. −ln 0.01 ≈ 4.6 against −ln 0.4 ≈ 0.92. The logarithm grows without bound as p → 0, so near-certain wrong predictions dominate the loss.
4. L1, or a strong L2 tuned on validation data. With far more features than examples, most words are noise. L1 zeroes them out and leaves a short list of interpretable terms.

</details>

*Last reviewed: 2026-12-16*

**Next** → [3.3 Trees and ensembles](trees-and-ensembles.md)
