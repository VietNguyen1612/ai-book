[Back to chapter](README.md) | [Back to book](../../README.md)

# 2.2 Features and preprocessing

Fit transformations on the training partition. Persist the fitted values alongside the model so prediction uses the same units.

Raw ticket data arrives as text, categories, timestamps and numbers on wildly different scales. **Features** are the numeric inputs a model actually sees, and **preprocessing** is the code that turns raw fields into them. Preprocessing is part of the model: if it differs between training and serving, the model receives inputs it was never trained on.

## Learning objectives

After this lesson you can:

- distinguish fitting a transformation from applying it;
- center and scale numeric features using training statistics only;
- encode categories, including ones never seen in training;
- package preprocessing with the model so that training and serving match.

## Fit versus transform

Most preprocessing steps have two phases:

1. **Fit.** Learn parameters from data, such as a mean, a standard deviation, a vocabulary or a list of categories.
2. **Transform.** Apply those fixed parameters to any row.

Fit only on the training partition. Then transform the training, validation, test and live data with the *same* fitted parameters. If you fit on all the data, the test set has influenced the features, and your test score is optimistic.

## Numeric features

### Centering and standardizing

**Centering** subtracts the training mean: x′ = x − μ. **Standardizing** also divides by the training standard deviation: z = (x − μ) / σ. After standardizing, a value of +2 means “two standard deviations above a typical training ticket”, whatever the original units.

Why bother? Gradient descent struggles when one feature ranges from 0 to 10,000 (account age in days) and another from 0 to 3 (number of attachments). Recall from [lesson 1.3](../01-mathematics-for-ai/gradients-and-learning-rates.md) that steep directions need small learning rates. Scaling puts all directions on a comparable footing. Tree models (Chapter 3) do not need it, but linear models and neural networks usually do.

### Skewed values

Resolution times and order amounts are often heavily right-skewed: most are small and a few are huge. A `log(1 + x)` transform compresses the tail so that a single 900-hour ticket does not dominate the mean. **Clipping** to a percentile range fitted on training data, for example the 1st to 99th, is another option.

### Missing values

Decide what missing *means*. An absent “order amount” on a login ticket is not zero. A common recipe fills the gap with the training median and adds a binary `amount_missing` feature so the model can learn that absence itself is informative.

## Categorical features

A product category such as `{"app", "web", "hardware"}` has no natural order, so mapping it to 0, 1, 2 invents a false ranking. **One-hot encoding** creates one binary column per category:

| product | is_app | is_web | is_hardware | is_other |
|---|---|---|---|---|
| app | 1 | 0 | 0 | 0 |
| hardware | 0 | 0 | 1 | 0 |
| smartwatch (unseen) | 0 | 0 | 0 | 1 |

The fitted vocabulary comes from training data. Any category outside it, such as a product launched last week, maps to an explicit `other` bucket. Rare training categories (say, fewer than 20 tickets) can also be folded into `other` to avoid noisy weights.

For categories with thousands of values, such as merchant IDs, alternatives include **hashing** into a fixed number of buckets or **learned embeddings** (Chapter 6).

## Text features

The simplest text features are counts, as in [lesson 1.1](../01-mathematics-for-ai/vectors-and-dot-products.md). A **bag of words** counts each vocabulary term, and **TF-IDF** down-weights words that appear in almost every ticket, such as “hello” or “please”. Both fit a vocabulary on training data. Words never seen during fitting are dropped or mapped to an unknown token. Later chapters replace counts with learned embeddings, but the fit/transform discipline stays the same.

## Worked example

Training resolution times of 2, 4 and 6 hours have mean 4. Centering a new observation of 10 gives 6. Including that observation during fitting would move the mean to 5.5 and leak test information.

Step by step:

1. **Fit** on training values {2, 4, 6}: μ = 12 / 3 = 4. The population standard deviation is σ = √((4 + 0 + 4) / 3) ≈ 1.633.
2. **Transform** the new value 10: centered 10 − 4 = **6**, standardized 6 / 1.633 ≈ **3.67**. This ticket is far slower than any training ticket, which is itself useful information.
3. **The leaky version.** Fitting on {2, 4, 6, 10} gives μ = 22 / 4 = **5.5**, and the centered value shrinks to 4.5. The outlier has pulled the reference point toward itself, so the test row looks less unusual than it really is. Across thousands of rows, this kind of contamination makes validation scores look better than production.

## In Python

```python
import json
import math


class Standardizer:
    def fit(self, values):
        n = len(values)
        self.mean = sum(values) / n
        var = sum((v - self.mean) ** 2 for v in values) / n
        self.std = math.sqrt(var) or 1.0  # avoid dividing by zero
        return self

    def transform(self, values):
        return [(v - self.mean) / self.std for v in values]

    def to_json(self):
        return json.dumps({"mean": self.mean, "std": self.std})


class OneHot:
    def fit(self, categories):
        self.vocab = sorted(set(categories)) + ["other"]
        return self

    def transform(self, category):
        key = category if category in self.vocab else "other"
        return [int(key == v) for v in self.vocab]


scaler = Standardizer().fit([2, 4, 6])
print([round(z, 2) for z in scaler.transform([10])])  # [3.67]
print(scaler.to_json())  # save this file next to the model weights

enc = OneHot().fit(["app", "web", "hardware", "app"])
print(enc.vocab)                    # ['app', 'hardware', 'web', 'other']
print(enc.transform("smartwatch"))  # [0, 0, 0, 1]
```

In scikit-learn, a `Pipeline` that chains a `StandardScaler`, a `OneHotEncoder(handle_unknown="ignore")` and a model gives you the same guarantees. Calling `fit` on the pipeline fits every step on training data only, and saving the pipeline saves the fitted statistics with the model.

## Training–serving skew

The most expensive preprocessing bugs come from two codebases: a notebook that builds training features and a service that rebuilds them at request time. Typical mismatches include:

- the service lowercases text and the notebook did not;
- a time zone conversion is applied in one place only;
- the service computes the mean from today's traffic instead of loading the training mean;
- a new category is encoded as a crash in one place and `other` in the other.

Prevent skew by sharing one preprocessing module between training and serving, saving fitted parameters as versioned artifacts, and logging a sample of live features to compare against training distributions (Chapter 11).

## Common pitfalls

- **Fitting on everything.** Any statistic computed from validation or test rows leaks information.
- **Re-fitting at serving time.** The model's weights assume the training mean, not today's mean.
- **Ordinal codes for nominal categories.** Product 2 is not “twice” product 1.
- **Unhandled unseen categories.** These crash the service or silently map to an arbitrary column.
- **Zero standard deviation.** A constant feature divides by zero. Guard against it and consider dropping the feature.

## Key takeaways

- Preprocessing has a fit phase and a transform phase. Fit on training data only.
- Scale numeric features for linear and neural models, and handle skew and missingness explicitly.
- One-hot encode nominal categories with a fitted vocabulary and an `other` bucket.
- Save fitted preprocessing with the model and share the code between training and serving.

## Check your understanding

1. Which transformation would you use for an unseen product category?
2. Training attachment counts are {0, 0, 1, 3}. What are the mean and the centered value for a new ticket with 5 attachments?
3. Why might you add an `amount_missing` column instead of filling missing amounts with 0?
4. Your service standardizes each request using the mean of the current batch of requests. What goes wrong when the batch has a single ticket?

<details markdown="1">
<summary>Answers</summary>

1. Map it to an explicit `other` (unknown) category whose column was present during training. Optionally, also fall back to a coarser feature such as product *family* that the new product shares with known ones.
2. The mean is 4 / 4 = 1, and the centered value is 5 − 1 = **4**.
3. Missing is not the same as zero. Login tickets have no order, and that absence is informative. The indicator lets the model learn a separate effect for “no amount”.
4. The batch mean equals the ticket's own value, so every feature becomes 0 no matter what the ticket says. Always load the training statistics.

</details>

*Last reviewed: 2026-12-16*

**Next** → [2.3 Time splits and leakage](time-splits-and-leakage.md)
