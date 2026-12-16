[Back to chapter](README.md) | [Back to book](../../README.md)

# 3.3 Trees and ensembles

Decision trees partition examples by asking threshold questions. A second split can give a feature different effects in different branches.

Linear models add up evidence. Trees ask questions in sequence, so the meaning of later questions depends on earlier answers. That makes them natural for **interactions**, situations where a feature matters differently in different contexts. Ensembles of trees, random forests and gradient boosting, remain among the strongest models for tabular data.

## Learning objectives

After this lesson you can:

- trace a prediction through a decision tree;
- compute Gini impurity and choose the better of two splits;
- explain how depth controls overfitting;
- contrast bagging (random forests) with boosting.

## How a tree predicts

A decision tree is a flowchart. Each internal node tests one feature against a threshold (“attachments ≤ 2?”) or a category (“product = billing?”). Each leaf stores a prediction, such as the majority class or the class proportions of the training tickets that reached it.

```
                 product = billing?
                 /                \
               yes                 no
               /                     \
     contains "charge"?        contains "charge"?
       /         \               /          \
     yes          no           yes           no
  payment     account      hardware       general
  dispute     question     (battery)      support
```

To predict, start at the root and follow the answers until you reach a leaf. No arithmetic is needed, which makes single trees easy to explain to a support lead.

## How a tree is grown

Training is greedy. At each node, try every candidate split and keep the one that makes the child nodes **purest**. A common purity measure for classification is **Gini impurity**:

```
Gini = 1 − Σₖ pₖ²
```

where pₖ is the fraction of tickets in class k at that node. A node of all-billing tickets has Gini 0. A 50/50 node has Gini 0.5. The quality of a split is the size-weighted average Gini of its children, and lower is better.

### Comparing two splits

A node holds 10 tickets: 5 billing and 5 technical (Gini 0.5).

- **Split A, “contains refund”:** left has 4 billing and 1 technical, right has 1 billing and 4 technical. Each child has Gini 1 − (0.8² + 0.2²) = 0.32. The weighted average is **0.32**.
- **Split B, “has attachment”:** left has 3 billing and 3 technical (Gini 0.5), right has 2 billing and 2 technical (Gini 0.5). The weighted average is **0.5**, no improvement.

The tree picks split A and repeats on each child until a stopping rule triggers, for example maximum depth, minimum tickets per leaf, or no split improving impurity.

## Worked example

Split on product first, then check for the word charge. In a billing product this may signal a payment dispute. In a battery product it can mean a hardware issue. A random forest averages many trees trained with randomized inputs to reduce variance.

The diagram above is this example. A logistic regression with a single weight for “charge” must choose one direction for it across all products. The tree gives “charge” a different meaning in each branch without anyone writing an interaction feature. The cost is data: each branch learns from only the tickets that reach it, so deep trees end up with tiny leaves.

## Overfitting and depth

A tree can keep splitting until every leaf holds one training ticket, reaching 100% training accuracy. Such a tree has memorized noise: a split on `ticket_id ≤ 48213` or on an agent's name fits training data perfectly and fails on new tickets.

Controls include:

- **`max_depth`** limits the number of questions per path;
- **`min_samples_leaf`** requires enough tickets to support each leaf;
- **pruning** removes branches that do not improve validation performance.

Even well-tuned single trees are **high-variance**: retraining on a slightly different sample can produce a very different tree. Ensembles address that.

## Ensembles

### Bagging and random forests

A **random forest** trains many trees, each on a bootstrap sample (rows drawn with replacement) and with only a random subset of features considered at each split. Individual trees overfit in different directions, and averaging their votes cancels much of that noise. Forests are robust defaults: they need little tuning, handle mixed feature types, and do not need scaled features.

### Boosting

**Gradient boosting** (XGBoost, LightGBM, CatBoost) builds trees *sequentially*. Each new shallow tree is fitted to the errors (the gradients of the loss) of the ensemble so far, and its contribution is scaled by a learning rate. Boosting often wins on tabular benchmarks, but it has more knobs to tune: number of trees, depth, learning rate and early stopping on validation loss.

| | Random forest | Gradient boosting |
|---|---|---|
| Trees built | Independently, in parallel | Sequentially, each correcting the last |
| Main effect | Reduces variance | Reduces bias |
| Tuning effort | Low | Moderate |
| Overfits with more trees? | Rarely | Yes, so use early stopping |

### Interpreting ensembles

You can no longer read one flowchart. Common tools include **feature importance** (how much each feature reduced impurity, which is biased toward high-cardinality features), **permutation importance** (how much validation accuracy drops when a feature is shuffled) and per-prediction explanations such as SHAP values.

## In Python

```python
def gini(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    return 1 - sum((labels.count(k) / n) ** 2 for k in set(labels))


def split_score(left, right):
    n = len(left) + len(right)
    return len(left) / n * gini(left) + len(right) / n * gini(right)


split_a = (["bill"] * 4 + ["tech"], ["bill"] + ["tech"] * 4)
split_b = (["bill"] * 3 + ["tech"] * 3, ["bill"] * 2 + ["tech"] * 2)
print(round(split_score(*split_a), 2))  # 0.32
print(round(split_score(*split_b), 2))  # 0.5
```

With scikit-learn, `DecisionTreeClassifier(max_depth=4)`, `RandomForestClassifier(n_estimators=300)` and `HistGradientBoostingClassifier()` follow the same `fit`/`predict` interface as the logistic model from lesson 3.2. That makes it cheap to compare all three on the same validation split.

## Common pitfalls

- **Identifier features.** Ticket, customer or product IDs let trees memorize. Remove them or evaluate on unseen groups.
- **Trusting impurity importance.** Features with many unique values look important even when they are noise. Prefer permutation importance on validation data.
- **Unbounded boosting.** Training error keeps falling as trees are added. Use early stopping on validation loss.
- **Expecting extrapolation.** Trees predict constants per leaf, so they cannot forecast values beyond the training range, such as wait times during an unprecedented surge.

## Key takeaways

- Trees ask sequential threshold questions, which captures interactions without hand-built features.
- Splits are chosen greedily to reduce impurity, and depth limits control overfitting.
- Random forests average independent randomized trees to reduce variance. Boosting adds trees that correct earlier errors.
- Validate on unseen groups to catch trees that memorize identifiers.

## Check your understanding

1. Which validation slice would reveal a tree that memorized product IDs?
2. Compute the Gini impurity of a node with 6 billing, 3 technical and 1 account ticket.
3. Why does a random forest consider only a random subset of features at each split?
4. Your boosted model's training loss keeps falling while validation loss rises after 200 trees. What do you do?

<details markdown="1">
<summary>Answers</summary>

1. Tickets for products that never appeared in training, or that are held out as a group. A tree that relied on product IDs will route those tickets poorly compared with products it has seen.
2. 1 − (0.6² + 0.3² + 0.1²) = 1 − (0.36 + 0.09 + 0.01) = **0.54**.
3. Otherwise, every tree would split on the same strongest features and the trees would be highly correlated. Averaging correlated trees removes little variance. Feature subsampling makes the trees more diverse.
4. Use early stopping: keep the model at the validation minimum (about 200 trees). Then consider a lower learning rate with more trees, shallower trees, or stronger regularization.

</details>

*Last reviewed: 2026-12-16*

**Next** → [Chapter 3 lab](homework/questions.md)
