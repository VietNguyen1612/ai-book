[Back to chapter](README.md) | [Back to book](../../README.md)

# 7.5 Reasoning and multimodal models

Reasoning models spend extra output tokens working through a problem before they answer. Multimodal models turn images or audio into tokens that sit beside the text. Both cost more per request, so use them where they earn it.

Two kinds of ticket defeat the assistant so far. One needs several steps: “I returned two of the three items, one was on sale, and I paid partly with a gift card. What do I get back?” The other arrives as a photo of a cracked screen with the words “see attached”. This lesson covers the model capabilities that handle each, what they cost, and how to decide which tickets deserve them.

## Learning objectives

After this lesson you can:

- explain what reasoning tokens are and how they change cost, latency and context use;
- decide which tasks benefit from more computation at answer time, and measure whether they did;
- compute the effect of majority voting, and say when it backfires;
- estimate how many tokens an image uses, and choose between resizing and cropping;
- treat values read from images as untrusted input.

## Reasoning before answering

A language model does a fixed amount of computation per token (lesson 7.4). If the answer must be the very next token, a five-step refund calculation has to fit into one pass. Writing intermediate steps gives the model more computation and lets each step build on the last.

This idea has two forms:

- **Chain-of-thought prompting.** You ask an ordinary model to work step by step before answering.
- **Reasoning models.** The model is trained to do this by itself, typically with reinforcement learning on tasks whose answers can be checked, such as mathematics and code. It produces **reasoning tokens** first and the final answer after them. Many offer a setting for how much effort to spend.

### What it costs

Reasoning tokens are output tokens. They are generated one at a time, usually billed as output, and count toward the context window or output limit (check your provider's rules). If the output limit is too small, the model can use it all on reasoning and return no answer.

### When it helps

| Task | Extra reasoning? |
|---|---|
| Multi-step calculation, or rules with several interacting conditions | Usually worth testing |
| Planning tool calls, or debugging code | Usually worth testing |
| Routing a clear ticket, or extracting a field | Rarely: the answer needs one step |
| A fact missing from the context | No. Thinking longer does not supply evidence, so retrieve it (Chapter 8) |

Research on this **test-time compute** finds that the benefit depends strongly on difficulty. Problems within the model's reach can improve a lot, while problems far beyond it improve little however long it thinks. So measure by difficulty slice on your own tickets.

Do not treat the visible reasoning as a faithful record of how the model reached its answer. It is generated text. It can contain wrong steps before a right answer, or omit what really influenced the result. Validate the answer, not the story.

### Sampling several answers

Another way to spend compute is to sample several independent answers and take the majority. If each is right with probability p, a majority of three is right with probability p³ + 3p²(1 − p).

The assumption that matters is *independent*. Samples from the same model share its blind spots. If the prompt contains an outdated policy, all three samples will agree on the wrong answer.

## Multimodal input

A transformer processes a sequence of vectors, and it does not matter whether they came from text. To read an image, a **vision encoder** does the following:

1. Cut the image into square patches, for example 16 × 16 pixels.
2. Turn each patch into a vector with a learned projection, and add its position.
3. Run a transformer over the patches, and map the results into the language model's vector space.

The image then takes up tokens in the context window like any other content. The number of patches is

```
patches = (height / P) × (width / P)
```

A 224 × 224 image with P = 16 gives 14 × 14 = 196 patches. Many models merge neighbouring patches afterwards, so the billed count can be lower. Use your provider's formula for budgets. Audio works in a similar way, with short time slices in place of patches.

### Resolution is a budget decision

Halving both sides of an image cuts its tokens to a quarter, but also halves the height of every character in it. Many services shrink large images automatically, so small print can vanish without any error. If the detail you need is in one area, **crop** that area at full resolution instead of shrinking the whole photo.

### New ways to fail

- **Misread characters.** The model may read a blurry `8` as a `3` and report it with full confidence. Check every extracted ID against a system of record.
- **Instructions inside images.** Text in a screenshot is untrusted input, just like ticket text (lesson 9.5).
- **More personal data than intended.** Photos can show faces, addresses, other documents or location metadata. Apply the minimization rules from lesson 12.1.
- **Weak counting and measuring.** Test tasks such as “how many scratches?” or “is this larger than 5 cm?” before relying on them.

## Worked example

Answering directly costs $0.0015 and takes 2.5 seconds of decoding. Adding 2,000 reasoning tokens costs $0.0215 and takes 36 seconds. Sending only the hardest 10% of tickets to reasoning averages $0.0035.

Assume $10 per million output tokens, 60 tokens per second and a 150-token reply (illustrative numbers, output cost only):

| | Output tokens | Cost | Decode time |
|---|---|---|---|
| Direct answer | 150 | $0.0015 | 2.5 s |
| With reasoning | 2,150 | $0.0215 | 35.8 s |

1. **Reasoning on everything** costs 14 times as much, and customers wait half a minute even for “where is my parcel?”.
2. **Reasoning on the hard 10%** averages 0.9 × 0.0015 + 0.1 × 0.0215 = **$0.0035** per ticket.
3. **Check that it earns it.** Suppose accuracy on the hard slice rises from 60% to 85%, and on easy tickets from 96% to 96.5%. Escalate the hard slice only.
4. **Choose the escalation rule from data.** Good signals are the number of items on the order, several policies retrieved, or a failed validation. The model's own claim that a ticket is “hard” is a weak signal until you have checked it.

**Voting.** With p = 0.7, three samples give 0.343 + 3 × 0.49 × 0.3 = **0.784**. With p = 0.4, the same formula gives **0.352**: voting makes a weak model worse.

**An image.** A customer sends a 1,280 × 960 photo of a product label. With 16-pixel patches it takes 80 × 60 = 4,800 patches. Halving each side gives 1,200, but the serial number, 12 pixels high, shrinks to 6 and becomes unreadable. Cropping the 320 × 160 label at full resolution takes only 20 × 10 = **200** patches and keeps the serial number sharp.

## In Python

```python
from math import ceil, comb


def request_cost(answer_tokens, reasoning_tokens, usd_per_million, tokens_per_s):
    tokens = answer_tokens + reasoning_tokens
    return round(tokens * usd_per_million / 1e6, 4), round(tokens / tokens_per_s, 1)


direct = request_cost(150, 0, 10, 60)
reasoned = request_cost(150, 2000, 10, 60)
print(direct, reasoned)                              # (0.0015, 2.5) (0.0215, 35.8)
print(round(0.9 * direct[0] + 0.1 * reasoned[0], 4))  # 0.0035


def majority_accuracy(p, n):
    """Chance that more than half of n independent answers are right (n odd)."""
    return sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))


print(round(majority_accuracy(0.7, 3), 3))  # 0.784
print(round(majority_accuracy(0.4, 3), 3))  # 0.352


def patches(width, height, p=16):
    return ceil(width / p) * ceil(height / p)


print(patches(224, 224))   # 196
print(patches(1280, 960))  # 4800
print(patches(640, 480))   # 1200
print(patches(320, 160))   # 200


def accept_order_id(read_from_image, customer_orders):
    """An ID read from a photo counts only if the system of record knows it."""
    return read_from_image if read_from_image in customer_orders else None


print(accept_order_id("A-1042", {"A-1042", "A-0977"}))  # A-1042
print(accept_order_id("A-1842", {"A-1042", "A-0977"}))  # None: ask the customer
```

## Common pitfalls

- **Turning reasoning on everywhere**, which raises cost and latency for tickets that needed one step.
- **An output limit sized for the answer only**, so reasoning uses it up and the reply is empty.
- **Using reasoning to replace missing evidence.** The model produces a longer route to the same guess.
- **Showing reasoning text to customers**, or parsing it for facts.
- **Trusting a majority vote** when all samples share the same wrong context.
- **Shrinking images without checking** whether the text you need is still legible.

## Key takeaways

- Reasoning gives the model more computation before it answers, and you pay for it in output tokens and waiting time.
- It helps most on multi-step problems within the model's reach, and it does not add missing facts.
- Majority voting helps when single answers are usually right and errors are independent.
- Images become tokens in proportion to their area. Crop for detail, and resize for overview.
- Verify values read from images against a system of record.

## Check your understanding

1. A reasoning model with an output limit of 500 tokens often returns an empty reply. What is the likely cause?
2. Each sample is right with probability 0.8, independently. What accuracy does a majority of three give?
3. How many 16-pixel patches does a 1,024 × 768 screenshot take? What if both sides are halved?
4. A colleague wants to use a reasoning model because the assistant keeps quoting last year's return window. What do you say?
5. The model reads order `A-1842` from a photo, but the customer has no such order. What should the application do?

<details markdown="1">
<summary>Answers</summary>

1. The reasoning tokens use up the limit before the answer starts. Raise the limit, lower the reasoning effort, or use a non-reasoning model for this task.
2. 0.8³ + 3 × 0.8² × 0.2 = 0.512 + 0.384 = **0.896**.
3. 64 × 48 = **3,072**. Halving both sides gives 32 × 24 = **768**, a quarter.
4. The problem is missing or stale evidence, not too little thinking. Put the current policy in the context through retrieval (Chapter 8), then check whether errors remain.
5. Reject the value rather than guessing at the nearest match. Ask the customer to confirm the number, or offer their recent orders to choose from.

</details>

*Last reviewed: 2026-12-24*

**Next** → [Chapter 7 lab](homework/questions.md)
