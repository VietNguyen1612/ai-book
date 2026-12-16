[Back to chapter](README.md) | [Back to book](../../README.md)

# 5.3 Training and regularization

Run a forward pass, compute loss, clear old gradients, backpropagate and step the optimizer. Compare validation loss after each epoch in evaluation mode.

## Worked example

Training loss drops from 0.6 to 0.2 while validation loss reaches 0.4 and then rises to 0.7. Save the checkpoint at the validation minimum. Investigate duplicates and distribution shifts before attributing every gap to overfitting.

## Check your understanding

How would you verify that the network can learn a single tiny batch?

*Last reviewed: 2026-12-16*

**Next** → [Chapter 5 lab](homework/questions.md)
