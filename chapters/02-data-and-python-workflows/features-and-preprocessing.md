[Back to chapter](README.md) | [Back to book](../../README.md)

# 2.2 Features and preprocessing

Fit transformations on the training partition. Persist the fitted values alongside the model so prediction uses the same units.

## Worked example

Training resolution times of 2, 4 and 6 hours have mean 4. Centering a new observation of 10 gives 6. Including that observation during fitting would move the mean to 5.5 and leak test information.

## Check your understanding

Which transformation would you use for an unseen product category?

*Last reviewed: 2026-12-16*

**Next** → [2.3 Time splits and leakage](time-splits-and-leakage.md)
