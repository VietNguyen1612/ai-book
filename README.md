# AI Engineering Knowledge Base

[Search the book](search.md) · [Start with vectors](chapters/01-mathematics-for-ai/vectors-and-dot-products.md)

A customer writes, “I was charged twice and the app keeps crashing.” Which team should get the ticket? Can an assistant find the right policy and draft a reply? How would you know whether deploying it helped?

## How to use this book

Follow one support desk from its first keyword rule to a release review. Each chapter has three to five lessons and a Python lab. You need basic Python and no paid API or GPU. The numbers in the examples are illustrative.

Every lesson follows the same structure:

- **Learning objectives**: what you will be able to do afterwards.
- **Core ideas**: definitions, formulas and diagrams, introduced through the support-desk story.
- **Worked example**: the lesson's main calculation, done step by step so that you can check every number.
- **In Python**: a short, runnable snippet that uses only the standard library.
- **Common pitfalls** and **key takeaways**.
- **Check your understanding**: questions with hidden answers.

Each chapter page lists its prerequisites and key terms. Each lab adds hints, stretch goals, practice problems with worked answers, and a guided design exercise. Plan on about one to two hours per lesson and one to one and a half hours per lab.

## Part I — Foundations

### [1. Mathematics for AI](chapters/01-mathematics-for-ai/README.md)

Score a support ticket against a queue and explain what the score means.

- [1.1 Vectors and dot products](chapters/01-mathematics-for-ai/vectors-and-dot-products.md)
- [1.2 Conditional probability](chapters/01-mathematics-for-ai/conditional-probability.md)
- [1.3 Gradients and learning rates](chapters/01-mathematics-for-ai/gradients-and-learning-rates.md)
- [Chapter 1 lab](chapters/01-mathematics-for-ai/homework/questions.md)

### [2. Data and Python Workflows](chapters/02-data-and-python-workflows/README.md)

Build a dataset that recreates what the router knew at arrival time.

- [2.1 Labels and observation units](chapters/02-data-and-python-workflows/labels-and-observation-units.md)
- [2.2 Features and preprocessing](chapters/02-data-and-python-workflows/features-and-preprocessing.md)
- [2.3 Time splits and leakage](chapters/02-data-and-python-workflows/time-splits-and-leakage.md)
- [Chapter 2 lab](chapters/02-data-and-python-workflows/homework/questions.md)

## Part II — Training and evaluating models

### [3. Classical Machine Learning](chapters/03-classical-machine-learning/README.md)

Decide whether a learned routing model earns its extra complexity.

- [3.1 Rules and baselines](chapters/03-classical-machine-learning/rules-and-baselines.md)
- [3.2 Linear and logistic models](chapters/03-classical-machine-learning/linear-and-logistic-models.md)
- [3.3 Trees and ensembles](chapters/03-classical-machine-learning/trees-and-ensembles.md)
- [Chapter 3 lab](chapters/03-classical-machine-learning/homework/questions.md)

### [4. Evaluation and Experiment Design](chapters/04-evaluation-and-experiment-design/README.md)

Select a threshold under a fixed review budget.

- [4.1 Precision and recall](chapters/04-evaluation-and-experiment-design/precision-and-recall.md)
- [4.2 Calibration and decisions](chapters/04-evaluation-and-experiment-design/calibration-and-decisions.md)
- [4.3 Validation and uncertainty](chapters/04-evaluation-and-experiment-design/validation-and-uncertainty.md)
- [Chapter 4 lab](chapters/04-evaluation-and-experiment-design/homework/questions.md)

### [5. Deep Learning](chapters/05-deep-learning/README.md)

Trace a neural classifier from input tensors to parameter updates.

- [5.1 Tensors and layers](chapters/05-deep-learning/tensors-and-layers.md)
- [5.2 Activations and backpropagation](chapters/05-deep-learning/activations-and-backpropagation.md)
- [5.3 Training and regularization](chapters/05-deep-learning/training-and-regularization.md)
- [Chapter 5 lab](chapters/05-deep-learning/homework/questions.md)

## Part III — Representations and language

### [6. Representation Learning](chapters/06-representation-learning/README.md)

Find related tickets even when customers use different words.

- [6.1 Embeddings and similarity](chapters/06-representation-learning/embeddings-and-similarity.md)
- [6.2 Clustering and anomaly detection](chapters/06-representation-learning/clustering-and-anomaly-detection.md)
- [6.3 Contrastive learning](chapters/06-representation-learning/contrastive-learning.md)
- [Chapter 6 lab](chapters/06-representation-learning/homework/questions.md)

### [7. Transformers and Language Models](chapters/07-transformers-and-language-models/README.md)

Explain how a model generates a response one token at a time.

- [7.1 Tokenization and context](chapters/07-transformers-and-language-models/tokenization-and-context.md)
- [7.2 Attention and position](chapters/07-transformers-and-language-models/attention-and-position.md)
- [7.3 Pretraining and decoding](chapters/07-transformers-and-language-models/pretraining-and-decoding.md)
- [7.4 Transformer blocks and mixture of experts](chapters/07-transformers-and-language-models/transformer-blocks-and-experts.md)
- [7.5 Reasoning and multimodal models](chapters/07-transformers-and-language-models/reasoning-and-multimodal-models.md)
- [Chapter 7 lab](chapters/07-transformers-and-language-models/homework/questions.md)

## Part IV — Building AI applications

### [8. Retrieval-Augmented Generation](chapters/08-retrieval-augmented-generation/README.md)

Ground a draft response in the right version of a support policy.

- [8.1 Chunking and indexing](chapters/08-retrieval-augmented-generation/chunking-and-indexing.md)
- [8.2 Hybrid retrieval and reranking](chapters/08-retrieval-augmented-generation/hybrid-retrieval-and-reranking.md)
- [8.3 Evidence and abstention](chapters/08-retrieval-augmented-generation/evidence-and-abstention.md)
- [Chapter 8 lab](chapters/08-retrieval-augmented-generation/homework/questions.md)

### [9. AI Applications and Agents](chapters/09-ai-applications-and-agents/README.md)

Turn an answer generator into a bounded support workflow.

- [9.1 Prompt design and structured outputs](chapters/09-ai-applications-and-agents/prompt-design-and-structured-outputs.md)
- [9.2 Tool calls and state](chapters/09-ai-applications-and-agents/tool-calls-and-state.md)
- [9.3 Agent loops and stopping rules](chapters/09-ai-applications-and-agents/agent-loops-and-stopping-rules.md)
- [9.4 Context, memory and MCP](chapters/09-ai-applications-and-agents/context-memory-and-mcp.md)
- [9.5 Prompt injection and sandboxing](chapters/09-ai-applications-and-agents/prompt-injection-and-sandboxing.md)
- [Chapter 9 lab](chapters/09-ai-applications-and-agents/homework/questions.md)

## Part V — Production and responsible design

### [10. Model Adaptation and Evaluation](chapters/10-model-adaptation-and-evaluation/README.md)

Choose between improving retrieval, changing instructions and training a model.

- [10.1 Error analysis and datasets](chapters/10-model-adaptation-and-evaluation/error-analysis-and-datasets.md)
- [10.2 Fine-tuning and low-rank adaptation](chapters/10-model-adaptation-and-evaluation/fine-tuning-and-low-rank-adaptation.md)
- [10.3 Human and automated evaluation](chapters/10-model-adaptation-and-evaluation/human-and-automated-evaluation.md)
- [Chapter 10 lab](chapters/10-model-adaptation-and-evaluation/homework/questions.md)

### [11. Inference and MLOps](chapters/11-inference-and-mlops/README.md)

Operate the service under changing traffic and data.

- [11.1 Latency and batching](chapters/11-inference-and-mlops/latency-and-batching.md)
- [11.2 Versioning and rollouts](chapters/11-inference-and-mlops/versioning-and-rollouts.md)
- [11.3 Monitoring and drift](chapters/11-inference-and-mlops/monitoring-and-drift.md)
- [11.4 Quantization, distillation and speculative decoding](chapters/11-inference-and-mlops/smaller-and-faster-models.md)
- [Chapter 11 lab](chapters/11-inference-and-mlops/homework/questions.md)

### [12. Responsible AI and System Design](chapters/12-responsible-ai-and-system-design/README.md)

Decide whether the assistant is ready for a limited release.

- [12.1 Privacy and data boundaries](chapters/12-responsible-ai-and-system-design/privacy-and-data-boundaries.md)
- [12.2 Fairness and oversight](chapters/12-responsible-ai-and-system-design/fairness-and-oversight.md)
- [12.3 Regulation and documentation](chapters/12-responsible-ai-and-system-design/regulation-and-documentation.md)
- [12.4 Capstone design review](chapters/12-responsible-ai-and-system-design/capstone-design-review.md)
- [Chapter 12 lab](chapters/12-responsible-ai-and-system-design/homework/questions.md)
