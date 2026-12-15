# From Gradient Descent to Self-Rewriting: How Language Models Learned to Edit Their Own Weights

## 1. How Do We Traditionally Change a Neural Network’s Behavior?

Imagine we’ve built a spam filter. One morning, we find an email in our inbox with this subject line.

> Claim your free prize today!

Why did the filter let it through? If we could change just one weight to catch it, which one would we pick?

Our spam filter uses logistic regression. Every word in its vocabulary gets its own binary feature (1 if the word appears in the subject line, 0 otherwise) and its own learned weight.

The filter multiplies each feature by its weight, adds up the products and the bias, then passes that single score through a sigmoid to get the probability of spam.

Our filter recognizes all five words in the subject line, so all five features are 1. To keep the arithmetic simple, let’s assume the weights for “claim,” “your,” and “today” are zero. Only “free” and “prize” add to the score, contributing 0.6 and 0.4 respectively.

| Bias | “claim” | “your” | “free” | “prize” | “today” | Total score |
|---:|---:|---:|---:|---:|---:|---:|
| −2 | 0 | 0 | +0.6 | +0.4 | 0 | −1 |

The sigmoid function turns that −1 into a spam probability of 27%. Our filter sends anything below 50% to the inbox.

What if we gave “free” more weight? Raising it from 0.6 to 2.6 adds two points to the score. The score rises from −1 to +1, and the spam probability jumps from 27% to 73%. The filter catches the email.

Then a coworker sends us an email.

> Are you free for lunch?

“Free” means something different here. Our filter still adds the same two points, sending the invitation straight to spam.

![Adding 2 to the weight of “free” raises the prize email’s spam probability from 27% to 73% and the lunch invitation’s from 40% to 83%. The meeting reminder stays at 12%.](./images/01-spam-filter.png)

We picked “free” and added two points by hand. How would training decide which weights to change, and by how much?

Let’s undo our edit and train on both emails together, labeling spam as 1 and legitimate mail as 0. We want the spam probability to go up for the prize email and down for the lunch invitation.

Increasing the weight of “free” raises the spam probability for **both** emails. That helps with one prediction and hurts the other. Increasing the weight of “prize” raises it only for the first email, since “prize” never appears in the invitation.

During training, the two emails push the weight of “free” in opposite directions. How strongly each one pushes depends on how far its prediction is from the correct label. **Backpropagation** computes the gradients, and the optimizer uses the combined signal from both emails to update each weight once per batch.

In our logistic regression model, each word maps directly to a weight. If we want to change how much “prize” counts, we know exactly which number to edit.

In a large language model, there’s no weight labeled “capital of France.” If the model answers “Lyon” instead of “Paris,” **how do we find the weights to edit without retraining the model?**

## 2. Can We Edit a Neural Network Without Retraining It?

Suppose we’ve fixed our model’s answer to “What’s the capital of France?” How do we know what we actually fixed?

We’d want it to say “Paris” however we phrase the question. We’d also want it to keep saying “Rome” when we ask about Italy.

![In this example, we want both phrasings of the question about France to yield Paris, while Italy’s capital stays Rome.](./images/02-model-editing.png)

### How does the model recall “Rome”?

In the [ROME paper](https://rome.baulab.info/), Kevin Meng and colleagues started with facts the model already got right. That gave them a working prediction they could disrupt and try to recover. They called this experiment **causal tracing**.

Let’s try it with a fact our hypothetical model knows.

> The capital of Italy is ___

Suppose the tokenizer splits this prompt into five tokens, one per word. The model converts each token into a list of numbers called an *embedding*. We know exactly which input to disturb. “Italy” is the fourth token, so its embedding is the fourth vector going into the first Transformer layer.

What we don’t know is **where the model uses that information to predict “Rome.”**

All five tokens pass through the same layers. At each layer, we get five updated vectors, one per token position. We call these vectors *hidden states*.

Let’s run the model normally and save the vectors in one table. Each cell holds an entire vector. We’ve skipped a few rows for space.

| Stage | The | capital | of | Italy | is |
|---|:---:|:---:|:---:|:---:|:---:|
| Input embeddings | A0 | B0 | C0 | **D0** | E0 |
| After layer 1 | A1 | B1 | C1 | **D1** | E1 |
| … | … | … | … | … | … |
| After layer 8 | A8 | B8 | C8 | **D8** | E8 |
| … | … | … | … | … | … |
| After layer 12 | A12 | B12 | C12 | **D12** | E12 |

Reading down column D, we can follow how the model’s representation of “Italy” changes from its input embedding (D0) to its hidden state after layer 8 (D8) and beyond.

Next, we add random noise to a copy of D0 and run the model again. Through attention, the last token, “is,” can pick up information from “Italy.” We use the final hidden state of “is” to predict the next token. Suppose the probability of “Rome” drops from 90% to 10%.

**Which hidden state, if we could restore just one, would bring that probability back up the most?**

We can test the cells in our table one at a time. Let’s start with the “Italy” column.

1. We run the model with the same noisy D0. After layer 1, we replace the vector for “Italy” with the original D1, finish the run, and record the probability of “Rome.”
2. We start over with the same noisy D0. This time we leave D1 alone and restore only D2. Again, we finish the run and record the probability.
3. We continue down the column, restoring **one cell per run**. We can repeat the same experiment for the other tokens.

Here are two sample results from that sweep. We’ll assume the model has more than 12 layers so that later layers can still pass information from “Italy” to “is.” All numbers are illustrative.

| Run | What we restore | Probability of “Rome” |
|---|---|---:|
| Original input | Nothing | 90% |
| Noisy input | Nothing | 10% |
| Same noisy input | D8 only (Italy, layer 8) | 12% |
| Same noisy input | D12 only (Italy, layer 12) | 75% |

Restoring the layer 12 state alone brings the probability from 10% to 75%. That’s evidence that this state helped the model recall Rome. **We haven’t changed a single weight yet.**

### How Do We Change the Model’s Answer from Lyon to Paris?

For Italy, we had a working answer and could copy a vector from the original run. For France, the original run gave us “Lyon.” **How do we find a better vector when we have no correct example to copy?**

Across many prompts, the researchers found that the feed-forward networks (MLPs) inside middle Transformer layers helped recall facts. That gave them a place to experiment. Let’s pick one such MLP and focus on the vector it contributes at the “France” position.

**We start with the MLP’s original output.** Suppose it’s `[2, 5]` in our simplified example. We add a temporary adjustment called *delta*. In [ROME’s implementation](https://github.com/kmeng01/rome/blob/main/rome/compute_v.py), delta starts at `[0, 0]`, so the first time through, the rest of the model still receives `[2, 5]`.

Even when “Lyon” ranks first, the model also assigns a probability to “Paris.” That gives us feedback. We can use backpropagation to ask which way to move each number in delta to make “Paris” more likely.

We keep the model’s weights frozen, update only delta, and run the prompt again. We repeat this process while also trying to preserve the model’s predictions for a more general prompt like “France is a ___.”

Suppose we end up with a delta of `[+1, −2]`. Adding it to `[2, 5]` gives us `[3, 3]`. **That’s where our target vector comes from.** Remove the temporary adjustment and we’re back to `[2, 5]`.

**Next, we make the MLP produce that output on its own.** The MLP’s last step multiplies an input vector by a weight matrix. We average the inputs to that matrix across several contexts ending in “France” to get a representative input.

For simplicity, suppose the matrix also produces `[2, 5]` for this average input. We want it to produce `[3, 3]` instead.

Adding that correction to every output would affect Italy, too. ROME therefore calculates a *rank-one update* to the matrix. Here’s the intuition. Each row of the matrix produces one output number. ROME adds a pattern of weights to the first row that produces +1 for our France input. It subtracts twice that same pattern from the second row to produce the −2 adjustment. Reusing one pattern across rows is what makes the update rank one.

Many patterns could do this for France. ROME uses statistics from other inputs to choose one that disturbs their outputs as little as possible.

The next time we run the model, the same matrix multiplication includes the correction. We can now test whether the edit also works when we rephrase the question and whether Italy still gives us Rome.

The team later developed [MEMIT](https://memit.baulab.info/) to spread updates across several layers and edit thousands of facts at once.

What if our model works out the right answer, then repeats the same reasoning until it runs out of tokens? How do we locate a behavior that shows up across many unrelated questions?
