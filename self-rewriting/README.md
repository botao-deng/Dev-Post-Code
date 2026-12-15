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

What if we simply boosted the probability of “Paris” across all prompts? But we’ve already seen what happened when we gave “free” more weight. We’d hate to fix the capital of France only to find that Paris is now the capital of Italy, too.

What we want to change is **the association between France and its capital**. Here’s how we might check whether the edit worked.

![In this example, we want both phrasings of the question about France to yield Paris, while Italy’s capital stays Rome.](./images/02-model-editing.png)

So where do we make the edit?

In their [ROME paper](https://rome.baulab.info/), Kevin Meng and colleagues approached this question by temporarily disrupting a model’s ability to recall facts it already knew.

Suppose our model correctly completes “The capital of Italy is” with “Rome.” As it reads the prompt, we save the vectors it computes at each layer. We then run it again, this time adding noise to the vector representing “Italy.” The probability of “Rome” drops.

Now we repeat the noisy run, restoring one saved vector at a time. **Which of these interventions makes “Rome” likely again?**

This experiment, called *causal tracing*, pointed to the feed-forward networks (MLPs) in the middle layers of the GPT models the researchers studied. These were promising places to try an edit.

Back to France. When the model processes “France,” an MLP produces a vector that later layers use to predict the answer. ROME uses gradients to find a replacement vector that makes “Paris” more likely in our prompt. It then makes a targeted change to one MLP’s output weight matrix so the MLP produces that vector on its own.

The next time we ask about France, **we no longer need to supply the replacement vector**. The edit lives in the weights.

The team’s follow-up work, [MEMIT](https://memit.baulab.info/), spread updates across several layers so they could edit thousands of facts at once.

But what if our model works out the right answer, then keeps repeating the same reasoning until it runs out of tokens? What would we look for inside the model then?
