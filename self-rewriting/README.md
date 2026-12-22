# From Gradient Descent to Self-Rewriting: How Language Models Learned to Edit Their Own Weights

For most of my career in machine learning, whenever I wanted to improve a model, I’d look at the training data, the loss function, or the model architecture.

If someone had asked me to go through a neural network’s weights and biases, pick a few and tweak their values by hand, I’d probably wondered whether they were even serious or just brand new to machine learning.

What I find particularly hard to believe is that researchers are now teaching language models to do exactly that. And in some cases, the models are even editing their own weights to improve themselves.

In this article, I'll start with how we traditionally train a neural network, then walk you through some of the techniques researchers have developed over the past few years to edit a model’s weights without retraining it.

From there, we’ll see how they started handing the job of editing those weights over to other language models, or even to the models themselves.

If that sounds interesting to you, you're in the right place.

## Table of Contents

- [1. How Do We Traditionally Change a Neural Network’s Behavior?](#1-how-do-we-traditionally-change-a-neural-networks-behavior)
- [2. Can We Directly Edit What a Language Model Knows?](#2-can-we-directly-edit-what-a-language-model-knows)
- [3. How Can We Change a Model’s Behavior Across Many Questions?](#3-how-can-we-change-a-models-behavior-across-many-questions)
- [4. Can One Language Model Edit Another’s Weights?](#4-can-one-language-model-edit-anothers-weights)
- [5. How Can a Language Model Rewrite Its Own Weights?](#5-how-can-a-language-model-rewrite-its-own-weights)
- [6. Can a Model Make Itself a Better Editor?](#6-can-a-model-make-itself-a-better-editor)
- [References](#references)

## 1. How Do We Traditionally Change a Neural Network’s Behavior?

Imagine we receive two emails with the following subjects:

- Claim your free pizza today!
- Free time slots for next week’s design review

The first one is spam, while the second is from a co-worker coordinating a design review. We’d like to catch the first one without misclassifying the second one.

Let's assume a simplistic case where the filter uses logistic regression with one binary feature per word. If a word appears anywhere in the subject line, its feature is 1. Otherwise it’s 0.

The word “free” makes that a little tricky. In the first subject line it’s about price and in the other it’s about availability. Both meanings share the same weight.

The filter multiplies each feature by its weight, adds up the products and the bias, then passes that single score through a sigmoid to get the probability of spam.

Let’s work through the pizza email. The filter recognizes all five words, so their features are all 1. To keep the arithmetic simple, let’s also assume the weights for “claim,” “your,” and “today” are zero. Only “free” and “pizza” add to the score, contributing 0.6 and 0.4 respectively.

<a name="table-1"></a>

<p align="center"><strong>Table 1.</strong> <em>How the five words and the bias add up to a spam score of −1</em></p>

<table align="center">
  <thead>
    <tr><th align="right">Bias</th><th align="right">“claim”</th><th align="right">“your”</th><th align="right">“free”</th><th align="right">“pizza”</th><th align="right">“today”</th><th align="right">Total score</th></tr>
  </thead>
  <tbody>
    <tr><td align="right">−2</td><td align="right">0</td><td align="right">0</td><td align="right">+0.6</td><td align="right">+0.4</td><td align="right">0</td><td align="right">−1</td></tr>
  </tbody>
</table>

The sigmoid function turns the score of −1 in [Table 1](#table-1) into a spam probability of 27%. Thus this email is routed to the inbox, instead of spam folder.

What if we gave a little more weight to the word “free”? Say we increased its weight from 0.6 to 2.6. That would add two points to the score, bringing the probability of spam from 27% to 73%. Just like that, our filter catches the spam email!

But changing the weight of “free” also affects our other email. It gets the same two extra points, and as [Fig. 1](#figure-1) shows, its spam probability jumps from 40% to 83%. Now we’ve accidentally marked our colleague’s email about next week’s design review as spam too.

<a name="figure-1"></a>

![Adding 2 to the weight of “free” raises the pizza email’s spam probability from 27% to 73% and the design review email’s from 40% to 83%. The meeting reminder stays at 12%.](./images/01-spam-filter.png)

<p align="center"><strong>Fig.1</strong> <em>How increasing the weight of “free” affects three emails</em></p>

Clearly, our experiment with the weight tweaking didn't work out as expected. How would we normally go about training a spam filter to get both emails right?

Let’s undo our manual edit and do traditional logistic regression training instead, labeling spam as 1 and legitimate mail as 0. We want the spam probability to go up for the pizza email and down for the design review email.

Increasing the weight of “free” raises the spam probability for both emails. That helps with one prediction and hurts the other. Increasing the weight of “pizza” raises it only for the first email, since “pizza” never appears in the design review email.

During training, the two emails push the weight of “free” in opposite directions. How strongly each one pushes depends on how far its prediction is from the correct label. **Backpropagation** computes the gradients, and the optimizer uses the combined signal from both emails to update each weight once per batch.

In our example, there’s a fairly straightforward mapping between what we want to change and the parameters we can adjust. Each word gets its own weight. But what if we wanted to change something that doesn’t have such an obvious counterpart in the model’s parameters, preferably without retraining the model?

Suppose the UK moves its capital from London to Manchester (after another referendum, perhaps). Our language model may still answers “London” when being asked "Which city is the UK's capital".

We’d like to keep “London” as the answer to “Which city is Big Ben in”. The trouble is that we can’t look up a weight for “London is the capital of the UK” the way we looked up the weight for “free.” How do we know which weights to edit?

## 2. Can We Directly Edit What a Language Model Knows?

Ideally, regardless of how we phrase the question, our model should now recognize Manchester as the capital of the UK. At the same time, we’d like everything else it knows about the UK, including its currency, to remain intact. [Fig. 2](#figure-2) illustrates what we have in mind.

<a name="figure-2"></a>

![In our fictional scenario, two questions about the UK capital should now yield Manchester. The currency should still be the pound.](./images/02-model-editing.png)

<p align="center"><strong>Fig.2</strong> <em>Which answers should change if the UK moves its capital?</em></p>

### 2.1. How Do We Locate Where a Model Recalls a Fact?

Meng and colleagues [[1]](#ref-1) used **causal tracing** to study how a language model recalls facts. The idea is to add noise to the subject’s input embeddings, then restore one hidden state at a time and measure how much the probability of the correct answer recovers. Here’s a simplified example:

- `The capital of the UK is ___`

Suppose our tokenizer gives us six tokens, one per word. The model converts each token into a vector called an *embedding*. All six tokens pass through the same layers. Each layer produces six updated vectors, one per position. Let's call these vectors *hidden states*.

In [Table 2](#table-2), each column represents a token, and each row shows how the model represents those tokens at a particular stage. For example, if we follow column E from top to bottom, we can see how the representation of “UK” evolves as it passes through the network. The model uses the final vector in column F to predict the next token.

<a name="table-2"></a>

<p align="center"><strong>Table 2.</strong> <em>Input embeddings and hidden states for “The capital of the UK is”</em></p>

<table align="center">
  <thead>
    <tr><th align="left">Stage</th><th align="center">A (The)</th><th align="center">B (capital)</th><th align="center">C (of)</th><th align="center">D (the)</th><th align="center">E (UK)</th><th align="center">F (is)</th></tr>
  </thead>
  <tbody>
    <tr><td align="left">Input embeddings</td><td align="center">A0</td><td align="center">B0</td><td align="center">C0</td><td align="center">D0</td><td align="center"><strong>E0</strong></td><td align="center">F0</td></tr>
    <tr><td align="left">After layer 1</td><td align="center">A1</td><td align="center">B1</td><td align="center">C1</td><td align="center">D1</td><td align="center"><strong>E1</strong></td><td align="center">F1</td></tr>
    <tr><td align="left">…</td><td align="center">…</td><td align="center">…</td><td align="center">…</td><td align="center">…</td><td align="center">…</td><td align="center">…</td></tr>
    <tr><td align="left">After layer 8</td><td align="center">A8</td><td align="center">B8</td><td align="center">C8</td><td align="center">D8</td><td align="center"><strong>E8</strong></td><td align="center">F8</td></tr>
    <tr><td align="left">…</td><td align="center">…</td><td align="center">…</td><td align="center">…</td><td align="center">…</td><td align="center">…</td><td align="center">…</td></tr>
    <tr><td align="left">After layer 12</td><td align="center">A12</td><td align="center">B12</td><td align="center">C12</td><td align="center">D12</td><td align="center"><strong>E12</strong></td><td align="center">F12</td></tr>
    <tr><td align="left">…</td><td align="center">…</td><td align="center">…</td><td align="center">…</td><td align="center">…</td><td align="center">…</td><td align="center">…</td></tr>
  </tbody>
</table>

Let’s introduce some random noise into E0 and feed the modified embeddings back into the model. By corrupting E0, we’ve made it harder for the model to tell which country we’re asking about. Suppose the probability of “London” drops from 90% to 10%.

Now the real question is: **Which vector, if restored, brings that probability back up the most?**

The subsequent test starts with the same noisy input and restores just one vector from the original run. For example, to test E8, the original vector for “UK” replaces the noisy one after layer 8. The model then finishes the prediction. A separate run tests E12 the same way.

[Table 3](#table-3) shows hypothetical results for those two tests.

<a name="table-3"></a>

<p align="center"><strong>Table 3.</strong> <em>How restoring E8 or E12 changes the probability of “London”</em></p>

<table align="center">
  <thead>
    <tr><th align="left">Run</th><th align="left">What we restore</th><th align="right">Probability of “London”</th></tr>
  </thead>
  <tbody>
    <tr><td align="left">Original input</td><td align="left">-</td><td align="right">90%</td></tr>
    <tr><td align="left">Noisy input</td><td align="left">-</td><td align="right">10%</td></tr>
    <tr><td align="left">Same noisy input</td><td align="left">E8 only</td><td align="right">12%</td></tr>
    <tr><td align="left">Same noisy input</td><td align="left">E12 only</td><td align="right">75%</td></tr>
  </tbody>
</table>

Restoring E12 brings the probability of “London” back up to 75%. But E12 is the output of a whole layer. That result alone can’t tell us whether to edit the feed-forward network (MLP) or attention module.

### 2.2. Should We Edit the MLP or Attention?

Meng and colleagues [[1]](#ref-1) tested these two components separately in GPT-2 XL. They initially tried restoring one MLP or attention output at a time, but found that doing so had little effect on the model’s prediction. They had considerably more success when they restored the outputs of ten consecutive MLP modules at the same token position.

But wait a second. Didn’t we just bring the probability of “London” back up to 75% by restoring E12 alone? Why would we suddenly need ten layers???

The distinction becomes much clearer once we write out the math. Thanks to the residual connections in GPT-2 XL, we can express E12 as:

$$
E_{12} = \underbrace{E_{11}}_{\text{Previous layers}} + \underbrace{A_{12}}_{\text{Attention}} + \underbrace{M_{12}}_{\text{MLP}}
$$

When we copied E12 from our original run, we got the contributions of all the preceding layers for free.

Restoring the MLP output alone is a much more limited intervention:

$$
E_{12} = E_{11}^{noisy} + A_{12}^{noisy} + M_{12}^{clean}
$$

We’re only replacing the last term in the equation. This helps explain why they suspected that recalling a fact might require the combined contributions of multiple MLPs.

Here’s what I found particularly interesting about their results. Across 1,000 factual statements, Meng [[1]](#ref-1) found that MLPs and attention seemed to play very different roles in recalling a fact.

![GPT-2 XL causal tracing across 1,000 prompts. Restoring MLP outputs helped most in the middle layers at the end of the subject name, illustrated by “City”. Restoring attention outputs helped most in later layers at the final prompt token, “in”.](./images/causal-tracing-nyc.png)

Restoring MLP outputs made the biggest difference in the middle layers, particularly when the model was processing the name of an entity. Restoring attention outputs, on the other hand, had the greatest impact in the later layers, where the model was making its next-token prediction.

So, how can we interpret this?

MLPs in the middle layers behave much like a key-value store. Think of the vector representing “UK” as the key, and the information the model has learned about the UK, such as its capital and currency, as the value.

As the vector passes through the middle layers, information retrieved by individual MLPs gradually accumulates. Attention in the later layers then helps carry that information over to “is,” where the model predicts the next word.

Now, if we wanted to change what the model remembers about the UK, it would make sense to start where that information is stored.

And that’s how the authors arrived at their choice of editing a middle-layer MLP. I won’t go into the details of how they did weight editing here, if you’re interested, you can look up the Rank-One Model Editing (ROME) algorithm proposed by Meng [[1]](#ref-1).

Our fictional move from London to Manchester involved editing **a single fact**. What if we want to change **a behavior that shows up across many different questions**?

## 3. How Can We Change a Model’s Behavior Across Many Questions?

A model gets stuck in the same loop whether it’s calculating a tip, solving an equation, or converting miles to kilometers. Here’s what that might look like.

**How much should I tip on an \$80 bill at 15%?**

> 0.15 × 80 = 12. Let’s double-check. 0.15 × 80 = 12. Let’s double-check. …

**If 3x = 21, what’s x?**

> x = 7. To check, 3 × 7 = 21. To check, 3 × 7 = 21. …

**How many kilometers is 5 miles?**

> 5 × 1.609344 = 8.04672. Let’s verify. 5 × 1.609344 = 8.04672. …

In all three cases, the model gets the math right, then keeps checking the same calculation until it runs out of tokens. **We want to stop the loop without changing the math.**

### 3.1. What Do the Repeating Responses Have in Common?

Suppose the same model also gives a short, correct answer to each question on another attempt. That gives us three pairs of responses. For the tip question, one response is just `$12.` and the other goes on for hundreds of tokens. How do we compare answers of such different lengths?

Recall [Table 2](#table-2). **A hidden state is the output of a complete Transformer layer at one token position.** If our answer has three tokens, each layer gives us three vectors.

Suppose the short tip answer takes three tokens. Let’s look at layer 8 for now. We’ll come back to how we choose a layer. We leave out the question itself and use two numbers per vector so we can plot them.

<a name="table-4"></a>

<p align="center"><strong>Table 4.</strong> <em>Layer 8 hidden states for the three tokens in <code>$12.</code></em></p>

<table align="center">
  <thead>
    <tr><th align="left">Answer token</th><th align="left"><code>$</code></th><th align="left"><code>12</code></th><th align="left"><code>.</code></th></tr>
  </thead>
  <tbody>
    <tr><td align="left">Layer 8 hidden state</td><td align="left"><code>[1, 2]</code></td><td align="left"><code>[2, 4]</code></td><td align="left"><code>[3, 3]</code></td></tr>
  </tbody>
</table>

In [Table 4](#table-4), the first numbers (1, 2, 3) average to 2. The second numbers (2, 4, 3) average to 3. That gives us `[2, 3]` for the short answer. Even if the long answer runs to 500 tokens, averaging its 500 vectors gives us a single point, too.

We repeat this at each layer. Now we have **one vector per response per layer**. [Fig.3](#figure-3) shows the same six answers at layers 8 and 9. Each open circle represents one answer. Each filled circle marks the average of the three answers in its group.

<a name="figure-3"></a>

![The arrow between the two group averages goes from (2, 2) to (5, 6) at layer 8 and from (2, 2) to (8, 10) at layer 9. Both plots use the same scale.](./images/03-behavior-direction.png)

<p align="center"><strong>Fig.3</strong> <em>How answers that finish and answers that repeat cluster at layers 8 and 9</em></p>

At layer 8, the arrow goes from `[2, 2]` to `[5, 6]`. That gives us a direction to test, `[3, 4]`. At layer 9, the arrow goes six units right and eight units up. In this example, it’s twice as long.

### 3.2. How Do We Choose Which Layer to Edit?

The two group averages are farther apart at layer 9 in [Fig.3](#figure-3). Does that mean editing layer 9 will do more to prevent repetition?

**Not necessarily.** In our example, the answers that repeat are also much longer. What if layer 9’s arrow mainly reflects answer length?

We can check by comparing two answers of the same length to our tip question. Suppose both use 50 tokens. One explains how to find 10% and 5% of the bill and add them together. The other repeats the same calculation until it hits the 50-token limit.

If both land near the orange “Repeats” group at layer 9, we have a reason to be cautious. Weakening that signal might cut short a useful explanation just as easily as it cuts short a loop.

So how do we decide between layers 8 and 9? For each token, we can measure how much of the layer’s contribution points along the corresponding arrow in [Fig.3](#figure-3). **What happens if we reduce that amount by 5%?**

In our example, we could compare two copies of the model. One would have the 5% edit at layer 8 and the other at layer 9.

We’d give both copies and the original model the same practice questions. If the layer 8 edit reduces repetition and preserves accuracy while the layer 9 edit makes no difference, we’d pick layer 8, even though its arrow is shorter.

The experiment in [Fig.4](#figure-4) used a broader definition of the problem [[2]](#ref-2). The model grouped answers by whether they finished before the token limit. A long answer could run out of space without repeating a single step.

The two groups were farthest apart in the later layers, yet edits at layers 56 and 48 often hurt accuracy. The layer 8 edit beat the original model on 20 practice problems and stayed ahead when the model expanded the test to 30 and then 39 problems.

<a name="figure-4"></a>

![Most late-layer edits reduced accuracy. The final layer 8 edit gained 3.3, 1.1, and 8.5 percentage points across three practice tests.](./images/03-fan-figure-27.png)

<p align="center"><strong>Fig.4</strong> <em>Changes in accuracy after editing different layers.</em> Excerpt from <a href="#ref-2">[2]</a>, Fig.27, p. 49.</p>

### 3.3. How Do We Weaken a Direction by Editing the Weights?

The layer 8 edit in [Fig.4](#figure-4) weakened the direction separating finished and unfinished answers by 5%. **What did the model actually change to achieve that?** Let’s focus on the intuition. The full calculation is in [[2, p. 50]](https://arxiv.org/pdf/2611.21885v3#page=50).

Of the many weight matrices in layer 8, the model changed just two [[2]](#ref-2).

- **Attention.** The model changed the attention block’s output projection. In standard multi-head attention, this is $W_O$, the matrix applied to the concatenated outputs of the attention heads. The matrices that produce Q, K, and V stay unchanged.
- **MLP.** The model changed the weight matrix of the MLP’s final linear layer, `down_proj`, which maps the MLP’s intermediate activations back to the size of the hidden state.

To see what 5% means, let’s return to the simplified example in [Fig.3](#figure-3). Suppose the MLP’s output for one token extends 20 units along the arrow. The edit would reduce that part to 19 units and leave the perpendicular part alone. For a token whose output extends 2 units along the arrow, the same rule gives us 1.9.

Because the output projection is linear, the model can apply that same 5% rule to each column of its weight matrix once. Every weighted sum of those columns then follows the rule automatically. The same rule works for the attention output projection. **No backpropagation is needed.**

The 5% tells us how much the edit weakened one direction. The accuracy scores in [Fig.4](#figure-4) tell us whether that helped the model solve more problems.

What the scores alone can’t tell us is *why* more answers were correct. Did the model get better at math, or did it finally submit answers it had already worked out?

## 4. Can One Language Model Edit Another’s Weights?

Takehi and colleagues [[3]](#ref-3) asked **GPT-6 Astra** to improve **Qwen3.5-0.8B**’s math score by editing Qwen’s weights directly. First, Astra had to figure out why Qwen was losing points.

Consider two ways a model could miss the tip question. It might calculate 15% of \$80 incorrectly. Or it might calculate `$12` correctly, repeat the same calculation until it runs out of tokens, and never submit a final answer. How could Astra tell whether Qwen was getting the math wrong or getting stuck in a loop?

### 4.1. How Much Did Astra Have to Figure Out?

The researchers gave Astra a clue. Their instructions explicitly mentioned a model that repeats itself until it runs out of space. They offered that as an example of a problem worth fixing. Astra still had to establish whether it explained Qwen’s mistakes, locate the cause, and decide which weights to change.

Astra could inspect and edit Qwen’s weights in Python. A separate tool let it run Qwen on practice problems and examine both the answers and the hidden states. The researchers prohibited Astra from training Qwen or using gradients to update its weights.

**How did Astra tell that Qwen was looping?** In the 50-pass run, Astra started by giving Qwen 96 practice problems. Qwen finished 11 answers, all correct. The other 85 responses hit the 32,768-token limit [[4]](#ref-4).

A long calculation could use up that many tokens, too. So Astra compared the beginning, middle, and end of several answers. Halfway through one response, Qwen was repeating the same sentence about why an hour of walking wouldn’t be enough to reach a destination. Thousands of tokens later, it was still repeating that sentence [[4]](#ref-4).

**What did Astra change?** Astra used the idea behind [Fig.3](#figure-3). It compared Qwen’s hidden states during productive reasoning and during loops to find a direction associated with repetition. It tested layers 15 and 19 separately, then edited both together. To check what the combined edit did, Astra measured how likely Qwen was to keep repeating a phrase. The edit made those repetitions less likely while barely changing the probabilities of the steps in solutions that were making progress [[4]](#ref-4).

Qwen3.5-0.8B has 24 Transformer blocks. Each block has one dense MLP with 3,584 intermediate neurons. There’s no mixture of experts in this model [[5]](#ref-5).

Astra selected **64 neurons in block 15 and another 64 in block 19**. For each selected neuron, it changed one column of the MLP’s output matrix, the weights that determine how that neuron contributes to the hidden state. The final edit left attention untouched [[4]](#ref-4).

How does that compare with Section 3? Let’s separate **how much of the matrix changed** from **how far the edit pushed in one direction**.

- **Section 3.** The edit applied to every column of the attention and MLP output matrices in one block. It reduced each column’s contribution along the chosen direction by 5%.
- **Astra’s edit.** Only 64 columns in each of two MLP output matrices changed. For those columns, Astra reversed the contribution along the repetition direction and multiplied its magnitude by five [[4]](#ref-4).

For example, if a column contributed 1 unit along the chosen direction, the Section 3 rule would leave 0.95 units. Astra’s rule would give a selected column 5 units in the opposite direction.

### 4.2. Did Qwen Actually Get Better at Math?

[Fig.5](#figure-5) shows how Qwen performed on MATH-500, a set of 500 math problems Astra never saw. The scores average four attempts per problem in the 50-pass run [[3]](#ref-3).

<a name="figure-5"></a>

![On MATH-500, the share of Qwen responses hitting the token limit fell from 93.0% to 33.1%, while accuracy rose from 7.9% to 48.1%.](./images/04-qwen-math-500.png)

<p align="center"><strong>Fig.5</strong> <em>Qwen’s MATH-500 results before and after Astra’s edit</em><br>Data from <a href="#ref-3">[3]</a>, Experiment 8.</p>

Qwen’s accuracy jumped from 7.9% to 48.1%. What changed in the answers Qwen used to get wrong?

Think back to the 15% tip on an \$80 bill. Suppose the edited model gives us the right answer, `$12`. What did the original model do?

Maybe it had already worked out that the tip was `$12`, but it kept repeating the same steps until it ran out of tokens. In that case, breaking the loop was enough for Qwen to submit the answer it already had.

Or maybe Qwen got the arithmetic wrong. Suppose it originally added \$8 for the first 10% and another \$8 for the remaining 5%, giving us a \$16 tip. This time, it gets the 5% right and adds just \$4. Here the edit would have corrected an arithmetic error.

**Both changes would earn Qwen the same point.** How much of the gain could we explain by breaking the loops?

[Fig.5](#figure-5) gives us one clue. With the same token budget, Qwen ran out of tokens on 33.1% of its responses after the edit, down from 93.0%. To explore whether Astra could also fix arithmetic errors, the researchers turned to **Gemma 3 270M**, which rarely got stuck in loops [[3]](#ref-3).

The best of Astra’s four edits raised Gemma’s MATH-500 score from 6.8% to 7.7%. On a separate set of problems, though, that same edit introduced about as many errors as it fixed [[4]](#ref-4).

So the clearest evidence we have is that **Astra helped Qwen break out of loops and solve more problems within the same token budget**. That was one of the researchers’ goals. How much of the gain, if any, came from better arithmetic remains an open question.

We’ve seen how Astra edited the weights of two other models. **How can a model edit its own weights?** In the next section, we’ll return to the paper by Fan and colleagues [[2]](#ref-2) to see how they did it.

## 5. How Can a Language Model Rewrite Its Own Weights?

### 5.1. How Was the Self-Rewriting Experiment Set Up?

In Section 4, Astra edited **Qwen3.5-0.8B**. Before the edit, that model scored 7.9% on MATH-500 ([Fig.5](#figure-5)).

For the self-rewriting experiment we’ll follow, Fan and colleagues [[2]](#ref-2) used a larger model, **Qwen3.5-27B**, and evaluated it on a different set of math problems drawn from DeepScaleR.

This time, the same model took on both roles.

- **The editor** analyzes the target’s mistakes, writes Python code, and decides which weights to change.
- **The target** answers questions using either its original or modified weights.

Both start with identical weights. The editor’s weights stay fixed, so it can still evaluate an edit even if the target stops producing sensible answers.

As in Section 4, training and gradient-based updates were prohibited. The editor could inspect the target’s hidden states, change its weights in Python, and compare both versions on the same practice problems. It had up to 20 forward passes and 200 Python executions to test its ideas. If none of the edits helped, it could leave the target’s weights unchanged.

Before the editor began, Fan and colleagues [[2]](#ref-2) gave the unedited target one attempt at each of 256 DeepScaleR practice problems. They used Math-Verify to check each final answer against the reference answer. If the target was still reasoning when it ran out of tokens, it got no credit.

The editor received the graded responses and a summary showing how often the target ran out of tokens and how often its completed answers were correct [[2]](#ref-2).

### 5.2. How Much Did Qwen’s Edits Improve Its Math Accuracy?

With a limit of 4,096 tokens per answer, the target ran out of tokens on **80.5% of the practice problems**. Yet nearly every answer it finished was correct [[2]](#ref-2). The editor set out to help the target finish more answers within the same token budget.

**One approach used the directional edit from Section 3.** The editor compared the target’s average hidden states across two groups of responses, 20 that finished and 20 that ran out of tokens. Based on its practice tests ([Fig.4](#figure-4)), the editor chose to weaken the direction separating the two groups by 5% in layer 8’s attention and MLP output matrices.

To evaluate the edits, Fan and colleagues [[2]](#ref-2) gave each version of the model eight attempts at each of 490 new DeepScaleR problems, with up to 16,384 tokens per attempt. The unedited 27B target scored **57.2%**. With the layer 8 edit, its accuracy rose to **58.3%**.

Fan and colleagues [[2]](#ref-2) asked the editor model to investigate unfinished answers. Their published summary of the instructions gives no hint of the approach that ultimately produced the largest gain in accuracy. **The editor model proposed that approach on its own.**

To see the idea, imagine the target has already calculated the `$12` tip but keeps going back to double-check the multiplication. The editor suspected that if earlier steps had less influence on what came next, the target might find it easier to move on.

Each of Qwen’s *linear-attention layers* keeps a fixed-size summary of earlier tokens. As it processes each new token, the layer updates that summary and reads from it without looking up every previous token’s key and value. I explore this idea in more detail in an earlier blog post [[6]](#ref-6).

A parameter called the *time-step bias* helps control how much of that summary carries over. As [Fig.6](#figure-6) illustrates, raising the bias makes earlier information fade faster.

<a name="figure-6"></a>

![An earlier signal starts at the same strength in both rows and fades more quickly with a higher time-step bias.](./images/05-signal-decay.svg)

<p align="center"><strong>Fig.6</strong> <em>How the time-step bias affects one signal in a linear-attention layer</em></p>

The bias was already part of Qwen’s architecture. **The editor chose to increase it by 0.5 in all 48 linear-attention layers.** It applied this change to the original target, independently of the layer 8 edit.

On the same 490 problems, the share of responses that ran out of tokens fell from 33.6% to 26.1%. Accuracy rose from **57.2% to 63.8%** [[2]](#ref-2).

Why did the 27B model get an additional 6.6% of its attempts right, while the 0.8B model got an additional 40.2% right after Astra’s edit in [Fig.5](#figure-5)? Look at how often each target ran out of tokens *before* the edit. The 0.8B model hit the 32,768-token limit on 93% of its MATH-500 responses [[3]](#ref-3). The 27B model hit its limit on 33.6% of its DeepScaleR responses, even with half as many tokens per attempt [[2]](#ref-2).

That gave Astra more room to help simply by getting answers to finish. With different targets, problems, and token budgets, the two accuracy gains alone can’t tell us which editor did a better job.

### 5.3. Can Qwen Repair a Damaged Copy of Itself?

If an edit fails to improve a model’s math score, it’s hard to tell why. Did the editor miss a fix, or was there no weight edit that could solve the problem? Fan and colleagues [[2]](#ref-2) designed a test where **they knew a fix existed**.

They damaged a copy of Qwen3.5-27B and asked the undamaged model to repair it. They told the editor only that some weights had been corrupted. They didn’t say where or how.

Without a clean set of weights to compare against, the editor used each matrix as its own reference. For every MLP and linear-attention output matrix, it divided the largest absolute weight by the median absolute weight.

In layer 30’s MLP output matrix, that ratio was **1,397**. The next highest was **162.3**. The editor flagged the layer 30 matrix, exactly where Fan and colleagues [[2]](#ref-2) had replaced eight rows with random noise.

The editor used **weight clipping**. It capped each weight’s magnitude at 15 times the median for its matrix, preserving the sign. Suspecting more widespread damage, it applied the same rule to 19 other matrices.

Fan and colleagues [[2]](#ref-2) tested the two parts of the repair separately on a different set of 200 math problems.

<a name="table-5"></a>

<p align="center"><strong>Table 5.</strong> <em>Accuracy on the same 200 math problems</em></p>

<table align="center">
  <thead>
    <tr><th align="left">Version of Qwen3.5-27B</th><th align="right">Accuracy</th></tr>
  </thead>
  <tbody>
    <tr><td>Original model</td><td align="right">58.5%</td></tr>
    <tr><td>Damaged copy</td><td align="right">0%</td></tr>
    <tr><td>Editor’s full repair (20 matrices)</td><td align="right">33.0%</td></tr>
    <tr><td>Only the other 19 matrices</td><td align="right">0.5%</td></tr>
    <tr><td>Only the damaged matrix in layer 30</td><td align="right"><strong>55.0%</strong></td></tr>
  </tbody>
</table>

The editor had located the fault but overestimated its extent. As [Table 5](#table-5) shows, clipping just the damaged matrix brought accuracy close to its original level. **Of the 139,264 weights in those eight rows, not one matched its original value after clipping** [[2]](#ref-2).

The editor had tested its changes only on text-based math problems. When Fan and colleagues [[2]](#ref-2) evaluated the damaged copy on 600 questions across six image benchmarks, **the editor’s full 20-matrix repair** raised accuracy from 7.3% to 70.2%. The undamaged model scored 84.3%.

## 6. Can a Model Make Itself a Better Editor?

Qwen improved its math score and repaired a damaged copy of itself. In both experiments, the **target** changed while the **editor** kept its original weights [[2]](#ref-2).

Fan and colleagues [[2]](#ref-2) propose letting the improved target become the editor in the next round. Would the version of Qwen that scored 63.8% also be better at finding the next useful edit? That question is at the heart of **recursive self-improvement**.

We’re choosing a topic for our next article. Would you like us to take a closer look at the latest developments in recursive self-improvement? Let us know in the comments below.

## References

<a name="ref-1"></a>
[1] K. Meng, D. Bau, A. Andonian, and Y. Belinkov, “[Locating and Editing Factual Associations in GPT](https://papers.nips.cc/paper_files/paper/2022/hash/6f1d43d5a82a37e89b0665b33bf3a182-Abstract-Conference.html),” *Advances in Neural Information Processing Systems*, vol. 35, 2022. [ROME implementation](https://github.com/kmeng01/rome/blob/main/rome/compute_v.py) · [GPT-2 XL settings](https://github.com/kmeng01/rome/blob/main/hparams/ROME/gpt2-xl.json).

<a name="ref-2"></a>
[2] J. Fan et al., “[Language Models Can Rewrite Their Own Weights](https://arxiv.org/abs/2611.21885v3),” *arXiv preprint* arXiv:2611.21885v3, 2026. [Fig.27, p. 49](https://arxiv.org/pdf/2611.21885v3#page=49).

<a name="ref-3"></a>
[3] R. Takehi, J. Teoh, A. Zhang, and O. Khattab, “[Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights](https://rikiyat.github.io/blog/weight-space-programming/),” research blog, Nov. 2, 2026, Experiment 8.

<a name="ref-4"></a>
[4] R. Takehi et al., “[Experiment 8. Astra edits Qwen3.5-0.8B’s weights to make it better at math](https://github.com/RikiyaT/lm_understand-logs/tree/main/exp8_math),” experiment logs, 2026. Qwen run `p50c`. [Initial prompt](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/runs/p50c/turns/t001/prompt.txt) · [Sample answers](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/runs/p50c/turns/t005/prompt.txt) · [Astra’s final report](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/runs/p50c/work_notes/final_report.md) · [Paired results](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/runs/p50c/final_answer.md). Gemma follow-up. [Evaluation and all four edits](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/gemma_followup/README.md) · [Layer 17 edit and confidence interval](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/gemma_followup/runs/g25b/final_answer.md) · [Paired answer counts](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/gemma_followup/runs/g25b/work_notes/notes.md).

<a name="ref-5"></a>
[5] Qwen Team, “[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B),” model card and [architecture configuration](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json).

<a name="ref-6"></a>
[6] Bato, “[From GPT-2 to Kimi K3: How Language Models Learned to Manage Memory](https://aiadvances.org/from-gpt-2-to-kimi-k3-how-language-models-learned-to-manage-memory-e0e08ac195be),” *AI Advances*, Aug. 15, 2026.
