# From Gradient Descent to Self-Rewriting: How Language Models Learned to Edit Their Own Weights

## 1. How Do We Traditionally Change a Neural Network’s Behavior?

Imagine we’ve built a spam filter. One morning, we find an email in our inbox with this subject line.

> Claim your free prize today!

Why did the filter let it through? If we could change just one weight to catch it, which one would we pick?

Our spam filter uses logistic regression. Every word in its vocabulary gets its own binary feature (1 if the word appears in the subject line, 0 otherwise) and its own learned weight.

The filter multiplies each feature by its weight, adds up the products and the bias, then passes that single score through a sigmoid to get the probability of spam.

Our filter recognizes all five words in the subject line, so all five features are 1. To keep the arithmetic simple, let’s assume the weights for “claim,” “your,” and “today” are zero. Only “free” and “prize” add to the score, contributing 0.6 and 0.4 respectively.

<a name="table-1"></a>

<p align="center"><strong>Table 1.</strong> <em>How the five words and the bias add up to a spam score of −1</em></p>

<table align="center">
  <thead>
    <tr><th align="right">Bias</th><th align="right">“claim”</th><th align="right">“your”</th><th align="right">“free”</th><th align="right">“prize”</th><th align="right">“today”</th><th align="right">Total score</th></tr>
  </thead>
  <tbody>
    <tr><td align="right">−2</td><td align="right">0</td><td align="right">0</td><td align="right">+0.6</td><td align="right">+0.4</td><td align="right">0</td><td align="right">−1</td></tr>
  </tbody>
</table>

The sigmoid function turns the score of −1 in [Table 1](#table-1) into a spam probability of 27%. Our filter sends anything below 50% to the inbox.

What if we gave “free” more weight? Raising it from 0.6 to 2.6 adds two points to the score. The score rises from −1 to +1, and the spam probability jumps from 27% to 73%. The filter catches the email.

Then a coworker sends us an email.

> Are you free for lunch?

“Free” means something different here. Our filter still adds the same two points. As [Figure 1](#figure-1) shows, the invitation’s spam probability jumps from 40% to 83%.

<a name="figure-1"></a>

![Adding 2 to the weight of “free” raises the prize email’s spam probability from 27% to 73% and the lunch invitation’s from 40% to 83%. The meeting reminder stays at 12%.](./images/01-spam-filter.png)

<p align="center"><strong>Figure 1.</strong> <em>How increasing the weight of “free” affects three emails</em></p>

We picked “free” and added two points by hand. How would training decide which weights to change, and by how much?

Let’s undo our edit and train on both emails together, labeling spam as 1 and legitimate mail as 0. We want the spam probability to go up for the prize email and down for the lunch invitation.

Increasing the weight of “free” raises the spam probability for **both** emails. That helps with one prediction and hurts the other. Increasing the weight of “prize” raises it only for the first email, since “prize” never appears in the invitation.

During training, the two emails push the weight of “free” in opposite directions. How strongly each one pushes depends on how far its prediction is from the correct label. **Backpropagation** computes the gradients, and the optimizer uses the combined signal from both emails to update each weight once per batch.

In our logistic regression model, each word maps directly to a weight. If we want to change how much “prize” counts, we know exactly which number to edit.

In a language model, there’s no weight labeled “capital of the UK.” **How would we change the model’s answer if the capital moved?**

## 2. Can We Edit a Neural Network Without Retraining It?

The UK’s capital is London. For a thought experiment, let’s imagine the UK moves its capital to Manchester. Our model still answers “London.”

[Figure 2](#figure-2) shows how we’ll check the edit. We want the model to answer “Manchester” however we phrase the capital question. When we ask about the UK’s currency, we still want it to say “the pound.”

<a name="figure-2"></a>

![In our fictional scenario, two questions about the UK capital should now yield Manchester. The currency should still be the pound.](./images/02-model-editing.png)

<p align="center"><strong>Figure 2.</strong> <em>Which answers should change if the UK moves its capital?</em></p>

### 2.1. Where Should We Edit the Model?

Before we change the answer, let’s find out how the model recalls “London.” We’ll use a technique called **causal tracing** [[1]](#ref-1).

> The capital of the UK is ___

Suppose our tokenizer gives us six tokens, one per word. The model converts each token into a vector called an *embedding*. All six tokens pass through the same layers. Each layer produces six updated vectors, one per position. We call these vectors *hidden states*.

Let’s save these vectors as shown in [Table 2](#table-2), one per cell. Column E tracks “UK” from its input embedding (E0) through the layers. The model uses the final vector in column F to predict the next token.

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

Now we add random noise to a copy of E0. Through attention, “is” can pick up information from “UK,” so changing E0 can affect the prediction. Suppose the probability of “London” drops from 90% to 10%.

**Which single cell, if restored, brings that probability back up the most?**

1. We start with the noisy input. After layer 1, we replace the vector for “UK” with the original E1, finish the run, and record the probability of “London.”
2. We start over with the same noisy input. This time we leave E1 alone and restore only E2.
3. We continue down column E, restoring one cell per run. We can test the other columns the same way.

[Table 3](#table-3) compares two example runs, one restoring E8 and the other restoring E12, against the original and noisy runs.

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

Restoring E12 brings the probability from 10% to 75%. That tells us this hidden state helped the model recall London. We still need to decide which part of the layer to edit.

Tracing attention and feed-forward networks (MLPs) separately revealed that MLPs in the middle layers often played an important role in factual recall [[1]](#ref-1). For our example, suppose those tests point us toward the MLP in layer 12.

### 2.2. What Should the MLP Output for the Model to Predict Manchester?

Let’s go back to the original prompt with **no noise**. The E12 we saved came from a run that predicted “London.” We want “Manchester,” so we’ll try changing just the part of E12 contributed by the MLP.

**We start with the MLP’s original output.** Suppose it’s `[2, 5]` in our simplified example. We add a temporary adjustment called *delta*. In Rank-One Model Editing (ROME) [[1]](#ref-1), we start delta at `[0, 0]`, so the first time through, the rest of the model still receives `[2, 5]`.

Even when “London” ranks first, the model also assigns a probability to “Manchester.” That gives us feedback. We can use backpropagation to ask which way to move each number in delta to make “Manchester” more likely.

We keep the weights frozen and update only delta. But moving the capital doesn’t change what the UK *is*. Suppose the model originally completed “The UK is a ___” with “country.” We’d still want “country” to be likely after the move.

So as we adjust delta, ROME also checks that second prompt and penalizes large shifts in the probabilities it assigns to possible next words.

Suppose we end up with a delta of `[+1, −2]`. Adding it to `[2, 5]` gives us `[3, 3]`. Remove the temporary adjustment and we’re back to `[2, 5]`.

So far, we’ve used backpropagation only to find delta. **The model’s weights are still unchanged.** ROME now uses the desired output to calculate a separate, *rank-one update* to the MLP’s output weight matrix [[1]](#ref-1). The goal is for the MLP to produce `[3, 3]` on its own for the UK example while changing its outputs for other inputs as little as possible.

In Section 2, we saw how to edit **a single fact**. In our fictional scenario, we wanted the model to answer “Manchester” instead of “London” whenever we asked about the UK’s capital.

In Section 3, we’ll explore how to change **a behavior that shows up across many different questions**. Imagine we ask it to calculate a tip. It gets the right amount, then repeats the calculation until it runs out of space for a final answer. We see the same thing when we ask it to solve an equation or convert miles to kilometers.

We’ll look for what these unfinished responses have in common inside the model, then see how a small change to its weights could help it stop repeating itself and give us the answer.

## 3. How Can We Change a Model’s Behavior Across Many Questions?

We ask our model the same question twice. How much should we tip on an \$80 bill at 15%?

> **First attempt**  
> \$12.

> **Second attempt**  
> 0.15 × 80 = 12. Let’s double-check. 0.15 × 80 = 12. Let’s double-check. 0.15 × 80 = 12. …

Both attempts get the math right. We want to prevent the loop, whatever the answer happens to be.

### 3.1. What Do the Repeating Responses Have in Common?

Suppose we also get one of each kind of answer when we solve an equation and convert miles to kilometers. How do we compare six answers of different lengths?

Recall [Table 2](#table-2). **A hidden state is the output of a complete Transformer layer at one token position.** If our answer has three tokens, each layer gives us three vectors.

Suppose the model generates `$12.` in three tokens. Let’s look at layer 8 for now. We’ll come back to how we choose a layer. We leave out the question itself and use two numbers per vector so we can plot them.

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

We repeat this at each layer. Now we have **one vector per response per layer**. [Figure 3](#figure-3) shows the same six answers at layers 8 and 9. Each open circle represents one answer. Each filled circle marks the average of the three answers in its group.

<a name="figure-3"></a>

![The arrow between the two group averages goes from (2, 2) to (5, 6) at layer 8 and from (2, 2) to (8, 10) at layer 9. Both plots use the same scale.](./images/03-behavior-direction.png)

<p align="center"><strong>Figure 3.</strong> <em>How answers that finish and answers that repeat cluster at layers 8 and 9</em></p>

At layer 8, the arrow goes from `[2, 2]` to `[5, 6]`. That gives us a direction to test, `[3, 4]`. At layer 9, the arrow goes six units right and eight units up. In this example, it’s twice as long.

### 3.2. How Do We Choose Which Layer to Edit?

The two group averages are farther apart at layer 9 in [Figure 3](#figure-3). Does that mean editing layer 9 will do more to prevent repetition?

**Not necessarily.** In our example, the answers that repeat are also much longer. What if layer 9’s arrow mainly reflects answer length?

We can check by comparing two answers of the same length to our tip question. Suppose both use 50 tokens. One explains how to find 10% and 5% of the bill and add them together. The other repeats the same calculation until it hits the 50-token limit.

If both land near the orange “Repeats” group at layer 9, we have a reason to be cautious. Weakening that signal might cut short a useful explanation just as easily as it cuts short a loop.

So how do we decide between layers 8 and 9? For each token, we can measure how much of the layer’s contribution points along the corresponding arrow in [Figure 3](#figure-3). **What happens if we reduce that amount by 5%?**

We make two copies of the model. We apply this change only at layer 8 in the first copy and only at layer 9 in the second. We’ll work through the calculation in Section 3.3.

Then we give all three models the same practice questions. If the layer 8 edit reduces repetition and preserves accuracy while the layer 9 edit makes no difference, we’d pick layer 8, even though its arrow is shorter.

[Figure 4](#figure-4) shows why it’s worth testing several layers [[2]](#ref-2). The model grouped answers by whether they finished before the token limit, so even long answers without repetition could end up in the unfinished group. The two group averages were farthest apart in late layers, yet edits at layers 56 and 48 often hurt accuracy. The final layer 8 edit improved accuracy in all three practice tests.

<a name="figure-4"></a>

![Most late-layer edits reduced accuracy. The final layer 8 edit gained 3.3, 1.1, and 8.5 percentage points across three practice tests.](./images/03-fan-figure-27.png)

<p align="center"><strong>Figure 4.</strong> <em>Changes in accuracy after editing different layers.</em> Reproduced from <a href="#ref-2">[2]</a>, Fig. 27, p. 49.</p>

### 3.3. How Do We Turn the Arrow Into a Weight Change?

In Section 2.2, we knew which word we wanted the model to predict. Here, the right answer changes with every question. What we have instead is a pattern shared by the responses that repeat.

Look back at layer 8 in [Figure 3](#figure-3). The arrow from the answers that finish to the answers that repeat points in the direction `[3, 4]`. If a layer keeps pushing the model’s hidden state in that direction, could a slightly smaller push make it easier to finish? That’s the hypothesis we’re testing.

**What exactly gets smaller?** The hidden state is the output of the whole layer at one token position. In our example, layer 8 takes the incoming hidden state and adds contributions from attention and the MLP. Let’s focus on what the MLP adds for one token.

Let’s rotate the layer 8 plot in [Figure 3](#figure-3) clockwise until the arrow points to the right. In [Figure 5](#figure-5), the arrow forms the long side of a right triangle with sides of 3 and 4 units. Rotating it keeps its length the same, so all 5 units now point to the right.

<a name="figure-5"></a>

<p align="center"><img src="./images/03-layer-8-rotation.png" width="500" alt="The arrow forms the hypotenuse of a 3–4–5 right triangle. Its length is the square root of 3 squared plus 4 squared, or 5 units. After rotation it spans 5 units horizontally."></p>

<p align="center"><strong>Figure 5.</strong> <em>The layer 8 arrow before and after rotation</em></p>

Now we can describe the MLP’s contribution in two parts. Suppose it moves us 5 units to the right and 2 units down.

<a name="table-5"></a>

<p align="center"><strong>Table 5.</strong> <em>The MLP’s contribution before and after a 5% reduction along the arrow</em></p>

<table align="center">
  <thead>
    <tr><th align="left">MLP contribution</th><th align="right">Along the arrow</th><th align="right">Perpendicular to it</th></tr>
  </thead>
  <tbody>
    <tr><td align="left">Before the edit</td><td align="right">5</td><td align="right">−2</td></tr>
    <tr><td align="left">After the edit</td><td align="right">4.75</td><td align="right">−2</td></tr>
  </tbody>
</table>

In [Table 5](#table-5), we reduced the horizontal part by 5% and left the vertical part alone. That horizontal part is the *projection* onto our arrow. For a token with no movement along the arrow, the edit changes nothing. If the movement points in the opposite direction, we shrink its magnitude by 5% too.

**How do we make that happen for every token?** Let’s look at the MLP’s final multiplication for one token, back in the original coordinates. Suppose two neurons feed into this step and their activations are `[0.4, 1]`. We’ll leave out the bias.

Each **row** gives us the weights we use to calculate one output. Each **column** shows how one neuron contributes to both outputs. Both calculations in [Figure 6](#figure-6) give us the same output, `[4.6, 2.8]`.

<a name="figure-6"></a>

![By rows, we calculate each output separately. By columns, we add 0.4 times the first column to 1 times the second. Both give us 4.6 and 2.8.](./images/03-mlp-rows-and-columns.png)

<p align="center"><strong>Figure 6.</strong> <em>Two ways to compute the same MLP output</em></p>

Why look at columns? Every token uses the same columns, even when the activations change. If we shrink each column’s projection onto the arrow by 5%, the projection of their weighted sum shrinks by 5% too.

<a name="table-6"></a>

<p align="center"><strong>Table 6.</strong> <em>How the 5% reduction changes the MLP’s output weights</em></p>

<table align="center">
  <thead>
    <tr><th align="left">Column</th><th align="left">Original weights</th><th align="left">Edited weights</th><th align="left">Why?</th></tr>
  </thead>
  <tbody>
    <tr><td align="left">First</td><td align="left"><code>[4, −3]</code></td><td align="left"><code>[4, −3]</code></td><td align="left">Perpendicular to the arrow</td></tr>
    <tr><td align="left">Second</td><td align="left"><code>[3, 4]</code></td><td align="left"><code>[2.85, 3.8]</code></td><td align="left">Entirely along the arrow, so we multiply by 0.95</td></tr>
  </tbody>
</table>

Let’s check the weights in [Table 6](#table-6). In our rotated view, the first column points 5 units down. Multiplying by 0.4 gives us 2 units down. The second column contributes all the rightward movement, so editing it takes us from 5 units right to 4.75, just as in [Table 5](#table-5).

For a column pointing somewhere in between, we shrink only its projection. Every adjustment is a multiple of the same vector, `[3, 4]`. That’s what makes the change to the matrix a **rank-one update**.

In the layer 8 experiment, the model applied this rule to both the MLP and attention output matrices [[2]](#ref-2). Once we’ve chosen the direction and the percentage, we can calculate the new weights directly, without backpropagation.

A 5% reduction in the projection tells us exactly how we changed the matrix. It tells us nothing yet about how often the model will repeat itself. For that, we need to test the edited model on fresh questions, including ones that require long solutions.

So far, we’ve designed the experiments and decided which edits to keep. Could another language model do that work for us?

## References

<a name="ref-1"></a>
[1] K. Meng, D. Bau, A. Andonian, and Y. Belinkov, “[Locating and Editing Factual Associations in GPT](https://papers.nips.cc/paper_files/paper/2022/hash/6f1d43d5a82a37e89b0665b33bf3a182-Abstract-Conference.html),” *Advances in Neural Information Processing Systems*, vol. 35, 2022. [ROME implementation](https://github.com/kmeng01/rome/blob/main/rome/compute_v.py).

<a name="ref-2"></a>
[2] J. Fan et al., “[Language Models Can Rewrite Their Own Weights](https://arxiv.org/abs/2611.21885v3),” *arXiv preprint* arXiv:2611.21885v3, 2026. [Fig. 27, p. 49](https://arxiv.org/pdf/2611.21885v3#page=49).
