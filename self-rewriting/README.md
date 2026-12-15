# From Gradient Descent to Self-Rewriting: How Language Models Learned to Edit Their Own Weights

## 1. How Do We Traditionally Change a Neural Network’s Behavior?

Suppose you’ve built a spam filter. One morning, you find this subject line in your inbox.

> Claim your free prize today!

Why did the filter let it through? And if you could change just one weight to catch it, which one would you pick?

Our spam filter uses logistic regression. Every word in its vocabulary gets its own binary feature (1 if the word appears in the subject line, 0 otherwise) and its own learned weight.

The filter multiplies each feature by its weight, adds up the products and the bias, then passes that single score through a sigmoid to get the probability of spam.

Suppose “free” has a weight of 0.6. It contributes 1 × 0.6 = 0.6 to this email’s score. In a subject without “free,” it contributes 0 × 0.6 = 0.

With a bias of −2 and “prize” as the only other word in this subject with a nonzero weight, we get the following score.

| Bias | “free” | “prize” | Total score |
|---:|---:|---:|---:|
| −2 | +0.6 | +0.4 | −1 |

The sigmoid function turns that −1 into a spam probability of 27%. Our filter sends anything below 50% to the inbox.

What if we gave “free” more weight? Raising it from 0.6 to 2.6 adds two points to the score. The score rises from −1 to +1, and the spam probability jumps from 27% to 73%. The filter catches the email.

Then a coworker sends you this.

> Are you free for lunch?

“Free” means something different here. Our model gives it the same extra two points.

![Adding 2 to the weight of “free” raises the prize email’s spam probability from 27% to 73% and the lunch invitation’s from 40% to 83%. The meeting reminder stays at 12%.](./images/01-spam-filter.png)

We picked “free” and added two points by hand. How would training decide which weights to change, and by how much?

Let’s go back to the original weights and train on both emails as one batch. We label the prize email as spam and the lunch invitation as legitimate. For each email, a loss function measures how far the prediction is from the label.

Increasing the weight of “free” would lower the loss on the prize email but raise it on the lunch invitation. Increasing the weight of “prize” would help with the first email and leave the second untouched. The word “prize” never appears in the invitation.

We average the two losses and use **backpropagation** to compute how that average changes with each weight. The resulting gradients capture both emails’ contributions. The optimizer then updates the weights once for the whole batch.

We could also have edited “prize” directly. We knew where to look because each weight in our filter has a word attached to it.

Now suppose a language model says the capital of France is Lyon. There’s no weight labeled “capital of France.” **How do we find and edit the relevant weights without retraining the model?**
