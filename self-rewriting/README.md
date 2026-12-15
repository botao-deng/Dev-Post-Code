# From Gradient Descent to Self-Rewriting: How Language Models Learned to Edit Their Own Weights

## 1. How Do We Traditionally Change a Neural Network’s Behavior?

Suppose you’ve built a spam filter. One morning, you find this subject line in your inbox.

> Claim your free prize today!

Why did the filter let it through? And if you could change just one weight to catch it, which one would you pick?

Let’s use a simple spam filter we can work through by hand. It’s a logistic regression model that tracks which words appear in the subject line. The input for “free” is 1 if the subject contains “free” and 0 otherwise. The model outputs a single spam probability for the entire email.

To calculate the score, we start with the model’s bias and add the learned weight of each word present. Suppose only “free” and “prize” have nonzero weights in this subject.

| Bias | “free” | “prize” | Total score |
|---:|---:|---:|---:|
| −2 | +0.6 | +0.4 | −1 |

The sigmoid function turns that −1 into a spam probability of 27%. Our filter sends anything below 50% to the inbox.

What if we gave “free” more weight? Raising it from 0.6 to 2.6 adds two points to the score. The score rises from −1 to +1, and the spam probability jumps from 27% to 73%. The filter catches the email.

Then a coworker sends you this.

> Are you free for lunch?

“Free” means something different here. Our model gives it the same extra two points.

![Adding 2 to the weight of “free” raises the prize email’s spam probability from 27% to 73% and the lunch invitation’s from 40% to 83%. The meeting reminder stays at 12%.](./images/01-spam-filter.png)

What happens if we train on both emails together? The prize email pushes the weight of “free” up. The lunch invitation pushes it down. A word like “prize” gets a push from the first email and none from the second.

Backpropagation gives us the gradient of the batch loss with respect to each weight. An optimizer uses those gradients to update the weights. The same principle applies when you fine-tune a language model with billions of parameters.

But suppose we could trace a model’s mistake to a particular set of weights. Could we edit them directly and leave the rest of the model’s behavior intact?
