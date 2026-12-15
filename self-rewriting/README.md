# From Gradient Descent to Self-Rewriting: How Language Models Learned to Edit Their Own Weights

## 1. How Do We Traditionally Change a Neural Network’s Behavior?

Suppose you’ve built a spam filter, and this email just landed in your inbox.

> Claim your free prize today!

You open up the model. For simplicity, it’s a single sigmoid neuron with one binary input per word. If a word appears in the email, its weight gets added to the score. The sigmoid turns that score into a probability.

The score for this email is −1, so the model puts the probability of spam at 27%. Your filter flags anything at or above 50%. You could fix this particular mistake in one line.

```python
weights["free"] += 2
```

The score goes from −1 to +1. That brings the spam probability up to 73%. Problem solved, right?

![Adding 2 to the weight of “free” raises the prize email’s spam probability from 27% to 73% and the lunch invitation’s from 40% to 83%. The meeting reminder stays at 12%.](./images/01-spam-filter.png)

Your coworker’s lunch invitation just went to spam.

This is where training helps. Give the model a batch of labeled emails that includes both messages. The prize email pushes the weight of “free” up. The lunch invitation pushes it down. A word like “prize” gets a push from the first email and none from the second.

Backpropagation gives us the gradient of the batch loss with respect to each weight. An optimizer uses those gradients to update the weights. The same principle applies when you fine-tune a language model with billions of parameters.

But suppose we could trace a model’s mistake to a particular set of weights. Could we edit them directly and leave the rest of the model’s behavior intact?
