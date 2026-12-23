# Backpropagation (Manual)

A single weight can affect several predictions. Backpropagation uses the chain rule to collect those effects without repeating a forward pass for each parameter. Here each sample occupies a row and each output unit owns a column of its weight matrix.

## The loss sets the gradient scale

Let $X$ have $n$ rows and $d$ features. With $h$ hidden units and $k$ outputs, $W_1$ has shape $(d,h)$ and $W_2$ has shape $(h,k)$. Their biases $b_1$ and $b_2$ have lengths $h$ and $k$. The hidden preactivation $Z_1=XW_1+b_1$ and activation $A_1=\operatorname{ReLU}(Z_1)$ both have shape $(n,h)$.

Predictions $\widehat Y=A_1W_2+b_2$ and targets $Y$ each have shape $(n,k)$. The loss $L$ averages the squared length of each residual over samples. Differentiating one squared residual contributes twice its signed value. The output gradient $G_2$ therefore has the same shape as the predictions.

$$
G_2=\frac{\partial L}{\partial\widehat Y}
=\frac{2}{n}(\widehat Y-Y)
$$

Adding an output feature adds a squared term to each sample's loss. It leaves the denominator unchanged.

## How examples contribute to one weight

Changing the weight linking hidden unit $j$ to output $r$ changes sample $i$'s prediction at rate $A_{1,ij}$. Multiplying by the corresponding loss gradient and summing over samples gives one entry of the weight gradient.

$$
\frac{\partial L}{\partial W_{2,jr}}
=\sum_{i=1}^{n}A_{1,ij}G_{2,ir}
$$

Together these entries form $\nabla_{W_2}L=A_1^\top G_2$, of shape $(h,k)$. A bias enters each row with coefficient one, so its gradient is the column sum of $G_2$.

## How the gradient reaches the input layer

Each hidden unit contributes to every output through its row of $W_2$. The product $G_2 W_2^\top$ sums these paths for each sample. The ReLU derivative then determines which entries reach the preactivation. With $\odot$ denoting elementwise multiplication, the hidden gradient is

$$
G_1=(G_2W_2^\top)\odot\mathbf{1}_{Z_1>0}.
$$

The same weight argument gives $\nabla_{W_1}L=X^\top G_1$ of shape $(d,h)$. Summing the rows of $G_1$ gives the first bias gradient.

## A hidden unit can block a large gradient

Take one sample with input $2$, hidden preactivations $(1,-1)$ and output weights $(3,4)^\top$. With zero output bias the activation $(1,0)$ produces $3$. For target $2$ the residual is $1$, so the output bias gradient is $2$ and the output weight gradient is $(2,0)^\top$.

The two activations receive gradients $(6,8)$. Only the first passes through ReLU, so $G_1=(6,0)$ and the first weight gradient is $(12,0)$. The larger downstream weight leads to no change in its incoming hidden weight.

## Checking a gradient numerically

For one scalar parameter $w$, hold all other parameters fixed. A small positive perturbation $s$ gives a central difference estimate

$$
\frac{L(w+s)-L(w-s)}{2s}.
$$

Large steps can cross a ReLU boundary, while very small steps lose precision when subtracting nearly equal losses. Check a few parameters away from zero preactivations. Checking every parameter costs two forward passes each, while a single backward pass reuses the activations and downstream gradients for all parameters.

Across many layers, repeated products with small weights or inactive derivatives can shrink gradients. Large gains along the same directions can amplify them. A small gradient alone does not establish an error in the chain rule.

## Common mistakes to avoid

- **Dropping the factor of two.** A half squared loss would cancel it, but the stated loss contains the full square.
- **Averaging a second time.** The output gradient already includes the batch denominator.
- **Reversing the weight axes.** The gradient must have the same input and output axes as the weight it describes.
- **Passing gradients through zero.** The chosen ReLU derivative blocks entries at zero as well as below it.