# Optimization Guide

This guide explains how to configure the numerical solver cleanly.
All examples use consistent notation and US English spelling.

## Overview

The solver minimizes a smooth objective function over a closed domain.
Users can analyze convergence behavior from the summary output.

### Key Parameters

- **Tolerance**: Target residual norm before stopping.
- **Max Steps**: Upper bound on solver iterations.
- **Step Size**: Initial learning rate for *gradient* updates.

## Example Configuration

```python
config = {
    "tolerance": 1e-6,
    "max_steps": 500,
    "color": "blue",
}
```

## Convergence Bound

When the objective is strongly convex, the error obeys:

$$
\varepsilon_{t} \leq \exp(-c \cdot t) \cdot \varepsilon_{0}
$$

See the [official documentation](https://example.com/docs) for details.
