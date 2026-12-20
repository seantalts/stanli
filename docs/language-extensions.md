# Stanli language extensions

> **CmdStan portability:** Models using `@vectorize`, `@vjp`, or `@grad` compile only in stanli, not CmdStan.

stanli compiles models with its own fork of `stanc3`, adding three
stanli-specific function attributes that let you supply custom derivatives or
vectorize user-defined scalar functions without writing C++:

## Which attribute do I want?

| Attribute | When to use it | What you write | Composes with |
| --- | --- | --- | --- |
| **`@vectorize`** | Let a scalar user function accept container arguments (with loop lowering and automatic `propto` pruning for densities) | Annotate a scalar function returning `real`; call it with vectors, row vectors, matrices, or arrays | `@vjp(g)`, `@grad` |
| **`@vjp(g)`** | Supply a custom reverse-mode pullback when the derivative is a short closed-form formula separate from the value | Write a companion Stan function `g(..., y, dy)` returning argument adjoints; attach `@vjp(g)` to `f` | `@vectorize` |
| **`@grad`** | Compute a function's value and partial derivatives in **one pass** when they share most of their work (e.g. a series or convergence loop) | Annotate `f` with `@grad` and end with scoped `return with_grad(v, dx, ...);` | `@vectorize` |

For standard-library uses of `@vjp`, see
[`runtime/stdlib/README.md`](../runtime/stdlib/README.md#vjp-means-a-hand-written-derivative).

## Custom reverse-mode derivatives with `@vjp(g)`

Put `@vjp(g)` above a function `f` to make stanli use your Stan function `g`
as the derivative of `f`, instead of differentiating the body of `f`.

`g` takes:
1. the arguments of `f`,
2. the result `y` of `f`, and
3. the incoming adjoint `dy`.

It returns the adjoint of each argument that is neither `data` nor an integer,
in order, as a tuple when there are several:

```stan
tuple(real, real) mul_vjp(real a, real b, real y, real dy) {
  return (dy * b, dy * a);
}

@vjp(mul_vjp)
real mul(real a, real b) {
  return a * b;
}
```

### Rules and limits

- `f` cannot end in `_lp`, `_jacobian`, or `_rng`.
- `g` must not print or raise an error.
- `reduce_sum`, `reduce_sum_static`, and `map_rect` use `g` when you pass them
  `f`.
- A user `@vjp` function cannot be an ODE or other solver callback, or be
  called inside one, when the gradient needs the solve's derivative. In
  `generated quantities`, or in a solve whose inputs are all data, it is
  allowed, and the solver differentiates the body of `f`.

## Value and gradient in one pass with `@grad`

Use `@grad` when a function's value and its derivatives share most of their
work, such as a series expansion or a loop that runs until convergence: `@vjp`
would run that loop once for the value and again in the reverse pass.

Annotate a normal single `real`-returning function with `@grad` and return the
primal value together with its partial derivatives using scoped variadic
`return with_grad(v, dx, ...);`:

```stan
@grad
real log_series(real x, real y) {
  real v = 0;
  real dx = 0;
  real dy = 0;
  int k = 0;
  real term = 1;
  while (k < 100 && abs(term) > 1e-16) {
    k += 1;
    term = (x / y)^k / k;
    v += term;
    dx += term * k / x;
    dy -= term * k / y;
  }
  return with_grad(v, dx, dy);
}
```

### How `with_grad(...)` works

- **Scoped to `@grad`:** `with_grad(...)` is recognized only in `return`
  position inside `@grad`-annotated functions. It adds zero global keywords or
  builtins — `with_grad` remains a normal identifier everywhere outside `@grad`.
- **Variadic and compile-time type-checked:** `with_grad` accepts one active
  argument (`return with_grad(v, dx);`) or `N` active arguments uniformly. The
  first argument is the `real` primal value; the remaining arguments are the
  partial derivatives matching each non-`data`, non-`int` parameter in order
  (a `vector` argument gets a `vector` of partials, and so on). `stanc3`
  validates the exact partial count and types at compile time.
- **Guards and rejections remain allowed:** `reject(...)` and support guards
  such as `return negative_infinity();` are permitted alongside
  `return with_grad(...)`.
- **Dead-code elimination of unused partials:** at any call site, stanli
  computes partials only for arguments that are parameters (and none in
  `generated quantities`). Code that feeds only unused partials — including
  loops — is eliminated automatically.
- **Zero-adjoint safety:** when the incoming adjoint reaching `f` is `0`, every
  argument's adjoint is `0`, even if a partial is infinite or `NaN`.

### Rules and limits

- `f` must return `real`, can be a density (`_lpdf`, `_lpmf`), and cannot end
  in `_lp`, `_jacobian`, or `_rng`.
- Arguments must be `int`, `real`, `vector`, `row_vector`, `matrix`, or arrays
  of them.
- A check inside code that computes only unused partials is removed together
  with that code.
- `@grad` composes with `@vectorize`, which then supplies the value and
  partials of each element call.
- Inside a solver callback, the gradient comes from differentiating the value
  that the function computes, as the C++ backend does everywhere.

## Vectorized user functions with `@vectorize`

Put `@vectorize` above a function that takes only `int` and `real` arguments
and returns `real`, and you can call it with containers the way you call Stan's
built-in functions:

```stan
@vectorize
real my_normal_lpdf(real y, real mu, real sigma) {
  if (sigma <= 0) reject("sigma must be positive, found ", sigma);
  return -0.5 * square((y - mu) / sigma) - log(sigma)
         - 0.5 * log(2 * pi());
}

@vectorize
real softplus(real x) {
  return log1p_exp(x);
}
```

### Container rules

- **Densities (`_lpdf`, `_lpmf`, `_lcdf`, `_lccdf`):** follow the rules of
  Stan's built-in densities. Each argument is a scalar or a one-dimensional
  container (`vector`, `row_vector`, or a one-dimensional array); all
  containers must have the same size, and the call returns the sum of the
  element calls. So `y ~ my_normal(mu, sigma)` works with a `vector y`.
- **Other functions:** follow the rules of `exp` and `log`. Every container
  argument must have the same type and size, and the call returns a container
  of that shape with the function applied to each element (for example,
  `softplus(x)` returns a `matrix` for a `matrix x`).
- A size mismatch raises the same error as Stan's built-in functions.
- `@vectorize` composes with `@vjp` and `@grad`, which then give the derivative
  of each element call.

### Loop lowering and automatic `propto` pruning

stanli runs a vectorized call as one loop and does not unroll it, so a model
with a large `N` compiles as fast as one with a small `N`. A statement
`target += f_lpdf(...)` or `y ~ f(...)` lowers to the same loop you would write
by hand and runs as fast as that loop.

When you call an `_lpdf` or `_lpmf` function with `~` or as `_lupdf`/`_lupmf`,
stanli drops additive terms of its result that are constant, just as Stan does
for its own densities:

- A term is dropped when it is added to the returned value at the top level of
  the function, reads no parameter (directly or through a condition or loop
  that decides its value), and comes after the argument checks.
- The function may return early only via a support guard such as
  `if (y < 0) return negative_infinity();`; with any other early return, stanli
  keeps every term.
- A function call inside a dropped term still runs so any error rejects the
  draw; only its value is dropped, even when that value is infinite or `NaN`.
- Other user functions, and functions annotated with `@vjp` or `@grad`, keep
  every term.

CmdStan cannot compile a model that calls a `@vectorize` user function with
containers; the fork's C++ backend reports an error instead.

## Declaration annotations (`@name`, upstream `stanc3`)

Declaration annotations such as `@latent` on parameter declarations are an
upstream `stanc3` feature (`stan-dev/stanc3#1439`), not a stanli-only language
extension:

```stan
parameters {
  real<lower=0> sigma;
  @latent vector[J] alpha;
}
```

The default sampler ignores declaration annotations. stanli's experimental
[Laplace whitening](laplace-whitening.md) algorithm uses `@latent` to identify
random effects (you can also pass `latent=` in Python or `latent =` in R
without annotating the `.stan` file).
