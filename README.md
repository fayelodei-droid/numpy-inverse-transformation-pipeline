# NumPy Inverse Transformation Pipeline

A NumPy-based educational pipeline for forward and inverse linear transformations of batches of points, with input validation, singular matrix handling, numerical error metrics, and automated tests.

## Overview

Geometric transformations are fundamental to computer vision, robotics, and 3D graphics. This project demonstrates how to transform a batch of points and recover their original coordinates using an inverse matrix, without Python loops.

## Mathematical foundation

For a batch of row-vector points `P` and an invertible square transformation matrix `A`:

- Forward transformation: `Q = P @ A.T`
- Inverse transformation: `P_restored = Q @ inv(A).T`
- Absolute error: `E = abs(P - P_restored)`
- MAE: `mean(E)` across all coordinates
- Maximum error: `max(E)`
- Verification: `np.allclose(P, P_restored)`

## Pipeline

| Function | Responsibility |
| --- | --- |
| `validate_inputs` | Convert inputs to float arrays; check shapes, compatibility, nonempty inputs and finite values. |
| `transform_points` | Apply the linear transformation to every point. |
| `restore_points` | Recover coordinates; return `None` if inversion raises `LinAlgError`. |
| `calculate_restoration_error` | Calculate absolute error, MAE, maximum error and approximate equality. |
| `run_pipeline` | Coordinate the operations and return a structured result. |

## Installation

Requires Python 3 and NumPy. From the repository directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.

## Example

```bash
python3 example.py
```

Input matrix and points:

```python
A = [[2, 1], [0, 3]]
P = [[1, 1], [3, 1], [3, 3], [1, 3]]
```

Expected transformed points:

```text
[[3. 3.]
 [7. 3.]
 [9. 9.]
 [5. 9.]]
```

The restored points match the original points within floating-point tolerance. MAE and maximum absolute error are zero or close to zero, and `verified` is `True`.

Invalid input raises `ValueError`. If inversion fails, the pipeline returns `{"status": "error", "reason": "Singular matrix."}`.

## Testing

```bash
python3 -m unittest test_inverse_pipeline -v
```

The suite contains 16 unit and integration tests covering data types, invalid dimensions, empty inputs, non-finite values, forward and inverse transformations, singular matrices, error metrics, 3D transformations, input mutation, and propagation of validation errors.

## Repository structure

```text
inverse_pipeline.py       Core pipeline
example.py                Runnable example
test_inverse_pipeline.py  Automated tests
requirements.txt          Dependencies
README.md                 Documentation
.gitignore                Git exclusions
```

## Scope and limitations

This is a learning project for linear transformations, not a production geometry library. It does not handle translations or general affine transformations directly. Nearly singular or ill-conditioned matrices can produce inaccurate results even when inversion succeeds. The `verified` field reports numerical agreement using NumPy's default tolerances; `status: success` indicates that inversion completed, not necessarily that verification passed. In production numerical applications, solving a linear system with `np.linalg.solve` can be preferable to explicitly computing an inverse.

## Skills demonstrated

Python, NumPy, linear algebra, vectorization, numerical error analysis, input validation, exception handling, function composition, and automated testing.
