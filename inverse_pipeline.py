import numpy as np


def validate_inputs(matrix, points):
    arr_matrix = np.asarray(matrix, dtype=float)
    arr_points = np.asarray(points, dtype=float)

    if arr_matrix.ndim != 2 or arr_matrix.shape[0] != arr_matrix.shape[1]:
        raise ValueError("Matrix must be two-dimensional and square.")
    if arr_points.ndim != 2:
        raise ValueError("Points must be two-dimensional.")
    if arr_matrix.size == 0 or arr_points.size == 0:
        raise ValueError("Inputs must not be empty.")
    if arr_matrix.shape[0] != arr_points.shape[1]:
        raise ValueError("Incompatible dimensions.")
    if not np.all(np.isfinite(arr_matrix)) or not np.all(np.isfinite(arr_points)):
        raise ValueError("Inputs must contain finite values.")

    return arr_matrix, arr_points


def transform_points(matrix, points):
    matrix_trans = matrix.T
    points_transformed = points @ matrix_trans
    return points_transformed


def restore_points(matrix, transformed_points):
    try:
        inv_matrix = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return None
    else:
        inv_trans_matrix = inv_matrix.T
        points_restored = transformed_points @ inv_trans_matrix
        return points_restored


def calculate_restoration_error(original_points, restored_points):
    abs_error = np.abs(original_points - restored_points)
    mae = np.mean(abs_error)
    max_error = np.max(abs_error)
    all_close = np.allclose(original_points, restored_points)

    result = {
        "absolute_error": abs_error,
        "mae": mae,
        "max_error": max_error,
        "verified": all_close
    }
    return result


def run_pipeline(matrix, points):
    arr_matrix, arr_points = validate_inputs(matrix, points)
    transformed_points = transform_points(arr_matrix, arr_points)
    restored_points = restore_points(arr_matrix, transformed_points)
    if restored_points is None:
        result = {
            "status": "error",
            "reason": "Singular matrix."
        }
    else:
        restore_error = calculate_restoration_error(arr_points, restored_points)
        result = {
            "status": "success",
            "original_points": arr_points,
            "transformed_points": transformed_points,
            "restored_points": restored_points,
            "restoration_error": restore_error
        }
    return result
