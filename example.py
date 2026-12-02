import numpy as np
from inverse_pipeline import run_pipeline


if __name__ == "__main__":
    matrix = np.array([[2, 1], [0, 3]])
    points = np.array([[1, 1], [3, 1], [3, 3], [1, 3]])
    result = run_pipeline(matrix, points)
    for key, value in result.items():
        print(f"{key}:\n{value}")
