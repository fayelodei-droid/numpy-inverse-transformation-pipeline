import unittest
import numpy as np
from inverse_pipeline import (validate_inputs, transform_points, restore_points,
                              calculate_restoration_error, run_pipeline)

class TestInversePipeline(unittest.TestCase):
    def setUp(self):
        self.A = np.array([[2, 1], [0, 3]])
        self.P = np.array([[1, 1], [3, 1], [3, 3], [1, 3]])
        self.Q = np.array([[3, 3], [7, 3], [9, 9], [5, 9]])

    def test_validation_dtype(self):
        a, p = validate_inputs(self.A.tolist(), self.P.tolist())
        self.assertEqual(a.dtype, np.dtype(float))
        self.assertEqual(p.dtype, np.dtype(float))

    def test_matrix_dimensions(self):
        for a in ([1, 2], [[1, 2, 3], [4, 5, 6]]):
            with self.subTest(a=a), self.assertRaisesRegex(ValueError, r'^Matrix must be two-dimensional and square\.$'):
                validate_inputs(a, self.P)

    def test_points_dimensions(self):
        with self.assertRaisesRegex(ValueError, r'^Points must be two-dimensional\.$'):
            validate_inputs(self.A, [1, 2])

    def test_empty_inputs(self):
        for a, p in [(self.A, np.empty((0, 2))), (np.empty((0, 0)), self.P)]:
            with self.assertRaisesRegex(ValueError, r'^Inputs must not be empty\.$'):
                validate_inputs(a, p)

    def test_incompatible_dimensions(self):
        with self.assertRaisesRegex(ValueError, r'^Incompatible dimensions\.$'):
            validate_inputs(self.A, [[1, 2, 3]])

    def test_nonfinite_matrix(self):
        for value in (np.nan, np.inf, -np.inf):
            a = self.A.astype(float); a[0, 0] = value
            with self.assertRaisesRegex(ValueError, r'^Inputs must contain finite values\.$'):
                validate_inputs(a, self.P)

    def test_nonfinite_points(self):
        for value in (np.nan, np.inf, -np.inf):
            p = self.P.astype(float); p[0, 0] = value
            with self.assertRaisesRegex(ValueError, r'^Inputs must contain finite values\.$'):
                validate_inputs(self.A, p)

    def test_transform(self):
        np.testing.assert_allclose(transform_points(self.A, self.P), self.Q)

    def test_restore(self):
        np.testing.assert_allclose(restore_points(self.A, self.Q), self.P)

    def test_singular_restore(self):
        self.assertIsNone(restore_points(np.array([[2, 4], [1, 2]]), self.Q))

    def test_error_metrics(self):
        r = calculate_restoration_error(np.array([[1, 2], [3, 4]]), np.array([[1.1, 2], [2.9, 4.2]]))
        np.testing.assert_allclose(r['absolute_error'], [[.1, 0], [.1, .2]])
        self.assertAlmostEqual(r['mae'], .1)
        self.assertAlmostEqual(r['max_error'], .2)
        self.assertFalse(r['verified'])

    def test_success_pipeline(self):
        r = run_pipeline(self.A, self.P)
        self.assertEqual(r['status'], 'success')
        np.testing.assert_allclose(r['original_points'], self.P)
        np.testing.assert_allclose(r['transformed_points'], self.Q)
        np.testing.assert_allclose(r['restored_points'], self.P)
        self.assertTrue(r['restoration_error']['verified'])
        self.assertAlmostEqual(r['restoration_error']['mae'], 0)
        self.assertAlmostEqual(r['restoration_error']['max_error'], 0)

    def test_singular_pipeline(self):
        self.assertEqual(run_pipeline([[2, 4], [1, 2]], self.P), {'status': 'error', 'reason': 'Singular matrix.'})

    def test_3d_pipeline(self):
        a = [[2, 1, 0], [0, 3, 1], [0, 0, 4]]
        p = [[1, 2, 3], [-2, 0, 1]]
        r = run_pipeline(a, p)
        np.testing.assert_allclose(r['transformed_points'], [[4, 9, 12], [-4, 1, 4]])
        np.testing.assert_allclose(r['restored_points'], p, atol=1e-12)
        self.assertTrue(r['restoration_error']['verified'])

    def test_no_mutation(self):
        a = self.A.copy(); p = self.P.copy()
        run_pipeline(a, p)
        np.testing.assert_array_equal(a, self.A)
        np.testing.assert_array_equal(p, self.P)

    def test_validation_propagates(self):
        with self.assertRaises(ValueError):
            run_pipeline(self.A, [1, 2])

if __name__ == '__main__':
    unittest.main(verbosity=2)
