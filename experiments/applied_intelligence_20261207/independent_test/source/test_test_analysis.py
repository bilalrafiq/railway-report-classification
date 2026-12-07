"""Synthetic tests of frozen component analysis; no actual clothing test rows."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('_unit_test_component_analysis', HERE / 'test_analysis.py')
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def manual_metrics(truth, predicted):
    matrix = [[0, 0], [0, 0]]
    for y, z in zip(truth, predicted):
        matrix[y][z] += 1
    f1 = []
    for k in (0, 1):
        denominator = sum(matrix[k]) + sum(matrix[j][k] for j in (0, 1))
        f1.append(2 * matrix[k][k] / denominator if denominator else 0.0)
    return sum(f1) / 2


def synthetic_complete_predictions():
    count, groups = analysis.TEST_ROWS, analysis.TEST_COMPONENTS
    identities = [(str(i), hashlib.sha256(('synthetic_group_' + str(i % groups)).encode()).hexdigest())
                  for i in range(count)]
    truth = np.asarray([0] * 615 + [1] * 2781, dtype=np.int64)
    predictions = {}
    for key in analysis.PREDICTOR_KEYS:
        if key == 'baseline/majority':
            predicted = np.ones(count, dtype=np.int64)
        elif key == 'baseline/structured_logistic':
            predicted = np.ones(count, dtype=np.int64)
            predicted[:23] = 0
        else:
            seed_string, mode = key.split('/')
            seed = int(seed_string.split('_')[1])
            variant = (seed - 65) * 6 + analysis.MODES.index(mode)
            predicted = truth.copy()
            # Deliberately varied seed confusion matrices demonstrate that
            # averaging seed F1 is different from pooling repeated cases.
            if mode == 'gated' and seed == 65:
                predicted[:] = 1
            elif mode == 'gated' and seed == 66:
                predicted[:] = 0
            else:
                flip = np.arange(count) % (11 + variant) == (variant % (11 + variant))
                predicted[flip] = 1 - predicted[flip]
        probability = np.full((count, 2), .15, dtype=np.float64)
        probability[np.arange(count), predicted] = .85
        predictions[key] = {'identities': list(identities), 'truth': truth.tolist(),
                            'predicted': predicted.tolist(), 'probabilities': probability.tolist()}
    return predictions


class ComponentMathTests(unittest.TestCase):
    def test_weighted_component_counts_equal_brute_force_whole_row_duplication(self):
        group_truth = [[0, 1], [0], [1, 1, 0]]
        group_prediction = [[[0, 1], [1], [1, 0, 0]], [[1, 1], [0], [1, 1, 1]]]
        counts = np.zeros((2, 3, 2, 2), dtype=np.int64)
        for model in range(2):
            for group in range(3):
                for y, z in zip(group_truth[group], group_prediction[model][group]):
                    counts[model, group, y, z] += 1
        weights = np.asarray([[2, 0, 1], [0, 1, 2], [3, 0, 0]], dtype=np.int64)
        observed = analysis.weighted_component_macro_f1(counts, weights)
        for replicate, multiplicities in enumerate(weights):
            for model in range(2):
                truth, predicted = [], []
                for group, repeat in enumerate(multiplicities):
                    truth.extend(group_truth[group] * int(repeat))
                    predicted.extend(group_prediction[model][group] * int(repeat))
                self.assertAlmostEqual(observed[replicate, model], manual_metrics(truth, predicted), places=15)
        # Group sizes are unequal: whole-group resampling can change row count.
        self.assertNotEqual(sum(len(x) * w for x, w in zip(group_truth, weights[0])),
                            sum(len(x) * w for x, w in zip(group_truth, weights[2])))

    def test_fixed_two_class_policy_retains_empty_class_resamples(self):
        counts = np.asarray([[[[0, 0], [0, 5]], [[3, 0], [0, 0]]]], dtype=np.int64)
        weights = np.asarray([[2, 0], [0, 2], [1, 1]], dtype=np.int64)
        self.assertTrue(np.array_equal(analysis.weighted_component_macro_f1(counts, weights)[:, 0], [.5, .5, 1.]))
        scores, receipt = analysis.bootstrap_component_metrics(counts, replicates=137, seed=23, chunk_size=7)
        self.assertEqual(scores.shape, (137, 1))
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(receipt['replicates_dropped'], 0)

    def test_paired_identical_predictors_have_exact_zero_difference(self):
        one = np.asarray([[[2, 1], [0, 4]], [[1, 2], [3, 1]], [[0, 1], [1, 2]]], dtype=np.int64)
        counts = np.stack([one, one, one])
        scores, unused = analysis.bootstrap_component_metrics(counts, replicates=113, seed=9, chunk_size=11)
        self.assertTrue(np.array_equal(scores[:, 0], scores[:, 1]))
        self.assertTrue(np.array_equal(np.quantile(scores[:, 0] - scores[:, 1], [.005, .995], method='linear'), [0., 0.]))

    def test_chunk_size_does_not_change_draw_stream_or_scores(self):
        counts = np.asarray([[[[2, 1], [0, 4]], [[1, 2], [3, 1]], [[0, 1], [1, 2]]],
                             [[[1, 2], [1, 3]], [[3, 0], [1, 3]], [[0, 1], [2, 1]]]], dtype=np.int64)
        reference, ref = analysis.bootstrap_component_metrics(counts, replicates=317, seed=20261207, chunk_size=1)
        for chunk_size in (7, 256, 512):
            observed, got = analysis.bootstrap_component_metrics(counts, replicates=317, seed=20261207, chunk_size=chunk_size)
            self.assertTrue(np.array_equal(reference, observed))
            self.assertEqual(ref['component_draws_sha256_little_endian_int64'], got['component_draws_sha256_little_endian_int64'])

    def test_invalid_counts_weights_and_bootstrap_choices_stop(self):
        counts = np.zeros((2, 3, 2, 2), dtype=np.int64)
        for bad in (counts.astype(float), counts[:, :, :1], -np.ones_like(counts)):
            with self.assertRaises(ValueError):
                analysis.bootstrap_component_metrics(bad, replicates=2)
        for kwargs in ({'replicates': 0}, {'seed': -1}, {'chunk_size': 513}, {'replicates': True}):
            with self.assertRaises(ValueError):
                analysis.bootstrap_component_metrics(counts, **kwargs)
        with self.assertRaises(ValueError):
            analysis.weighted_component_macro_f1(counts, np.ones((1, 2), dtype=np.int64))


class CompleteComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictions = synthetic_complete_predictions()
        # Exercise the real frozen 20,000-replicate production entry point once.
        cls.result = analysis.analyze(cls.predictions)

    def test_production_plan_is_fixed_and_complete(self):
        result = self.result
        self.assertEqual(result['predictors_complete'], 32)
        self.assertEqual(result['test_records'], 3396)
        self.assertEqual(result['test_components'], 176)
        self.assertEqual(set(result['conditions']), set(analysis.MODES))
        self.assertEqual(set(result['primary_contrasts']), set(analysis.CONTRAST_KEYS))
        self.assertEqual(result['bootstrap']['replicates'], 20000)
        self.assertEqual(result['bootstrap']['seed'], 20261207)
        self.assertEqual(result['bootstrap']['percentile_quantiles'], [.005, .995])
        self.assertEqual(result['bootstrap']['nominal_contrast_interval_confidence'], .99)
        self.assertEqual(result['bootstrap']['nominal_familywise_confidence'], .95)
        self.assertEqual(result['bootstrap']['replicates_dropped'], 0)
        with self.assertRaises(TypeError):
            analysis.analyze(self.predictions, replicates=10)
        json.dumps(result, allow_nan=False)

    def test_five_seed_mean_and_sd_use_separate_scores_not_pooled_cases(self):
        result = self.result
        seed_scores = [manual_metrics(self.predictions['seed_{}/gated'.format(seed)]['truth'],
                                     self.predictions['seed_{}/gated'.format(seed)]['predicted']) for seed in analysis.SEEDS]
        self.assertEqual(result['conditions']['gated']['values'], seed_scores)
        self.assertAlmostEqual(result['conditions']['gated']['mean'], statistics.mean(seed_scores), places=15)
        self.assertAlmostEqual(result['conditions']['gated']['sample_standard_deviation'], statistics.stdev(seed_scores), places=15)
        pooled_truth, pooled_prediction = [], []
        for seed in analysis.SEEDS:
            parsed = self.predictions['seed_{}/gated'.format(seed)]
            pooled_truth.extend(parsed['truth']); pooled_prediction.extend(parsed['predicted'])
        self.assertGreater(abs(manual_metrics(pooled_truth, pooled_prediction) - statistics.mean(seed_scores)), .01)
        self.assertNotIn('sample_standard_deviation', result['baselines']['majority'])

    def test_all_five_contrasts_match_paired_seed_point_differences(self):
        for other in analysis.CONTRAST_MODES:
            row = self.result['primary_contrasts']['gated_minus_' + other]
            expected = [a - b for a, b in zip(self.result['conditions']['gated']['values'],
                                             self.result['conditions'][other]['values'])]
            self.assertEqual(row['paired_seed_differences'], expected)
            self.assertEqual(row['mean_difference'], statistics.mean(expected))
            interval = row['bootstrap_interval_nominal_99']
            self.assertTrue(np.isfinite([interval['lower'], interval['upper']]).all())
            self.assertLessEqual(interval['lower'], interval['upper'])

    def test_row_order_permutation_preserves_counts_and_identity_hashes(self):
        original_counts, original_meta = analysis.component_confusions(self.predictions)
        permuted = copy.deepcopy(self.predictions)
        # Different predictor-specific permutations must align by example ID.
        for j, record in enumerate(permuted.values()):
            order = np.roll(np.arange(3396)[::-1], j).tolist()
            for field in ('identities', 'truth', 'predicted', 'probabilities'):
                record[field] = [record[field][i] for i in order]
        permuted_counts, permuted_meta = analysis.component_confusions(permuted)
        self.assertTrue(np.array_equal(original_counts, permuted_counts))
        self.assertEqual(original_meta, permuted_meta)

    def test_missing_or_unplanned_predictor_is_rejected_before_analysis(self):
        missing = dict(self.predictions)
        del missing['seed_69/ungated']
        with self.assertRaisesRegex(ValueError, 'All thirty'):
            analysis.component_confusions(missing)
        extra = dict(self.predictions, alternate_model=self.predictions['seed_65/text'])
        with self.assertRaisesRegex(ValueError, 'All thirty'):
            analysis.component_confusions(extra)

    def test_changed_group_labels_or_duplicate_example_is_rejected(self):
        for field in ('group', 'label', 'duplicate'):
            changed = copy.deepcopy(self.predictions)
            record = changed['seed_66/text']
            if field == 'group':
                record['identities'][0] = (record['identities'][0][0], record['identities'][1][1])
            elif field == 'label':
                record['truth'][0], record['truth'][1000] = record['truth'][1000], record['truth'][0]
            else:
                record['identities'][0] = record['identities'][1]
            with self.assertRaises(ValueError):
                analysis.component_confusions(changed)

    def test_nonfinite_probability_argmax_and_wrong_support_are_rejected(self):
        for case in ('nan', 'argmax', 'support'):
            changed = copy.deepcopy(self.predictions)
            record = changed['seed_65/text']
            if case == 'nan':
                record['probabilities'][0] = [float('nan'), 1.]
            elif case == 'argmax':
                record['predicted'][0] = 1 - record['predicted'][0]
            else:
                record['truth'][0] = 1
            with self.assertRaises(ValueError):
                analysis.component_confusions(changed)


if __name__ == '__main__':
    unittest.main(verbosity=2)
