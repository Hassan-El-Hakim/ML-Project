"""Run: python test_regression_data_preparation.py (uses H2.csv if available)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import regression_data_preparation as prep


def synthetic_data():
    rng = np.random.default_rng(42)
    n = 160
    data = {c: rng.integers(0, 10, n) for c in prep.NUMERICAL_FEATURES}
    data.update({c: rng.choice(['A', 'B', 'C'], n) for c in prep.CATEGORICAL_FEATURES})
    data.update({c: rng.integers(0, 2, n) for c in prep.BINARY_FEATURES})
    data.update(ArrivalDateYear=np.full(n, 2016), ArrivalDateMonth=rng.choice(['January', 'February'], n), ArrivalDateDayOfMonth=rng.integers(1, 25, n), ArrivalDateWeekNumber=rng.integers(1, 9, n), Adults=rng.integers(1, 4, n), LeadTime=rng.integers(0, 300, n), ADR=rng.uniform(0, 300, n), ReservationStatusDate=np.full(n, '2016-01-01'))
    df = pd.DataFrame(data)
    return pd.concat([df, df.iloc[:40], df.iloc[:20]], ignore_index=True)


class PreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temp.name) / 'H2.csv'
        synthetic_data().to_csv(cls.path, index=False)

    @classmethod
    def tearDownClass(cls):
        prep.clear_data_cache()
        cls.temp.cleanup()

    def test_weighted_outliers(self):
        base = pd.DataFrame({'ADR': [0., 10., 20., 1000.]})
        weights = np.array([4, 3, 8, 1])
        expanded = base.iloc[np.repeat(np.arange(len(base)), weights)].reset_index(drop=True)
        for strategy in ['iqr', 'percentile', 'zscore', 'manual']:
            with self.subTest(strategy=strategy):
                options = dict(outlier_strategy=strategy, manual_limits={'ADR': (0, 30)})
                actual, w = prep.handle_outliers(base, weights, **options)
                expected, _ = prep.handle_outliers(expanded, np.ones(len(expanded)), **options)
                assert_frame_equal(actual.iloc[np.repeat(np.arange(len(actual)), w.astype(int))].reset_index(drop=True), expected)

    def test_weighted_target_and_group_isolation(self):
        # Each predictor group has a unique category; held-out groups must use the fold prior.
        train = pd.DataFrame({'category': ['A', 'A', 'B', 'B'], 'ADR': [10., 10., 100., 100.]})
        new = pd.DataFrame({'category': ['A', 'B', 'unseen'], 'ADR': [999., 999., 999.]})
        weights = np.array([2., 3., 1., 1.])
        tr, va, te, enc = prep.encode_categorical_features(train, new, new, default_encoding='target', sample_weights=weights, target_cv=2, target_smoothing=0)
        np.testing.assert_allclose(tr['category'], [100, 100, 10, 10])
        np.testing.assert_allclose(va['category'], [10, 100, 250/7])
        np.testing.assert_allclose(te['category'], va['category'])
        self.assertAlmostEqual(enc['category']['prior'], 250/7)

    def test_weighted_binning_and_robust_scaling(self):
        df = pd.DataFrame({'LeadTime': [0, 10, 50, 100, 300], 'ADR': [1., 2., 3., 4., 5.]})
        weights = np.array([4, 2, 8, 3, 5])
        expanded = df.iloc[np.repeat(np.arange(len(df)), weights)].reset_index(drop=True)
        a, _, _, _ = prep.transform_numerical_features(df, df, df, lead_time_strategy='binning', lead_time_bins=3, sample_weights=weights)
        b, _, _, _ = prep.transform_numerical_features(expanded, df, df, lead_time_strategy='binning', lead_time_bins=3)
        np.testing.assert_allclose(np.repeat(a['LeadTime'], weights), b['LeadTime'])
        _, va, _, _, _ = prep.scale_numerical_features(df, df, df, scaling_strategy='robust', sample_weights=weights)
        _, vb, _, _, _ = prep.scale_numerical_features(expanded, df, df, scaling_strategy='robust')
        assert_frame_equal(va, vb)

    def test_cache_and_inference(self):
        prep.clear_data_cache()
        raw = prep.load_data(self.path)
        _, validation, test = prep.split_data(raw)
        configurations = [
            {},
            {'duplicate_strategy': 'drop', 'default_encoding': 'target'},
            {'duplicate_strategy': 'weighted', 'default_encoding': 'target', 'target_transform': 'log', 'outlier_strategy': 'clip', 'outlier_columns': ('LeadTime',), 'lead_time_strategy': 'binning', 'scaling_strategy': 'robust'},
            {'duplicate_strategy': 'weighted', 'default_encoding': 'frequency', 'outlier_strategy': 'iqr'},
            {'default_encoding': 'native', 'scaling_strategy': 'none'},
            {'keep_company': True, 'history_strategy': 'with_history', 'previous_bookings_strategy': 'binary', 'encoding_options': {'Country': 'ordinal', 'Agent': 'count', 'Company': 'target'}, 'lead_time_strategy': 'log'},
        ]
        for config in configurations:
            with self.subTest(config=config):
                result = prep.prepare_data(data_path=self.path, **config)
                self.assertEqual(len(result['X_train']), len(result['sample_weights']))
                for label, raw_split in [('validation', validation), ('test', test)]:
                    actual = prep.transform_new_data(raw_split.drop(columns='ADR'), result)
                    assert_frame_equal(actual, result['X_' + label], check_dtype=False)
                    np.testing.assert_array_equal(raw_split['ADR'], result['y_' + label])
                np.testing.assert_allclose(prep.inverse_transform_target(result['y_train'], result['target_transform']), result['y_train_original'])
        self.assertGreaterEqual(prep._cached_split.cache_info().hits, len(configurations)-1)
        cached = prep.prepare_data(data_path=self.path)
        cached['X_train'].iloc[0, 0] = -999
        fresh = prep.prepare_data(data_path=self.path, use_cache=False)
        assert_frame_equal(prep.prepare_data(data_path=self.path)['X_train'], fresh['X_train'])

    @unittest.skipUnless(prep.DATA_PATH.is_file(), 'H2.csv not available; synthetic tests still run')
    def test_real_dataset(self):
        _, validation, test = prep.split_data(prep.load_data())
        for strategy in ['keep', 'drop', 'weighted']:
            with self.subTest(strategy=strategy):
                result = prep.prepare_data(duplicate_strategy=strategy, default_encoding='target', outlier_strategy='clip', outlier_columns=('LeadTime',), scaling_strategy='robust', lead_time_strategy='binning', target_transform='log')
                assert_frame_equal(prep.transform_new_data(validation.drop(columns='ADR'), result), result['X_validation'], check_dtype=False)
                np.testing.assert_array_equal(result['y_test'], test['ADR'])
                print(f'\nReal dataset {strategy}: {result["prepared_shapes"]}, weights={result["sample_weights"].sum():.0f}')


if __name__ == '__main__':
    unittest.main(verbosity=2)
