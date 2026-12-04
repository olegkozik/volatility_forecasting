import re
from pathlib import Path
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet, HuberRegressor
from sklearn.svm import LinearSVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from utils import utils


UPDATE_DATA = 0 # Enable it if you want to use the new data.
VALIDATION = 1 # 1: regular validation only; 0: skip.
TUNING = 1 # 1: parallel hyperparameter tuning; 0: normal workflow.
TEST = 1 # 1: run only explicitly configured test models/features; 0: skip.
WORKERS = 0 # 0 = all available CPU cores; otherwise maximum number of processes.
OVERWRITE_RESULTS = 0  # Recompute enabled stages and replace their outputs as they finish.

TEST_START = '2026-01-01'
TEST_END = '2026-11-01'

# You can select one or multiple intervals, symbols, estimators and models
# Candle intervals used to estimate realized volatility.
# Estimates from multiple intervals are averaged.
INTERVALS = ['5']  # ['1', '5', '15', '30']

# Feature sampling frequencies.
# Each resolution runs a complete, independent experiment:
# validation, tuning, and held-out test.
RESOLUTION_INTERVALS = ['60']  # ['5', '15', '30', '60']
SYMBOLS = ['BTC', 'ETH'] # ['BTC', 'ETH']
ESTIMATORS = [
    'Raw',
    'Parkinson',
    'GarmanKlass',
    'RogersSatchell',
    'YangZhang'
]

ALGORITHMS_VALIDATION = {
          'OLS': LinearRegression(),
          'LinearSVR': make_pipeline(utils.make_preprocessor(), LinearSVR(C=1.0, epsilon=0.1, max_iter=30000, tol=1e-3, random_state=42)),
          'HistGB': HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, random_state=42),
          'Huber': make_pipeline(utils.make_preprocessor(), HuberRegressor(max_iter=1000)),
          'ElNet': make_pipeline(utils.make_preprocessor(), ElasticNet(alpha=0.01, max_iter=5000)),
          }

# Every algorithm listed here is included in tuning for every symbol in SYMBOLS.
TUNING_GRIDS = {
'LinearSVR': {
        'linearsvr__C': [0.01, 0.03, 0.1],
        'linearsvr__epsilon': [
            # MAE
            0.025, 0.04, 0.05, 0.1,

            # Multicriteria / RMSE / Bias
            0.125, 0.135, 0.145, 0.15, 0.16,

            # QLIKE
            0.2, 0.25
        ],
    },
    'Huber': {
        'huberregressor__alpha': [0.001],
        'huberregressor__epsilon': [
            1.2, 1.5, 2.0, 2.5, 3.0, 4.0
        ],
    },

    'HistGB': {
        'max_iter': [50, 100],
        'max_leaf_nodes': [2, 3, 7],
        'min_samples_leaf': [500, 1000],
    },

    'ElNet': {
        'elasticnet__alpha': [0.001, 0.003, 0.005, 0.01],
        'elasticnet__l1_ratio': [0.1, 0.5, 0.75, 0.9, 1.0],
    },
}


# Algorithms enabled on Test. The saved Validation selection is used by default.
ALGORITHMS_TEST = {
    'BTC': ['LinearSVR', 'OLS', 'Huber'],
    'ETH': ['LinearSVR', 'OLS', 'Huber'],
}

# Empty uses the validation-selected OLS specification and its usual baseline.
# Otherwise run exactly these EXPERIMENTS from volatility/features.py on Test.
OLS_TEST_EXPERIMENTS = ['HAR', 'HAR-Calendar', 'HAD-Calendar']  # e.g. ['HAR-Calendar', 'HAD-Calendar']

# Percent gaps for MAE/RMSE and an additive percentage-point gap for |bias|.
TUNING_TOLERANCES = {'MAE': 2.5, 'RMSE': 1., 'Absolute Bias': .5}
TUNING_MODE = 'multicriteria'  # multicriteria, qlike, mae, rmse, manual
TUNING_MANUAL = {}  # estimator -> feature set -> complete ParameterGrid entry
RV_BINS_PP = [0, 20, 40, 60, 80, 100, 150]  # lower inclusive; last bin open-ended
RV_RATIO_BINS = [0, .4, .6, .8, 1., 1.2, 1.4, 1.6, 2., 2.5, 3.]  # final interval extends to infinity
RV_CHANGE_HOURS = 24  # signed change in percentage points per lookback
RV_CHANGE_BINS_PP = [-10., 0., 10.]
RV_HIGH_PP = 60.  # continuous time since first observed RV >= threshold
RV_DURATION_HOURS = [0, 1, 24, 72]

SKILL_BASE_FEATURES = 'HAR'
RV_CORRECTION = {
    'enabled': False,
    'apply_on_validation': True,
    'apply_on_test': True,
    'regime': 'RV1/RV30',
    'method': 'mean',
    'strength': 0.5,
    'min_samples': 100,
    'lookback_months': None,
}

ROOT = Path(__file__).resolve().parent
MARKET_DATA_ROOT = Path(__file__).resolve().parent / 'data' / 'market_data'
# Empty uses the original results. Choose a new ID when changing feature definitions.
EXPERIMENT_ID = '1.1'
TARGET_TRANSFORM = 'rv'  # rv, variance, log
if EXPERIMENT_ID and not re.fullmatch(r'[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*', EXPERIMENT_ID):
    raise ValueError('EXPERIMENT_ID may contain letters, digits, underscores, hyphens and internal dots')
EXPERIMENT_ROOT = ROOT / 'experiments' / EXPERIMENT_ID if EXPERIMENT_ID else ROOT
if EXPERIMENT_ROOT.resolve() != EXPERIMENT_ROOT:
    raise ValueError('Experiment output directory must not be a symlink')
EXPERIMENT_SUFFIX = f'_{EXPERIMENT_ID}' if EXPERIMENT_ID else ''
REPORT_SUFFIX = f'_results{EXPERIMENT_SUFFIX}'
