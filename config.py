from pathlib import Path
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet, HuberRegressor
from sklearn.svm import LinearSVR, SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from utils import utils


ROOT = Path(__file__).resolve().parent
LIVE = 0 # It makes a forecast once an hour and adds the result after 24 hours.
UPDATE_DATA = 0 # Enable it if you want to use the new data.
VALIDATION = 0 # 1: regular validation only; 0: skip.
TUNING = 0 # 1: parallel hyperparameter tuning; 0: normal workflow.
TEST = 1 # 1: run only explicitly configured test models/features; 0: skip.

TEST_START = '2026-01-01'
TEST_END = '2026-11-01'

# You can select one or multiple intervals, symbols, estimators and models
INTERVALS = ['5'] # ['1', '5', '15', '30']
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
          'Huber': make_pipeline(utils.make_preprocessor(), HuberRegressor(max_iter=1000)),
          'ElNet': make_pipeline(utils.make_preprocessor(), ElasticNet(alpha=0.01, max_iter=5000)),
          'LinearSVR': make_pipeline(utils.make_preprocessor(), LinearSVR(C=1.0, epsilon=0.1, max_iter=30000, tol=1e-3, random_state=42)),
          'HistGB': HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, random_state=42),
          'Tree': DecisionTreeRegressor(max_depth=5, min_samples_leaf=20, random_state=42),
          'Forest': RandomForestRegressor(n_estimators=100, max_depth=5, min_samples_leaf=20, max_features=0.8, n_jobs=-1, random_state=42),
          }

# Every algorithm listed here is included in tuning for every symbol in SYMBOLS.
TUNING_GRIDS = {
    'LinearSVR': {'linearsvr__C': [0.01, 0.1, 1], 'linearsvr__epsilon': [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.6, 1.0]},
    'HistGB': {'max_iter': [100, 200, 300], 'max_leaf_nodes': [7, 15, 31], 'learning_rate': [0.05, 0.1], },
    'ElNet': {'elasticnet__alpha': [0.0001, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 1.0], 'elasticnet__l1_ratio': [0.1, 0.3, 0.4, 0.5, 0.6, 1.0]},
    'Huber': {'huberregressor__alpha': [0.0001, 0.001], 'huberregressor__epsilon': [1.1, 1.35, 1.75, 2.0, 2.5, 3.0, 4.0, 10.0, 20]},
}

# тут надо сделать словарь с настройками для каждого символа
ALGORITHMS_TEST = {'BTC': {
                  'OLS': LinearRegression(),
                  'Huber': make_pipeline(utils.make_preprocessor(), HuberRegressor(alpha=0.001, epsilon=2.5, max_iter=1000)),
                  'ElNet': make_pipeline(utils.make_preprocessor(), ElasticNet(alpha=0.01, l1_ratio=0.4, max_iter=5000)),
                  'LinearSVR': make_pipeline(utils.make_preprocessor(), LinearSVR(C=0.01, epsilon=0.2, max_iter=30000, tol=1e-3, random_state=42)),
                  'HistGB': HistGradientBoostingRegressor(learning_rate=0.05, max_iter=100, max_leaf_nodes=7, random_state=42),
                               },
                 'ETH': {
                 'OLS': LinearRegression(),
                 'Huber': make_pipeline(utils.make_preprocessor(), HuberRegressor(alpha=0.001, epsilon=2.0, max_iter=1000)),
                 'ElNet': make_pipeline(utils.make_preprocessor(), ElasticNet(alpha=0.05, l1_ratio=0.1, max_iter=5000)),
                 'LinearSVR': make_pipeline(utils.make_preprocessor(), LinearSVR(C=0.01, epsilon=0.25, max_iter=30000, tol=1e-3, random_state=42)),
                 'HistGB': HistGradientBoostingRegressor(learning_rate=0.05, max_iter=100, max_leaf_nodes=7, random_state=42),
                      },
}

WORKERS = 0 # 0 = all available CPU cores; otherwise maximum number of processes.
ENSEMBLES = 0  # 1: run ensemble experiments using models from ALGORITHMS_TEST; 0: skip.
ENSEMBLES_FEATURES = {
    'BTC': {
        'OLS': 'HAR',
        'Huber': 'HAR-X',
        'ElNet': 'HAR-X',
        'LinearSVR': 'HAR-X-All',
        'HistGB': 'HAR-X',
            },
    'ETH': {
        'OLS': 'HAR',
        'Huber': 'HAR',
        'ElNet': 'HAR-X-All',
        'LinearSVR': 'HAR-X-All',
        'HistGB': 'HAR-X-All',
}
}
