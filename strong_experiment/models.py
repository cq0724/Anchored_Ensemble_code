"""Official estimator adapters; preprocessing learns from training rows only."""
import copy
import random

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import QuantileTransformer


class Encoder:
    def fit(self, x):
        self.cats = x.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
        self.nums = [c for c in x if c not in self.cats and x[c].nunique(dropna=True) > 1]
        self.medians = x[self.nums].median().fillna(0)
        self.maps = {c: {str(v): i+1 for i, v in enumerate(x[c].fillna('__MISSING__').astype(str).unique())} for c in self.cats}
        return self

    def arrays(self, x):
        num = x[self.nums].fillna(self.medians).to_numpy(dtype=np.float32)
        cat = np.column_stack([x[c].fillna('__MISSING__').astype(str).map(self.maps[c]).fillna(0).to_numpy(dtype=np.int64) for c in self.cats]) if self.cats else np.empty((len(x), 0), dtype=np.int64)
        return num, cat

    def frame(self, x, family):
        num, cat = self.arrays(x)
        out = pd.DataFrame(num, columns=self.nums)
        for i, c in enumerate(self.cats):
            if family == 'catboost':
                out[c] = cat[:, i].astype(str)
            else:
                out[c] = pd.Categorical(cat[:, i], categories=range(len(self.maps[c])+1))
        return out


def parameter_list(family, count, seed):
    """Declared search spaces; not a claim to reproduce a paper's exact tuning."""
    rng = np.random.default_rng(seed)
    defaults = {
        'baf_lgbm': dict(n_estimators=1000, learning_rate=.05, max_depth=10, num_leaves=31,
                         boosting_type='gbdt', min_child_samples=40, max_bin=255, enable_bundle=True),
        'lightgbm': dict(learning_rate=.05, num_leaves=31, max_depth=-1, min_child_samples=40, reg_lambda=1., colsample_bytree=1.),
        'xgboost': dict(learning_rate=.05, max_depth=6, min_child_weight=5., reg_lambda=1., subsample=1., colsample_bytree=1.),
        'catboost': dict(learning_rate=.05, depth=6, l2_leaf_reg=3., random_strength=1.),
        'tabm': dict(learning_rate=.002, weight_decay=.0003, n_blocks=3, d_block=512, dropout=.1, k=32, embedding=16),
    }
    output = [defaults[family]]
    for _ in range(1, count):
        if family == 'baf_lgbm':
            # Search bounds from the cloned NeurIPS 2022 BAF author's YAML.
            # Training/evaluation split and early stopping are temporal adaptations.
            p = dict(n_estimators=int(np.exp(rng.uniform(np.log(20), np.log(10000)))),
                     max_depth=int(rng.integers(3, 31)), learning_rate=float(np.exp(rng.uniform(np.log(.02), np.log(.1)))),
                     num_leaves=int(np.exp(rng.uniform(np.log(10), np.log(100)))),
                     boosting_type=str(rng.choice(['gbdt', 'goss'])),
                     min_child_samples=int(np.exp(rng.uniform(np.log(5), np.log(200)))),
                     max_bin=int(rng.integers(100, 501)), enable_bundle=bool(rng.integers(0, 2)))
        elif family == 'lightgbm':
            p = dict(learning_rate=float(np.exp(rng.uniform(np.log(.02), np.log(.12)))), num_leaves=int(rng.choice([15, 31, 63, 127, 255])), max_depth=int(rng.choice([-1, 5, 8, 12])), min_child_samples=int(rng.choice([20, 50, 100, 200])), reg_lambda=float(10**rng.uniform(-2, 2)), colsample_bytree=float(rng.choice([.7, .9, 1.])))
        elif family == 'xgboost':
            p = dict(learning_rate=float(np.exp(rng.uniform(np.log(.02), np.log(.12)))), max_depth=int(rng.choice([3, 5, 7, 9])), min_child_weight=float(rng.choice([1, 5, 20, 50])), reg_lambda=float(10**rng.uniform(-2, 2)), subsample=float(rng.choice([.7, .9, 1.])), colsample_bytree=float(rng.choice([.7, .9, 1.])))
        elif family == 'catboost':
            p = dict(learning_rate=float(np.exp(rng.uniform(np.log(.02), np.log(.12)))), depth=int(rng.choice([4, 6, 8, 10])), l2_leaf_reg=float(10**rng.uniform(-1, 2)), random_strength=float(rng.choice([0., .5, 1., 2.])))
        else:
            p = dict(learning_rate=float(10**rng.uniform(-3.5, -2.5)), weight_decay=float(10**rng.uniform(-5, -2)), n_blocks=int(rng.choice([2, 3])), d_block=int(rng.choice([256, 512])), dropout=float(rng.choice([0., .1, .2])), k=32, embedding=int(rng.choice([8, 16])))
        output.append(p)
    return output


class NativeTree:
    def __init__(self, family, parameters, seed, max_trees, jobs, patience):
        self.family, self.parameters = family, parameters
        self.seed, self.max_trees, self.jobs, self.patience = seed, max_trees, jobs, patience

    def fit(self, x, y, xv, yv):
        self.encoder = Encoder().fit(x)
        train, val = self.encoder.frame(x, self.family), self.encoder.frame(xv, self.family)
        if self.family in ['lightgbm', 'baf_lgbm']:
            import lightgbm as lgb
            parameters = dict(self.parameters)
            trees = parameters.pop('n_estimators', self.max_trees)
            self.model = lgb.LGBMClassifier(n_estimators=trees, random_state=self.seed, n_jobs=self.jobs, metric='average_precision',
                                          verbosity=-1, deterministic=True, force_col_wise=True, **parameters)
            self.model.fit(train, y, eval_set=[(val, yv)], eval_metric='average_precision',
                           callbacks=[lgb.early_stopping(self.patience, first_metric_only=True, verbose=False)])
            self.best_iteration = int(self.model.best_iteration_)
        elif self.family == 'xgboost':
            from xgboost import XGBClassifier
            self.model = XGBClassifier(n_estimators=self.max_trees, random_state=self.seed, n_jobs=self.jobs,
                                       tree_method='hist', enable_categorical=True, eval_metric='aucpr',
                                       early_stopping_rounds=self.patience, **self.parameters)
            self.model.fit(train, y, eval_set=[(val, yv)], verbose=False)
            self.best_iteration = int(self.model.best_iteration)+1
        else:
            from catboost import CatBoostClassifier
            self.model = CatBoostClassifier(iterations=self.max_trees, random_seed=self.seed, thread_count=self.jobs,
                                            loss_function='Logloss', eval_metric='PRAUC', verbose=False,
                                            allow_writing_files=False, **self.parameters)
            self.model.fit(train, y, cat_features=self.encoder.cats, eval_set=(val, yv),
                           early_stopping_rounds=self.patience, verbose=False)
            self.best_iteration = int(self.model.get_best_iteration())+1
        return self

    def predict(self, x):
        # Deliberately do not wrap legacy third-party estimators in sklearn Pipeline.
        return self.model.predict_proba(self.encoder.frame(x, self.family))[:, 1]


class OfficialTabM:
    """Official tabm.TabM + official piecewise embeddings, with binary training adapter.

    Loss is averaged over independently trained members; inference averages
    member probabilities, as required by the authors (not averaged logits).
    """
    def __init__(self, parameters, seed, max_epochs, patience, jobs, device='auto'):
        self.parameters, self.seed, self.max_epochs = parameters, seed, max_epochs
        self.patience, self.jobs, self.device_setting = patience, jobs, device

    def fit(self, x, y, xv, yv):
        import torch
        import torch.nn.functional as F
        from tabm import TabM
        from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins
        torch.set_num_threads(self.jobs)
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu') if self.device_setting == 'auto' else self.device_setting
        self.encoder = Encoder().fit(x)
        xn, xc = self.encoder.arrays(x)
        vn, vc = self.encoder.arrays(xv)
        self.quantiles = QuantileTransformer(n_quantiles=min(1000, len(x)), output_distribution='normal', random_state=self.seed)
        xn = self.quantiles.fit_transform(xn).astype(np.float32)
        vn = self.quantiles.transform(vn).astype(np.float32)
        par = dict(self.parameters)
        lr, wd, embedding = par.pop('learning_rate'), par.pop('weight_decay'), par.pop('embedding')
        bins = compute_bins(torch.from_numpy(xn), n_bins=min(48, len(xn)-1))
        numerical_embeddings = PiecewiseLinearEmbeddings(bins, embedding, activation=False, version='B')
        self.model = TabM.make(n_num_features=xn.shape[1], cat_cardinalities=[len(self.encoder.maps[c])+1 for c in self.encoder.cats],
                               d_out=1, num_embeddings=numerical_embeddings, **par).to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        batch_size = 1024
        tx, tc, ty = torch.from_numpy(xn), torch.from_numpy(xc), torch.as_tensor(np.asarray(y), dtype=torch.float32)
        best, state, misses = -np.inf, None, 0
        self.best_iteration = 0
        for epoch in range(self.max_epochs):
            self.model.train()
            order = torch.randperm(len(tx))
            for index in order.split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                output = self.model(tx[index].to(self.device), tc[index].to(self.device) if tc.shape[1] else None).squeeze(-1)
                target = ty[index].to(self.device)[:, None].expand_as(output)
                loss = F.binary_cross_entropy_with_logits(output, target)
                loss.backward()
                optimizer.step()
            prob = self._predict_arrays(vn, vc)
            score = average_precision_score(yv, prob)
            if score > best+1e-6:
                best, misses, self.best_iteration = score, 0, epoch+1
                state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
            else:
                misses += 1
            if misses >= self.patience:
                break
        if state is None:
            raise RuntimeError('TabM training produced no valid validation score.')
        self.model.load_state_dict(state)
        return self

    def _predict_arrays(self, xn, xc):
        import torch
        self.model.eval()
        predictions = []
        with torch.inference_mode():
            for start in range(0, len(xn), 4096):
                out = self.model(torch.as_tensor(xn[start:start+4096], device=self.device),
                                 torch.as_tensor(xc[start:start+4096], device=self.device) if xc.shape[1] else None)
                predictions.append(out.squeeze(-1).sigmoid().mean(dim=1).cpu().numpy())
        return np.concatenate(predictions)

    def predict(self, x):
        xn, xc = self.encoder.arrays(x)
        return self._predict_arrays(self.quantiles.transform(xn).astype(np.float32), xc)
