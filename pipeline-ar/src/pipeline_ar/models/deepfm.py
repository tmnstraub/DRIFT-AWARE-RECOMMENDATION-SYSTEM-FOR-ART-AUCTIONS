"""
Tensorflow implementation of DeepFM [1]

Reference:
[1] DeepFM: A Factorization-Machine based Neural Network for CTR Prediction,
    Huifeng Guo, Ruiming Tang, Yunming Yey, Zhenguo Li, Xiuqiang He.
"""

import logging
import math

import numpy as np
import tensorflow as tf
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from time import time

tf.compat.v1.disable_eager_execution()

logger = logging.getLogger(__name__)


class DeepFM(BaseEstimator, TransformerMixin):
    def __init__(self, feature_size, field_size,
                 embedding_size=8, dropout_fm=[1.0, 1.0],
                 deep_layers=[32, 32], dropout_deep=[0.5, 0.5, 0.5],
                 deep_layers_activation=tf.nn.relu,
                 epoch=10, batch_size=256,
                 learning_rate=0.001, optimizer_type="adam",
                 batch_norm=0, batch_norm_decay=0.995,
                 verbose=False, random_seed=2016,
                 use_fm=True, use_deep=True,
                 loss_type="logloss", eval_metric=roc_auc_score,
                 l2_reg=0.0, greater_is_better=True,
                 use_gpu_if_available=True,
                 diagnose_nans=False,
                 early_stopping_patience=5,
                 head_mode="concat"):
        assert (use_fm or use_deep)
        assert loss_type in ["logloss", "mse"], \
            "loss_type can be either 'logloss' for classification task or 'mse' for regression task"
        assert head_mode in ("concat", "additive"), \
            "head_mode must be 'concat' (legacy) or 'additive' (paper Eq. 1)"
        if head_mode == "additive" and not (use_fm and use_deep):
            raise ValueError("head_mode='additive' requires both use_fm and use_deep.")
        self.head_mode = head_mode

        self.feature_size = feature_size        # denote as M, size of the feature dictionary
        self.field_size = field_size            # denote as F, size of the feature fields
        self.embedding_size = embedding_size    # denote as K, size of the feature embedding

        self.dropout_fm = dropout_fm
        self.deep_layers = deep_layers
        self.dropout_deep = dropout_deep
        self.deep_layers_activation = deep_layers_activation
        self.use_fm = use_fm
        self.use_deep = use_deep
        self.l2_reg = l2_reg

        self.epoch = epoch
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.optimizer_type = optimizer_type

        self.batch_norm = batch_norm
        self.batch_norm_decay = batch_norm_decay

        self.verbose = verbose
        self.random_seed = random_seed
        # Per-instance RNG for shuffle determinism (independent of global np.random state).
        self._rng = np.random.RandomState(random_seed)
        self.loss_type = loss_type
        self.eval_metric = eval_metric
        self.greater_is_better = greater_is_better
        self.train_result, self.valid_result = [], []
        self.use_gpu_if_available = use_gpu_if_available
        self.diagnose_nans = diagnose_nans
        self._diagnostics_done = False
        self.early_stopping_patience = early_stopping_patience

        self._init_graph()


    def _init_graph(self):
        self.graph = tf.Graph()
        with self.graph.as_default():

            tf.compat.v1.set_random_seed(self.random_seed)
            # NumPy weight init in _initialize_weights() draws from self._rng (per-instance
            # RandomState), so we deliberately do NOT mutate the global np.random state here.

            self.feat_index = tf.compat.v1.placeholder(tf.int32, shape=[None, None],
                                                 name="feat_index")  # None * F
            self.feat_value = tf.compat.v1.placeholder(tf.float32, shape=[None, None],
                                                 name="feat_value")  # None * F
            self.label = tf.compat.v1.placeholder(tf.float32, shape=[None, 1], name="label")  # None * 1
            self.dropout_keep_fm = tf.compat.v1.placeholder(tf.float32, shape=[None], name="dropout_keep_fm")
            self.dropout_keep_deep = tf.compat.v1.placeholder(tf.float32, shape=[None], name="dropout_keep_deep")
            self.train_phase = tf.compat.v1.placeholder(tf.bool, name="train_phase")

            self.weights = self._initialize_weights()

            # model
            self.embeddings = tf.nn.embedding_lookup(self.weights["feature_embeddings"],
                                                             self.feat_index)  # None * F * K
            feat_value = tf.reshape(self.feat_value, shape=[-1, self.field_size, 1])
            self.embeddings = tf.multiply(self.embeddings, feat_value)

            # ---------- first order term ----------
            self.y_first_order = tf.nn.embedding_lookup(self.weights["feature_bias"], self.feat_index) # None * F * 1
            self.y_first_order = tf.reduce_sum(tf.multiply(self.y_first_order, feat_value), 2)  # None * F
            self.y_first_order = tf.compat.v1.nn.dropout(self.y_first_order, self.dropout_keep_fm[0]) # None * F

            # ---------- second order term ---------------
            # sum_square part
            self.summed_features_emb = tf.reduce_sum(self.embeddings, 1)  # None * K
            self.summed_features_emb_square = tf.square(self.summed_features_emb)  # None * K

            # square_sum part
            self.squared_features_emb = tf.square(self.embeddings)
            self.squared_sum_features_emb = tf.reduce_sum(self.squared_features_emb, 1)  # None * K

            # second order
            self.y_second_order = 0.5 * tf.subtract(self.summed_features_emb_square, self.squared_sum_features_emb)  # None * K
            self.y_second_order = tf.compat.v1.nn.dropout(self.y_second_order, self.dropout_keep_fm[1])  # None * K

            # ---------- Deep component ----------
            self.y_deep = tf.reshape(self.embeddings, shape=[-1, self.field_size * self.embedding_size]) # None * (F*K)
            self.y_deep = tf.compat.v1.nn.dropout(self.y_deep, self.dropout_keep_deep[0])
            for i in range(0, len(self.deep_layers)):
                self.y_deep = tf.add(tf.matmul(self.y_deep, self.weights["layer_%d" %i]), self.weights["bias_%d"%i]) # None * layer[i] * 1
                if self.batch_norm:
                    self.y_deep = self.batch_norm_layer(self.y_deep, train_phase=self.train_phase, scope_bn="bn_%d" %i) # None * layer[i] * 1
                self.y_deep = self.deep_layers_activation(self.y_deep)
                self.y_deep = tf.compat.v1.nn.dropout(self.y_deep, self.dropout_keep_deep[1+i]) # dropout at each Deep layer

            # ---------- DeepFM ----------
            if self.head_mode == "additive":
                # Paper Eq. 1: sigmoid(y_FM + y_DNN), weight-1 from FM terms.
                # NOTE: y_second_order already has the 0.5 factor baked in at line 123,
                # so the FM contribution here is sum_first + 0.5*(sum_square − square_sum).
                y_fm = tf.reduce_sum(self.y_first_order, axis=1, keepdims=True)
                y_fm += tf.reduce_sum(self.y_second_order, axis=1, keepdims=True)
                y_dnn = tf.add(
                    tf.matmul(self.y_deep, self.weights["dnn_projection"]),
                    self.weights["dnn_bias"],
                )
                self.logits = y_fm + y_dnn
            else:
                if self.use_fm and self.use_deep:
                    concat_input = tf.concat([self.y_first_order, self.y_second_order, self.y_deep], axis=1)
                elif self.use_fm:
                    concat_input = tf.concat([self.y_first_order, self.y_second_order], axis=1)
                elif self.use_deep:
                    concat_input = self.y_deep
                self.logits = tf.add(
                    tf.matmul(concat_input, self.weights["concat_projection"]),
                    self.weights["concat_bias"],
                )
            self.out = tf.nn.sigmoid(self.logits)

            # loss
            if self.loss_type == "logloss":
                # use logits form for numerical stability
                self.loss = tf.reduce_mean(
                    tf.nn.sigmoid_cross_entropy_with_logits(labels=self.label, logits=self.logits)
                )
            elif self.loss_type == "mse":
                self.loss = tf.nn.l2_loss(tf.subtract(self.label, self.out))
            # l2 regularization on weights
            if self.l2_reg > 0:
                head_weight_key = "dnn_projection" if self.head_mode == "additive" else "concat_projection"
                self.loss += self.l2_reg * tf.nn.l2_loss(self.weights[head_weight_key])
                if self.use_deep:
                    for i in range(len(self.deep_layers)):
                        self.loss += self.l2_reg * tf.nn.l2_loss(self.weights["layer_%d"%i])

            # optimizer
            optimizer = None
            if self.optimizer_type == "adam":
                optimizer = tf.compat.v1.train.AdamOptimizer(learning_rate=self.learning_rate, beta1=0.9, beta2=0.999,
                                                        epsilon=1e-8)
            elif self.optimizer_type == "adagrad":
                optimizer = tf.compat.v1.train.AdagradOptimizer(learning_rate=self.learning_rate,
                                                           initial_accumulator_value=1e-8)
            elif self.optimizer_type == "gd":
                optimizer = tf.compat.v1.train.GradientDescentOptimizer(learning_rate=self.learning_rate)
            elif self.optimizer_type == "momentum":
                optimizer = tf.compat.v1.train.MomentumOptimizer(learning_rate=self.learning_rate, momentum=0.95)
            else:
                raise ValueError("Unsupported optimizer_type: %s" % self.optimizer_type)

            # clip gradients to avoid exploding updates that lead to NaNs
            grads_and_vars = optimizer.compute_gradients(self.loss)
            grads, vars_ = zip(*[(g, v) for g, v in grads_and_vars if g is not None])
            clipped_grads, _ = tf.clip_by_global_norm(grads, 5.0)
            clipped_grads_and_vars = []
            clip_idx = 0
            for g, v in grads_and_vars:
                if g is None:
                    clipped_grads_and_vars.append((g, v))
                else:
                    clipped_grads_and_vars.append((clipped_grads[clip_idx], v))
                    clip_idx += 1

            update_ops = tf.compat.v1.get_collection(tf.compat.v1.GraphKeys.UPDATE_OPS)
            if update_ops:
                with tf.control_dependencies(update_ops):
                    self.optimizer = optimizer.apply_gradients(clipped_grads_and_vars)
            else:
                self.optimizer = optimizer.apply_gradients(clipped_grads_and_vars)

            # init
            self.saver = tf.compat.v1.train.Saver()
            init = tf.compat.v1.global_variables_initializer()
            self.sess = self._init_session()
            self.sess.run(init)

            # number of params
            total_parameters = 0
            for variable in self.weights.values():
                shape = variable.get_shape().as_list()
                variable_parameters = 1
                for dim in shape:
                    if dim is None:
                        continue
                    variable_parameters *= dim
                total_parameters += variable_parameters
            if self.verbose:
                logger.info("#DeepFM params: %d", total_parameters)
            else:
                logger.debug("#DeepFM params: %d", total_parameters)
            logger.info(
                "DeepFM graph initialized (feature_size=%d, field_size=%d, embedding_size=%d).",
                self.feature_size,
                self.field_size,
                self.embedding_size,
            )


    def _init_session(self):
        gpu_devices = tf.config.list_physical_devices("GPU")
        use_gpu = bool(gpu_devices) and self.use_gpu_if_available
        if use_gpu:
            config = tf.compat.v1.ConfigProto()
        else:
            config = tf.compat.v1.ConfigProto(device_count={"GPU": 0})
        config.gpu_options.allow_growth = True
        session = tf.compat.v1.Session(config=config)
        logger.info("DeepFM session initialized with %s resources.", "GPU" if use_gpu else "CPU")
        return session


    def _initialize_weights(self):
        weights = dict()

        # embeddings
        weights["feature_embeddings"] = tf.Variable(
            tf.random.normal([self.feature_size, self.embedding_size], 0.0, 0.01),
            name="feature_embeddings")  # feature_size * K
        weights["feature_bias"] = tf.Variable(
            tf.zeros([self.feature_size, 1]), name="feature_bias")  # feature_size * 1

        # deep layers
        num_layer = len(self.deep_layers)
        input_size = self.field_size * self.embedding_size
        glorot = np.sqrt(2.0 / (input_size + self.deep_layers[0]))
        weights["layer_0"] = tf.Variable(
            self._rng.normal(loc=0, scale=glorot, size=(input_size, self.deep_layers[0])), dtype=np.float32)
        weights["bias_0"] = tf.Variable(self._rng.normal(loc=0, scale=glorot, size=(1, self.deep_layers[0])),
                                                        dtype=np.float32)  # 1 * layers[0]
        for i in range(1, num_layer):
            glorot = np.sqrt(2.0 / (self.deep_layers[i-1] + self.deep_layers[i]))
            weights["layer_%d" % i] = tf.Variable(
                self._rng.normal(loc=0, scale=glorot, size=(self.deep_layers[i-1], self.deep_layers[i])),
                dtype=np.float32)  # layers[i-1] * layers[i]
            weights["bias_%d" % i] = tf.Variable(
                self._rng.normal(loc=0, scale=glorot, size=(1, self.deep_layers[i])),
                dtype=np.float32)  # 1 * layer[i]

        if self.head_mode == "additive":
            # Paper head: only the deep tower needs a learned projection to scalar;
            # FM contributes via weight-1 sums (no learned mixing weight).
            dnn_in = self.deep_layers[-1]
            glorot = np.sqrt(2.0 / (dnn_in + 1))
            weights["dnn_projection"] = tf.Variable(
                self._rng.normal(loc=0, scale=glorot, size=(dnn_in, 1)),
                dtype=np.float32)
            weights["dnn_bias"] = tf.Variable(tf.constant(0.01), dtype=np.float32)
        else:
            # Legacy concat head: learned linear over [1st_order, 2nd_order, deep_last].
            if self.use_fm and self.use_deep:
                input_size = self.field_size + self.embedding_size + self.deep_layers[-1]
            elif self.use_fm:
                input_size = self.field_size + self.embedding_size
            elif self.use_deep:
                input_size = self.deep_layers[-1]
            glorot = np.sqrt(2.0 / (input_size + 1))
            weights["concat_projection"] = tf.Variable(
                            self._rng.normal(loc=0, scale=glorot, size=(input_size, 1)),
                            dtype=np.float32)
            weights["concat_bias"] = tf.Variable(tf.constant(0.01), dtype=np.float32)

        return weights


    def batch_norm_layer(self, x, train_phase, scope_bn):
        input_shape = x.get_shape().as_list()
        if input_shape is None or not input_shape:
            raise ValueError("BatchNorm input shape must be defined.")
        param_dim = input_shape[-1]
        if param_dim is None:
            raise ValueError("BatchNorm requires known last-dimension size.")
        axes = list(range(len(input_shape) - 1))
        with tf.compat.v1.variable_scope(scope_bn, reuse=tf.compat.v1.AUTO_REUSE):
            beta = tf.compat.v1.get_variable(
                "beta", [param_dim], initializer=tf.zeros_initializer()
            )
            gamma = tf.compat.v1.get_variable(
                "gamma", [param_dim], initializer=tf.ones_initializer()
            )
            moving_mean = tf.compat.v1.get_variable(
                "moving_mean", [param_dim], initializer=tf.zeros_initializer(), trainable=False
            )
            moving_var = tf.compat.v1.get_variable(
                "moving_var", [param_dim], initializer=tf.ones_initializer(), trainable=False
            )
        batch_mean, batch_var = tf.nn.moments(x, axes=axes)
        decay = self.batch_norm_decay
        update_mean = tf.compat.v1.assign(
            moving_mean, moving_mean * decay + batch_mean * (1 - decay)
        )
        update_var = tf.compat.v1.assign(
            moving_var, moving_var * decay + batch_var * (1 - decay)
        )

        def train_batch_norm():
            with tf.control_dependencies([update_mean, update_var]):
                return tf.nn.batch_normalization(
                    x, batch_mean, batch_var, beta, gamma, 1e-3
                )

        def inference_batch_norm():
            return tf.nn.batch_normalization(
                x, moving_mean, moving_var, beta, gamma, 1e-3
            )

        return tf.cond(train_phase, train_batch_norm, inference_batch_norm)


    def get_batch(self, Xi, Xv, y, batch_size, index):
        start = index * batch_size
        end = (index+1) * batch_size
        end = end if end < len(y) else len(y)
        return Xi[start:end], Xv[start:end], y[start:end].reshape(-1, 1)


    # shuffle three arrays simultaneously
    def shuffle_in_unison_scary(self, a, b, c):
        perm = self._rng.permutation(len(c))
        a[:] = a[perm]
        b[:] = b[perm]
        c[:] = c[perm]


    def fit_on_batch(self, Xi, Xv, y):
        feed_dict = {self.feat_index: Xi,
                     self.feat_value: Xv,
                     self.label: y,
                     self.dropout_keep_fm: self.dropout_fm,
                     self.dropout_keep_deep: self.dropout_deep,
                     self.train_phase: True}
        loss, opt = self.sess.run((self.loss, self.optimizer), feed_dict=feed_dict)

        if self.diagnose_nans and (not np.isfinite(loss) or not self._diagnostics_done):
            batch_out = self.sess.run(self.out, feed_dict=feed_dict)
            out_arr = np.asarray(batch_out, dtype=float).reshape(-1)
            xi_arr = np.asarray(Xi)
            xv_arr = np.asarray(Xv, dtype=float)
            logger.error(
                "DeepFM diagnostic: loss=%s, out_nan=%d, out_inf=%d, out_min=%s, out_max=%s, "
                "xv_nan=%d, xv_inf=%d, xi_min=%s, xi_max=%s",
                loss,
                int(np.isnan(out_arr).any()),
                int(np.isinf(out_arr).any()),
                np.nanmin(out_arr) if out_arr.size else "n/a",
                np.nanmax(out_arr) if out_arr.size else "n/a",
                int(np.isnan(xv_arr).any()),
                int(np.isinf(xv_arr).any()),
                xi_arr.min() if xi_arr.size else "n/a",
                xi_arr.max() if xi_arr.size else "n/a",
            )
            self._diagnostics_done = True
        return loss


    def fit(self, Xi_train, Xv_train, y_train,
            Xi_valid=None, Xv_valid=None, y_valid=None,
            early_stopping=False, refit=False):
        """
        :param Xi_train: ndarray of feature indices, shape (N, F)
        :param Xv_train: ndarray of feature values, shape (N, F)
        :param y_train: ndarray of labels, shape (N,)
        :param Xi_valid: ndarray of feature indices for validation
        :param Xv_valid: ndarray of feature values for validation
        :param y_valid: ndarray of labels for validation
        :param early_stopping: perform early stopping or not
        :param refit: refit the model on the train+valid dataset or not
        :return: None
        """
        has_valid = Xv_valid is not None
        train_size = len(Xi_train)
        val_size = len(Xv_valid) if has_valid else 0
        logger.info(
            "DeepFM training started: epochs=%d, batch_size=%d, train_samples=%d, val_samples=%d.",
            self.epoch,
            self.batch_size,
            train_size,
            val_size,
        )
        if isinstance(self.verbose, bool):
            log_every = 1 if self.verbose else 0
        else:
            log_every = int(self.verbose) if self.verbose else 0

        best_val_score = -np.inf if self.greater_is_better else np.inf
        best_epoch = 0
        epochs_without_improvement = 0
        best_weights = None

        for epoch in range(self.epoch):
            t1 = time()
            self.shuffle_in_unison_scary(Xi_train, Xv_train, y_train)
            total_batch = math.ceil(len(y_train) / self.batch_size)
            for i in range(total_batch):
                Xi_batch, Xv_batch, y_batch = self.get_batch(Xi_train, Xv_train, y_train, self.batch_size, i)
                self.fit_on_batch(Xi_batch, Xv_batch, y_batch)

            # evaluate training and validation datasets
            train_result = self.evaluate(Xi_train, Xv_train, y_train)
            self.train_result.append(train_result)
            if has_valid:
                valid_result = self.evaluate(Xi_valid, Xv_valid, y_valid)
                self.valid_result.append(valid_result)
            epoch_time = time() - t1
            should_log = log_every and ((epoch + 1) % log_every == 0 or epoch == self.epoch - 1)
            if should_log:
                if has_valid:
                    logger.info(
                        "DeepFM epoch %d/%d: train=%.4f, val=%.4f (%.1f s)",
                        epoch + 1,
                        self.epoch,
                        train_result,
                        valid_result,
                        epoch_time,
                    )
                else:
                    logger.info(
                        "DeepFM epoch %d/%d: train=%.4f (%.1f s)",
                        epoch + 1,
                        self.epoch,
                        train_result,
                        epoch_time,
                    )

            # Patience-based early stopping
            if has_valid and early_stopping:
                improved = (
                    (self.greater_is_better and valid_result > best_val_score)
                    or (not self.greater_is_better and valid_result < best_val_score)
                )
                if improved:
                    best_val_score = valid_result
                    best_epoch = epoch
                    epochs_without_improvement = 0
                    best_weights = self.sess.run(
                        {name: var for name, var in self.weights.items()}
                    )
                else:
                    epochs_without_improvement += 1

                if epochs_without_improvement >= self.early_stopping_patience:
                    logger.info(
                        "DeepFM early stopping at epoch %d (patience=%d). "
                        "Best val=%.4f at epoch %d.",
                        epoch + 1,
                        self.early_stopping_patience,
                        best_val_score,
                        best_epoch + 1,
                    )
                    break

        # Restore best weights if early stopping was used and we saved them
        if best_weights is not None and early_stopping:
            for name, val in best_weights.items():
                self.sess.run(self.weights[name].assign(val))
            logger.info("Restored best weights from epoch %d.", best_epoch + 1)

        final_train_metric = self.train_result[-1] if self.train_result else float("nan")
        final_valid_metric = self.valid_result[-1] if self.valid_result else float("nan")
        logger.info(
            "DeepFM training completed after %d epochs. Final train=%.4f%s",
            len(self.train_result),
            final_train_metric,
            f", final_val={final_valid_metric:.4f}" if has_valid else "",
        )

        # fit a few more epoch on train+valid until result reaches the best_train_score
        if has_valid and refit:
            if self.greater_is_better:
                best_valid_score = max(self.valid_result)
            else:
                best_valid_score = min(self.valid_result)
            best_epoch_refit = self.valid_result.index(best_valid_score)
            best_train_score = self.train_result[best_epoch_refit]
            Xi_train = np.concatenate([Xi_train, Xi_valid])
            Xv_train = np.concatenate([Xv_train, Xv_valid])
            y_train = np.concatenate([y_train, y_valid])
            for epoch in range(100):
                self.shuffle_in_unison_scary(Xi_train, Xv_train, y_train)
                total_batch = math.ceil(len(y_train) / self.batch_size)
                for i in range(total_batch):
                    Xi_batch, Xv_batch, y_batch = self.get_batch(Xi_train, Xv_train, y_train,
                                                                self.batch_size, i)
                    self.fit_on_batch(Xi_batch, Xv_batch, y_batch)
                # check
                train_result = self.evaluate(Xi_train, Xv_train, y_train)
                if abs(train_result - best_train_score) < 0.001 or \
                    (self.greater_is_better and train_result > best_train_score) or \
                    ((not self.greater_is_better) and train_result < best_train_score):
                    break


    def predict(self, Xi, Xv):
        """
        :param Xi: ndarray of feature indices, shape (N, F)
        :param Xv: ndarray of feature values, shape (N, F)
        :return: predicted probability of each sample
        """
        return self._predict_tensor(Xi, Xv, self.out)

    def predict_logits(self, Xi, Xv):
        """Return raw logits (pre-sigmoid) for each sample."""
        return self._predict_tensor(Xi, Xv, self.logits)

    def _predict_tensor(self, Xi, Xv, tensor):
        if len(Xi) == 0:
            return np.array([], dtype=np.float32)
        dummy_y = np.ones(len(Xi), dtype=np.float32)
        batch_index = 0
        Xi_batch, Xv_batch, y_batch = self.get_batch(Xi, Xv, dummy_y, self.batch_size, batch_index)
        y_pred = None
        while len(Xi_batch) > 0:
            num_batch = len(y_batch)
            feed_dict = {self.feat_index: Xi_batch,
                         self.feat_value: Xv_batch,
                         self.label: y_batch,
                         self.dropout_keep_fm: [1.0] * len(self.dropout_fm),
                         self.dropout_keep_deep: [1.0] * len(self.dropout_deep),
                         self.train_phase: False}
            batch_out = self.sess.run(tensor, feed_dict=feed_dict)

            if batch_index == 0:
                y_pred = np.reshape(batch_out, (num_batch,))
            else:
                y_pred = np.concatenate((y_pred, np.reshape(batch_out, (num_batch,))))

            batch_index += 1
            Xi_batch, Xv_batch, y_batch = self.get_batch(Xi, Xv, dummy_y, self.batch_size, batch_index)

        return y_pred


    def evaluate(self, Xi, Xv, y):
        """
        :param Xi: ndarray of feature indices, shape (N, F)
        :param Xv: ndarray of feature values, shape (N, F)
        :param y: ndarray of labels, shape (N,)
        :return: metric of the evaluation
        """
        y_pred = self.predict(Xi, Xv)
        return self.eval_metric(y, y_pred)
