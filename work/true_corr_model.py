import numpy as np
import pandas as pd
import torch
import torch.distributions as dist


class ROISizesModel:
    """A model of the distribution of the true sizes of a group of ROIs drawn
    in a group of subjects by a group of raters.

    This class implements a hierarchical linear mixed effects model and
    uses maximum likelihood optimization to obtain an estimate of the
    covariance matrix and mean size of the population of all subjects based
    on a the drawings of a set of raters.

    Attributes
    ----------
    input_dataframe : pandas.DataFrame
        The dataframe that was passed to the model's constructor unaltered.
    suffix : str
        The suffix of columns from the ``input_dataframe`` that should be used
        as size measurements. The model assumes that columns will be named
        either ``'ROI_percent'`` or ``'ROI_mm2'`` (or similar) where the
        ``ROI`` is replaced with the ROI's name.
    dtype : torch.dtype
        The PyTorch ``dtype`` being used by the model.
    lr : float
        The learning rate of the model.
    max_iter : int
        The maximum number of LBFGS iterations.
    history_size : int
        The size of the LBFGS history.
    meas_dataframe : pandas.DataFrame
        The dataframe of measurements that has been reorganized by the model
        from the ``input_dataframe``.
    meas_size : torch.Tensor
        The ``S x RHK`` matrix of measured sizes extracted from the
        ``input_dataframe``. Note that the ``S`` dimension of this matrix may
        be less than the true number of subjects because subjects with any
        NaN values in any rater's ROI sizes are excluded.
    param_bias : torch.Tensor
        The bias parameter of the model. The model's bias parameter is
        represented as an ``R x K`` matrix where ``R`` is the number of raters
        and ``K`` is the number of ROIs in the dataset. The sum of the rows of
        the bias matrix is always a length ``K`` zero vector.
    param_mean : torch.Tensor
        A ``HK`` length vector of mean ROI sizes for the distribution of true 
        ROI sizes across subjects.
    param_fullmean : torch.Tensor
        A ``RHK`` length vector of mean ROI sizes for the distribution of true
        measured sizes from the raters.
    param_cov : torch.Tensor
        The covariance matrix parameter of the model. The model's true-size 
        covariance matrix is a ``HK x HK`` (where ``K`` is the number of ROIs
        in the dataset and ``H`` is the number of hemispheres) representation
        of the true covariance of the sizes of the ROIs with respect to each
        other. Note that this matrix is for the distribution of true ROIs in
        the world, not the representation of the dataset or a particular
        rater. The ``param_cov`` matrix is always positive definite.
    param_fullcov : torch.Tensor
        The full ``RHK x RHK`` covariance matrix parameter of the model. Where
        the ``param_cov`` is the ``HK x HK`` covariance matrix of the true ROI
        sizes of a subject, the ``param_fullcov`` is the covariance matrix of
        the sizes of the ROIs as annotated by our raters.
    param_rater_roi_logvar : torch.Tensor
        An ``R x HK`` matrix of the log of the variance of each rater's error
        distribution on each of the ``HK`` ROIs.
    pred_size : torch.tensor
        The true size of each subject's ROIs, as predicted by the model.
        The ``pred_size`` matrix has a shape of ``(S, HK)`` where ``S`` is the
        number of rows in the ``meas_size`` matrix, ``H`` is the number of
        hemispheres, and ``K`` is the number of ROIs.
    pred_dataframe : pandas.DataFrame
        A dataframe of the model's predictions.
    full_dataframe : pandas.DataFrame
        A copy of the ``meas_dataframe`` field with additional columns
        detailing the model's predictions.
    """
    _idcols = ('rater','sid','hemisphere')
    def __init__(self, df,
                 suffix='_percent',
                 dtype=torch.float32,
                 lr=0.01,
                 max_iter=2000,
                 history_size=100,
                 minvar=0.025,
                 fit=True):
        # Record the basic class parameters:
        self.input_dataframe = df
        self.suffix = suffix
        self.dtype = dtype
        self.lr = lr
        self.max_iter = max_iter
        self.minvar = torch.tensor(minvar)
        self.history_size = history_size
        # Organize the dataframe, params, and indices:
        idcols = list(type(self)._idcols)
        datacols = [
            k for k in df.columns
            if k.endswith(suffix) and not k.startswith('cortex')]
        df = df[idcols + datacols]
        suflen = len(suffix)
        df = df.rename(columns={c: c[:-suflen] for c in datacols})
        datacols = [c[:-suflen] for c in datacols]
        ii = np.all(np.isfinite(df[datacols].values), axis=1)
        df = df.iloc[ii, :]
        df = df.melt(
            id_vars=idcols,
            var_name='roi',
            value_name='size')
        self.meas_dataframe = df
        # Make indices of the dataframe's elements:
        idcols.append('roi')
        idcs = df[idcols].values
        sizes = torch.tensor(df['size'].values, dtype=dtype)
        nrows = len(sizes)
        (rtrs, sids, hems, rois) = idcs.T
        self.measvec_size = sizes
        uniqrtrs = np.unique(rtrs)
        uniqsids = np.unique(sids)
        uniqhems = np.unique(hems)
        uniqrois = np.unique(rois)
        nrtrs = len(uniqrtrs)
        nsids = len(uniqsids)
        nhems = len(uniqhems)
        nrois = len(uniqrois)
        self.counts = {'raters': nrtrs, 'sids': nsids, 'hems': nhems, 'rois': nrois}
        self.uniques = {
            'raters': uniqrtrs, 'sids': uniqsids,
            'hems': uniqhems, 'rois': uniqrois}
        self.rtr_index = np.zeros(nrows, dtype=int)
        self.sid_index = np.zeros(nrows, dtype=int)
        self.hem_index = np.zeros(nrows, dtype=int)
        self.roi_index = np.zeros(nrows, dtype=int)
        for (ii, rtr) in enumerate(uniqrtrs):
            self.rtr_index[rtrs == rtr] = ii
        for (ii, sid) in enumerate(uniqsids):
            self.sid_index[sids == sid] = ii
        for (ii, hem) in enumerate(uniqhems):
            self.hem_index[hems == hem] = ii
        for (ii, roi) in enumerate(uniqrois):
            self.roi_index[rois == roi] = ii
        # Process the minvar arg into a useful matrix:
        if minvar is None:
            self.minvar_diag = 0
        else:
            self.minvar_diag = torch.diag(
                torch.tensor([minvar]*nhems*nrois, dtype=dtype))
        # We need to organize our measured size data; for this, we'll need an
        # roi x hem x rater index:
        self._hemroi_index = self.roi_index + nrois*self.hem_index
        self._rtrhemroi_index = (
            + nrois*nhems * self.rtr_index
            + nrois * self.hem_index
            + self.roi_index)
        self.meas_size = torch.full(
            (nsids, nrtrs*nhems*nrois),
            torch.nan,
            dtype=dtype)
        self.meas_size[self.sid_index, self._rtrhemroi_index] = sizes
        # In the fitting, we'll exclude rows with NaNs:
        self._meas_okrows = ~torch.any(torch.isnan(self.meas_size), dim=1)
        # Set up the parameters for the model; first, the mean size and
        # covariance matrix for each ROI (\Sigma_\mathcal{Z} in the text
        # above).
        self.param_mean = torch.zeros(
            nhems * nrois,
            dtype=dtype)
        self._param_precov_logdiag = torch.ones(
            nhems*nrois,
            dtype=dtype,
            requires_grad=True)
        nels = nhems*nrois
        self._param_precov_offdiag = torch.zeros(
            nels*(nels - 1) // 2,
            dtype=dtype,
            requires_grad=True)
        self._cov_triu = tuple(torch.triu_indices(nels, nels, offset=1))
        self._cov_tril = tuple(torch.tril_indices(nels, nels, offset=-1))
        # The bias, which each rater has for each rater and roi:
        # nraters x nrois
        self._param_bias = torch.zeros(
            (nrtrs - 1, nrois),
            dtype=dtype,
            requires_grad=True)
        # The log of the variance (tau above), which we also have for each rater and roi:
        self.param_rater_roi_logvar = torch.zeros(
            (nrtrs, nrois),
            dtype=dtype)
        for (ii,roi) in enumerate(uniqrois):
            szs = sizes[rois == roi]
            mu = torch.mean(szs)
            self.param_mean[ii::nrois] = mu
            self.param_rater_roi_logvar[:,ii::nrois] = torch.log(torch.var(szs))
        self.param_mean.requires_grad_(True)
        self.param_rater_roi_logvar.requires_grad_(True)
        # Our final set of parameters (the real ones, not the derived but more
        # informative ones):
        self.params = {
            'bias': self._param_bias,
            'logvar': self.param_rater_roi_logvar,
            'mean': self.param_mean,
            'logcovdiag': self._param_precov_logdiag,
            'covoffdiag': self._param_precov_offdiag}
        # If requested, run the fit; otherwise, just return!
        self.hasfit = False
        if fit:
            self.fit()
    def fit(self, lr=None, max_iter=None, history_size=None):
        """Fit the model to the data that was initially given.

        This function is typically run automatically by the constructor, but
        if the ``fit=False`` parameter is given to the constructor, then
        this function must be run prior to using and of the model's
        predictions.
        """
        # Parameters (default to the ones given in the constructor):
        lr = self.lr if lr is None else lr
        max_iter = self.max_iter if max_iter is None else max_iter
        history_size = self.history_size if history_size is None else history_size
        self.lr = lr
        self.max_iter = max_iter
        self.history_size = history_size
        # Set up the optimizer:
        optim = torch.optim.LBFGS(
            self.params.values(),
            lr=lr,
            max_iter=max_iter,
            line_search_fn='strong_wolfe',
            history_size=history_size)
        # Since the max iterations is given in the LBFGS optimizer, we don't have
        # a loop here, just a closure and a step:
        meas_mtx = self.meas_size[self._meas_okrows, :]
        def closure():
            optim.zero_grad()
            d = dist.MultivariateNormal(
                loc=self.param_fullmean,
                covariance_matrix=self.param_fullcov)
            loss = -torch.sum(d.log_prob(meas_mtx))
            loss.backward()
            return loss
        optim.step(closure)
        self.hasfit = True
        return optim
    @property
    def param_bias(self):
        last = -self._param_bias.sum(dim=0, keepdim=True)
        return torch.cat((self._param_bias, last), dim=0)
    @property
    def param_fullmean(self):
        bias = self.param_bias
        nrtrs = bias.shape[0]
        nhems = self.counts['hems']
        bias = torch.flatten(torch.hstack([bias]*nhems))
        return torch.cat([self.param_mean]*nrtrs) + bias
    @property
    def param_fullcov(self):
        rtr_roi_var = torch.exp(self.param_rater_roi_logvar)
        nrtrs = rtr_roi_var.shape[0]
        nhems = self.counts['hems']
        rtr_roi_var = torch.flatten(torch.hstack([rtr_roi_var]*nhems))
        cov = torch.tile(self.param_cov, (nrtrs, nrtrs))
        return cov + torch.diag(rtr_roi_var)
    @property
    def param_cov(self):
        M = torch.diag(torch.exp(self._param_precov_logdiag))
        M[self._cov_tril] = self._param_precov_offdiag
        M = M @ M.T + self.minvar_diag
        return M
    @property
    def _paramvec_logvar(self):
        return self.param_rater_roi_logvar[self.rtr_index, self.roi_index]
    @property
    def _paramvec_bias(self):
        return self.param_bias[self.rtr_index, self.roi_index]
    @property
    def pred_size(self):
        if not self.hasfit:
            raise ValueError(
                "pred_size requested of model that has not been fit")
        sigma = self.param_cov
        eye = torch.eye(sigma.shape[0], dtype=sigma.dtype)
        # Precision of the population distribution.
        sigma_prec = torch.linalg.solve(sigma, eye)
        # Measurement precisions.
        nhems = self.counts['hems']
        dprec = []
        for r in range(len(self.param_bias)):
            logvar = torch.cat([self.param_rater_roi_logvar[r]]*nhems)
            dprec.append(torch.diag(torch.exp(-logvar)))
        # Posterior covariance, shared by all subjects.
        precision = sigma_prec
        for d in dprec:
            precision = precision + d
        post_cov = torch.linalg.solve(precision, eye)
        # Posterior mean for each subject.
        post_mean = []
        for (ii, z) in enumerate(self.meas_size):
            h = sigma_prec @ self.param_mean
            for (r, d) in enumerate(dprec):
                lo = r * len(self.param_mean)
                hi = (r + 1) * len(self.param_mean)
                b = self.param_bias[r]
                b = torch.cat([b]*nhems)
                h = h + d @ (z[lo:hi] - b)
            post_mean.append(post_cov @ h)
        return torch.stack(post_mean)
    @property
    def _predvec_size(self):
        return self.pred_size[self.sid_index, self._hemroi_index]
    @property
    def _predvec_meassize(self):
        return self._predvec_size + self._paramvec_bias
    def _df_index(self):
        idcols = list(type(self)._idcols)
        idcols.append('roi')
        idcs = self.meas_dataframe[idcols].values.T
        return dict(zip(idcols, idcs))
    @property
    def full_dataframe(self):
        return pd.DataFrame(
            dict(
                self._df_index(),
                meassize=self.measvec_size.detach().numpy(),
                truesize=self._predvec_size.detach().numpy(),
                predsize=self._predvec_meassize.detach().numpy(),
                bias=self._paramvec_bias.detach().numpy(),
                std=np.sqrt(np.exp(self._paramvec_logvar.detach().numpy()))))
    @property
    def pred_dataframe(self):
        return pd.DataFrame(
            dict(
                self._df_index(),
                size=self._predvec_meassize.detach().numpy()))
