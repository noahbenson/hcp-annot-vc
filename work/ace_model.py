import numpy as np
import pandas as pd
import torch
import torch.distributions as dist

from true_corr_model import ROISizesModel


def sum_hemispheres(df, suffix='_percent'):
    """Adds the left and right hemisphere sizes of each ROI (lh + rh).

    Returns one row per rater and subject, with hemisphere set to 'both'.
    If either hemisphere is missing, the sum is NaN.
    """
    cols = [k for k in df.columns
            if k.endswith(suffix) and not k.startswith('cortex')]
    df = df.groupby(['rater', 'sid'])[cols].sum(min_count=2).reset_index()
    df['hemisphere'] = 'both'
    return df


def make_bootstraps(mz_pairs, dz_pairs, n=1000, seed=0):
    """Makes `n` bootstraps from the `mz_pairs` and `dz_pairs` data and
    returns them as a list of tuples of `(chosen_mz_pairs, chosen_dz_pairs)`.

    Twin pairs (not single subjects) are drawn with replacement.
    Draws in which there are fewer than 2 of either twin type are excluded.
    """
    rng = np.random.default_rng(seed)
    mz_pairs = np.asarray(mz_pairs)
    dz_pairs = np.asarray(dz_pairs)
    mz_lbl = np.zeros(mz_pairs.shape[0], dtype=bool)
    dz_lbl = np.ones(dz_pairs.shape[0], dtype=bool)
    twins = np.vstack([mz_pairs, dz_pairs])
    ntwins = len(twins)
    lbls = np.concatenate([mz_lbl, dz_lbl])
    ii = np.arange(ntwins)
    results = []
    while len(results) < n:
        # Choose a selection
        sel = rng.choice(ii, ntwins, replace=True)
        dzii = lbls[sel]  # dz labels are 1, so this is implicitly a mask
        tot = np.sum(dzii)
        # Skip anything where the mz or dz count is less than 2.
        if tot < 2 or tot > ntwins - 2:
            continue
        mzii = ~dzii
        results.append( (twins[sel[mzii]], twins[sel[dzii]]) )
    return results


class ROISizesACEModel(ROISizesModel):
    """A hierarchical ACE model that fits and uses the covariance matrix of
    twin ROI sizes across raters.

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
    sum_hemis : bool
        If True, the model was fit on lh + rh sizes (one hemisphere,
        'both'); if False, on each hemisphere separately.
    mz_pairs_used, dz_pairs_used : numpy.ndarray
        The twin pairs (subject IDs) with complete data that the fit used.
    n_mz, n_dz : int
        The number of MZ and DZ twin pairs used in the fit.
    min_nnl, max_grad, n_iter : float, float, int
        The final loss (negative log-likelihood), the largest absolute
        gradient at the end of the fit, and the number of LBFGS iterations.
    """
    _idcols = ('rater','sid','hemisphere')
    def __init__(self, df,
                 mz_pairs, dz_pairs,
                 suffix='_percent',
                 dtype=torch.float32,
                 lr=0.01,
                 max_iter=2000,
                 history_size=100,
                 minvar=0.025,
                 sum_hemis=False,
                 fit=True):
        # If sum_hemis is True, fit the model on lh + rh sizes instead of on
        # each hemisphere separately:
        self.sum_hemis = sum_hemis
        if sum_hemis:
            df = sum_hemispheres(df, suffix=suffix)
        # Run the parent class setup:
        super().__init__(
            df,
            suffix=suffix,
            dtype=dtype,
            lr=lr,
            max_iter=max_iter,
            history_size=history_size,
            minvar=minvar,
            fit=False)
        # We need to redeclare a few things; the superclass creates these parameters:
        # {'bias': self._param_bias,
        #  'logvar': self.param_rater_roi_logvar,
        #  'mean': self.param_mean,
        #  'logcovdiag': self._param_precov_logdiag,
        #  'covoffdiag': self._param_precov_offdiag}
        # We need some of these, but not logcovdiag or covoffdiag because we construct
        # these parameters from A, C, and E.
        del self.params['logcovdiag']
        del self.params['covoffdiag']
        # Some metadata:
        (nrtrs, nsids, nhems, nrois) = [
            self.counts[k] for k in ('raters', 'sids', 'hems', 'rois')]
        nrows_ace = nrois * nhems * 2  # these use `*2` due to tue twin pair
        ncols_full = nrois * nhems * nrtrs * 2
        self.sid_key = {sid: ii for (ii,sid) in enumerate(self.uniques['sids'])}
        # Drop twin pairs in which a subject has no data at all:
        mz_pairs = np.array([u for u in mz_pairs if all(s in self.sid_key for s in u)])
        dz_pairs = np.array([u for u in dz_pairs if all(s in self.sid_key for s in u)])
        nmz = mz_pairs.shape[0]
        ndz = dz_pairs.shape[0]
        self.mz_pairs = mz_pairs
        self.dz_pairs = dz_pairs
        mz_pairs = np.array([[self.sid_key[sid] for sid in u] for u in mz_pairs])
        dz_pairs = np.array([[self.sid_key[sid] for sid in u] for u in dz_pairs])
        # Make the A, C, E lower triangular parameter matrices:
        nels = nrois * nhems
        self._ace_shape = (nels, nels)
        self._ace_tril = tuple(torch.tril_indices(nels, nels, offset=0))
        nels = self._ace_tril[0].shape[0]
        chol = torch.linalg.cholesky(torch.cov(self.meas_size[self._meas_okrows].T)) / 3
        noise = 0  #0.1 * torch.mean(chol)
        self._param_trilA = chol[self._ace_tril] + noise*torch.randn(nels, dtype=dtype)
        self._param_trilC = chol[self._ace_tril] + noise*torch.randn(nels, dtype=dtype)
        self._param_trilE = chol[self._ace_tril] + noise*torch.randn(nels, dtype=dtype)
        #A = torch.randn(nels, dtype=dtype)
        #C = torch.randn(nels, dtype=dtype)
        #E = torch.randn(nels, dtype=dtype)
        #covscale = torch.sqrt(torch.mean(torch.cov(self.meas_size[self._meas_okrows])**2))
        #self._param_trilA = A * covscale / torch.sqrt(torch.mean((A)**4))
        #self._param_trilC = C * covscale / torch.sqrt(torch.mean((C)**4))
        #self._param_trilE = E * covscale / torch.sqrt(torch.mean((E)**4))
        self._param_trilA.requires_grad_(True)
        self._param_trilC.requires_grad_(True)
        self._param_trilE.requires_grad_(True)
        self.params['trilA'] = self._param_trilA
        self.params['trilC'] = self._param_trilC
        self.params['trilE'] = self._param_trilE
        # We want to randomize the start position
        # We now need MZ and DZ size matrices, separated for the twin types.
        self.mz_size = torch.zeros((nmz, ncols_full), dtype=dtype)
        self.dz_size = torch.zeros((ndz, ncols_full), dtype=dtype)
        ncols_half = ncols_full // 2
        for (ii,(a,b)) in enumerate(mz_pairs):
            self.mz_size[ii, :ncols_half] = self.meas_size[a, :]
            self.mz_size[ii, ncols_half:] = self.meas_size[b, :]
        for (ii,(a,b)) in enumerate(dz_pairs):
            self.dz_size[ii, :ncols_half] = self.meas_size[a, :]
            self.dz_size[ii, ncols_half:] = self.meas_size[b, :]
        self._mz_okrows = ~torch.any(torch.isnan(self.mz_size), dim=1)
        self._dz_okrows = ~torch.any(torch.isnan(self.dz_size), dim=1)
        # The twin pairs (subject IDs) that have complete data and are used:
        self.mz_pairs_used = self.mz_pairs[self._mz_okrows.numpy()]
        self.dz_pairs_used = self.dz_pairs[self._dz_okrows.numpy()]
        self.n_mz = len(self.mz_pairs_used)
        self.n_dz = len(self.dz_pairs_used)
        # Now we run the fit!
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
        mz_meas_mtx = self.mz_size[self._mz_okrows, :]
        dz_meas_mtx = self.dz_size[self._dz_okrows, :]
        def closure():
            optim.zero_grad()
            mz_dist = dist.MultivariateNormal(
                loc=self.param_fullmean,
                covariance_matrix=self.param_mzfullcov)
            dz_dist = dist.MultivariateNormal(
                loc=self.param_fullmean,
                covariance_matrix=self.param_dzfullcov)
            loss = -(torch.sum(mz_dist.log_prob(mz_meas_mtx)) + torch.sum(dz_dist.log_prob(dz_meas_mtx)))
            loss.backward()
            return loss
        optim.step(closure)
        self.hasfit = True
        self.min_nnl = float(closure().detach().item())
        # The closure() call above also computed the gradients at the final
        # point. For a converged fit, the gradients should be close to 0.
        self.max_grad = max(float(p.grad.abs().max()) for p in self.params.values())
        self.n_iter = optim.state[optim.param_groups[0]['params'][0]]['n_iter']
        return optim
    def ace_dataframe(self):
        """Returns one row per hemisphere and ROI with the fraction of the
        true-size variance due to A, C, and E (h2, c2, e2), and the model's
        twin correlations of true sizes: r_mz = (A + C) / V and
        r_dz = (A/2 + C) / V, where V = A + C + E.
        """
        A = torch.diagonal(self.param_covA).detach().numpy()
        C = torch.diagonal(self.param_covC).detach().numpy()
        E = torch.diagonal(self.param_covE).detach().numpy()
        V = A + C + E
        # The parameters are ordered by hemisphere first, then ROI:
        hems = np.repeat(self.uniques['hems'], self.counts['rois'])
        rois = np.tile(self.uniques['rois'], self.counts['hems'])
        return pd.DataFrame({
            'hemisphere': hems, 'roi': rois,
            'h2': A / V, 'c2': C / V, 'e2': E / V,
            'r_mz': (A + C) / V, 'r_dz': (A/2 + C) / V,
            'n_mz': self.n_mz, 'n_dz': self.n_dz})
    # Note that param_bias is inherited.
    @property
    def param_fullmean(self):
        bias = self.param_bias
        nrtrs = bias.shape[0]
        nhems = self.counts['hems']
        bias = torch.flatten(torch.hstack([bias]*nhems))
        mean0 = torch.cat([self.param_mean]*nrtrs) + bias
        return torch.cat([mean0, mean0])
    @property
    def param_mzfullcov(self):
        rtr_roi_var = torch.exp(self.param_rater_roi_logvar)
        nrtrs = self.counts['raters']
        nhems = self.counts['hems']
        rtr_roi_var = torch.flatten(torch.hstack([rtr_roi_var]*nhems))
        diacov = torch.tile(self.param_cov, (nrtrs, nrtrs)) + torch.diag(rtr_roi_var)
        offcov = torch.tile(self.param_mzcov, (nrtrs, nrtrs))
        topcov = torch.cat([diacov, offcov], dim=1)
        botcov = torch.cat([offcov, diacov], dim=1)
        return torch.cat([topcov, botcov], dim=0)
    @property
    def param_dzfullcov(self):
        rtr_roi_var = torch.exp(self.param_rater_roi_logvar)
        nrtrs = self.counts['raters']
        nhems = self.counts['hems']
        rtr_roi_var = torch.flatten(torch.hstack([rtr_roi_var]*nhems))
        diacov = torch.tile(self.param_cov, (nrtrs, nrtrs)) + torch.diag(rtr_roi_var)
        offcov = torch.tile(self.param_dzcov, (nrtrs, nrtrs))
        topcov = torch.cat([diacov, offcov], dim=1)
        botcov = torch.cat([offcov, diacov], dim=1)
        return torch.cat([topcov, botcov], dim=0)
    @property
    def param_mzpaircov(self):
        rtr_roi_var = torch.exp(self.param_rater_roi_logvar)
        nrtrs = self.counts['raters']
        rtr_roi_var = torch.flatten(torch.hstack([rtr_roi_var, rtr_roi_var]))
        topcov = torch.cat([self.param_cov, self.param_mzcov], dim=1)
        botcov = torch.cat([self.param_mzcov, self.param_cov], dim=1)
        return torch.cat([topcov, botcov], dim=0)
    @property
    def param_dzpaircov(self):
        rtr_roi_var = torch.exp(self.param_rater_roi_logvar)
        nrtrs = self.counts['raters']
        rtr_roi_var = torch.flatten(torch.hstack([rtr_roi_var, rtr_roi_var]))
        topcov = torch.cat([self.param_cov, self.param_dzcov], dim=1)
        botcov = torch.cat([self.param_dzcov, self.param_cov], dim=1)
        return torch.cat([topcov, botcov], dim=0)
    @property
    def param_mzcov(self):
        return self.param_covA + self.param_covC
    @property
    def param_dzcov(self):
        return self.param_covA/2 + self.param_covC
    @property
    def param_cov(self):
        return self.param_covA + self.param_covC + self.param_covE + self.minvar_diag
    @property
    def param_covA(self):
        M = torch.zeros(self._ace_shape, dtype=self.dtype)
        M[self._ace_tril] = self._param_trilA
        return M.T @ M
    @property
    def param_covC(self):
        M = torch.zeros(self._ace_shape, dtype=self.dtype)
        M[self._ace_tril] = self._param_trilC
        return M.T @ M
    @property
    def param_covE(self):
        M = torch.zeros(self._ace_shape, dtype=self.dtype)
        M[self._ace_tril] = self._param_trilE
        return M.T @ M
    @property
    def _paramvec_logvar(self):
        return self.param_rater_roi_logvar[self.rtr_index, self.roi_index]
    @property
    def _paramvec_bias(self):
        return self.param_bias[self.rtr_index, self.roi_index]
    @property
    def pred_size(self):
        raise ValueError("pred_size doesn't exist for the heritability model")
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
