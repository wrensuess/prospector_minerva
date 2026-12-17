# Retired: the task lists of the finished prior-choice runs

The Blanca runs that compared mass and redshift priors on real galaxies: the 57-galaxy refit (job
30174552), stage 2 (job 30199982), stage 3 (job 30199983) and their MIRI fits. Their results sit in
`$NSS_PRIVATE/results/m5/blanca/` (and on Blanca), filed under the prior names these lists use. Kept as
the record of those runs, not for new ones.

The prior names in these lists mean the prior as it was when the runs were made:

| name in the lists | that prior now |
|---|---|
| `production` | `minerva_nss/prior_files/priors_prod_20261116.toml` (Leja+20 at every mass) |
| `leja20_flat_below_1e9` | `minerva_nss/prior_files/priors_production.toml` (Leja+20, flat in log M below 10^9); the file of that name is gone |
| any other | the file of that name in `minerva_nss/prior_files/` |

Every stored fit also records its prior's full content and sha256 (the fit file's `prior` entry). A
fit's prior can be confirmed from the fit file itself, whatever name its task list gave it.

`make_m5_tasks.py` built the lists and `test_make_m5_tasks.py` tests it:

    python legacy/blanca/prior_refits/test_make_m5_tasks.py
