Migration guide: the v2 removal of the DQT forwarding shims
===========================================================

This page documents the removal of the legacy ``data_quality_toolkit``
(DQT) forwarding shims tracked by `issue #81
<https://github.com/alisadeghiaghili/missingly/issues/81>`_.  ``missingly``
and DQT keep a strictly one-way dependency boundary: DQT may bridge to
``missingly`` through a versioned adapter contract, but no ``missingly``
runtime path may import DQT.  The shims were the only exception, deprecated
since v0.2.0 (April 2026), and are removed on the v2 line.

Removed APIs
------------

Every name below is gone from the package namespace; attribute lookup now
raises a plain :exc:`AttributeError` (or :exc:`ModuleNotFoundError` for the
module).  There is no replacement inside ``missingly``: general-purpose data
cleaning, performance helpers and extra statistical tests belong to the
sister package.

===========================================  =========================================
Removed API                                  Replacement
===========================================  =========================================
``missingly.manipulation.clean_names``        ``data_quality_toolkit.cleaning.clean_names``
``missingly.manipulation.remove_empty``       ``data_quality_toolkit.cleaning.remove_empty``
``missingly.manipulation.coalesce_columns``   ``data_quality_toolkit.cleaning.coalesce_columns``
``missingly.performance.memory_usage_mb``     ``data_quality_toolkit.performance.memory_usage_mb``
``missingly.performance.optimize_dtypes``     ``data_quality_toolkit.performance.optimize_dtypes``
``missingly.performance.chunk_apply``         ``data_quality_toolkit.performance.chunk_apply``
``missingly.stats_extra.hotelling_test``      ``data_quality_toolkit.statistics.hotelling_test``
===========================================  =========================================

``missingly.performance`` held nothing but these three forwarders, so the
whole module is deleted; ``import missingly.performance`` raises
:exc:`ModuleNotFoundError`.

The ``df.miss`` accessor
------------------------

The accessor methods ``df.miss.clean_names()``, ``df.miss.remove_empty()``
and ``df.miss.coalesce_columns()`` forwarded to the removed shims and are
removed with them.  Chain-based cleaning through ``df.miss`` therefore ends
at the missingness-specific helpers, for example:

.. code-block:: python

    cleaned = (
        df
        .miss.replace_with_na({'score': -99, 'label': 'N/A'})
        .miss.miss_as_feature()
    )

Pandas-only replacements
------------------------

If you do not want the DQT dependency, plain pandas covers most of the
removed functionality:

.. code-block:: python

    # clean_names: normalise column names
    df.rename(columns=lambda c: c.strip().lower().replace(' ', '_'))

    # remove_empty: drop fully empty rows / columns
    df.dropna(axis=0, how='all').dropna(axis=1, how='all')

    # coalesce_columns: fill a target from donor columns
    df[target] = df[target].fillna(df[donor_1]).fillna(df[donor_2])

    # memory_usage_mb: report memory use in megabytes
    df.memory_usage(deep=True).sum() / 1e6

What stays in missingly
-----------------------

These ``@deprecated_api``-marked functions are *local* implementations, not
DQT forwarders, and are unaffected by this removal.  They remain
experimental and may still be moved or renamed in a future release:

* ``missingly.manipulation.miss_as_feature``
* ``missingly.stats_extra.pattern_monotone_test``
* ``missingly.stats_extra.missing_correlation_matrix``
* ``missingly.timeseries.gap_table`` and ``missingly.timeseries.vis_gap_lengths``

Enforcement
-----------

The removal is pinned by the test suite:

* ``tests/test_public_api.py`` and ``tests/test_manipulation.py`` assert the
  removed names are absent from the namespace and their source modules.
* ``tests/test_accessor_contract.py`` asserts the removed accessor methods
  are absent and raise :exc:`AttributeError`.
* ``tests/test_import_side_effects.py`` parses every package source file and
  rejects any ``data_quality_toolkit`` import statement, and imports every
  public module in a fresh interpreter asserting DQT is never loaded.

Versioning note
---------------

The shims were never part of the frozen ``__all__`` surface (they were
excluded from it during the 0.2.x cycle) and always emitted a
``FutureWarning`` on use, which is why their removal is acceptable without
an additional deprecation cycle.  Whether the release that ships this
removal is versioned as a minor or a major bump is a release decision for
the maintainers.