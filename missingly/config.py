"""Global configuration for the missingly package.

All hardcoded thresholds and behavioural flags previously scattered across
``impute.py`` are centralised here as a single :class:`MissinglyConfig`
dataclass. A package-level singleton :data:`config` is provided so that
callers can adjust settings once and have them take effect everywhere::

    import missingly
    missingly.config.large_df_threshold = 100_000
    missingly.config.strict_mode = True

Each imputation function still accepts a ``strict_mode`` keyword argument
that takes precedence over the global setting for that one call.

Notes
-----
This module has **no** imports from other ``missingly`` sub-modules to
avoid circular imports. It imports only from the standard library.
"""

from __future__ import annotations

from dataclasses import dataclass


__all__ = ["MissinglyConfig", "config"]


@dataclass
class MissinglyConfig:
    """Package-wide configuration settings.

    All attributes can be mutated at runtime; changes take effect on the
    next function call that reads them.

    Attributes
    ----------
    large_df_threshold : int
        Row count above which imputation functions emit a
        :class:`UserWarning` about potentially long runtimes or high memory
        usage. Default is 50 000.
    knn_cat_neighbors_threshold : int
        When KNN is applied to a DataFrame where categorical columns
        outnumber numeric columns, a :class:`UserWarning` is emitted if
        ``n_neighbors`` exceeds this value. Default is 5.
    strict_mode : bool
        Global default for the ``strict_mode`` parameter accepted by
        ``impute_logreg``, ``impute_polyreg``, ``impute_polr``, ``impute_rf``,
        and ``impute_gb``. When ``True``, estimator failures raise
        :class:`~missingly.exceptions.ImputationError` instead of falling
        back to a column mean/mode. Default is ``False``. The imputation
        functions validate this value at call time and reject values other
        than exactly ``True`` or ``False``. Individual call-site
        ``strict_mode`` kwargs override this setting.

    Examples
    --------
    Raise on any imputation failure globally:

    >>> import missingly
    >>> missingly.config.strict_mode = True

    Lower the large-DataFrame warning threshold:

    >>> missingly.config.large_df_threshold = 10_000

    Reset to defaults (mutates the singleton in place, so modules that did
    ``from missingly.config import config`` observe the reset)::

    >>> missingly.config.reset()

    Rebinding ``missingly.config = MissinglyConfig()`` does **not** work for
    those modules: they keep a reference to the original object, so use
    :meth:`reset` instead.
    """

    large_df_threshold: int = 50_000
    knn_cat_neighbors_threshold: int = 5
    strict_mode: bool = False

    def reset(self) -> None:
        """Restore every setting to its default value, in place.

        Mutates this singleton rather than creating a new object, so imputers
        and other modules that captured ``config`` at import time immediately
        observe the reset.  Rebinding ``missingly.config`` to a fresh
        ``MissinglyConfig()`` would leave those references pointing at the old,
        still-mutated object.

        Examples
        --------
        >>> from missingly.config import MissinglyConfig
        >>> cfg = MissinglyConfig()
        >>> cfg.strict_mode = True
        >>> cfg.reset()
        >>> cfg.strict_mode
        False
        """
        self.large_df_threshold = 50_000
        self.knn_cat_neighbors_threshold = 5
        self.strict_mode = False


#: Package-level singleton.  Import and mutate this object to change
#: behaviour globally:  ``missingly.config.strict_mode = True``.
config: MissinglyConfig = MissinglyConfig()
