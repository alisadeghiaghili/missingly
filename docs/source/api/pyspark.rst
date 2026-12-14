PySpark
=======

The optional PySpark APIs are distributed *summary* adapters — tier T2 of
the scale plan fixed by ADR W-47: per-variable missingness summaries,
per-row missing counts, missingness-pattern counts and complete-case counts
over Spark DataFrames. Install support with ``pip install missingly[pyspark]``.
PySpark runs on a JVM: the supported ``pyspark>=3.5,<4`` range works with
Java 8, 11 or 17.

Like the Polars and Arrow adapters, the PySpark adapters accept only native
``pyspark.sql.DataFrame`` inputs — a pandas DataFrame is rejected with a
``TypeError`` rather than silently converted — and only native Spark nulls
count as missing. Results are lazy Spark DataFrames; materializing them
(``collect()``) is the caller's explicit decision, and it materializes only
the small summary result.

:func:`missingly.pyspark_adapter.get_pyspark_session` lazily creates and
caches a local-mode (``local[*]``) SparkSession for building frames in tests,
scripts and benchmarks; no cluster configuration is required.
:func:`missingly.pyspark_adapter.stop_pyspark_session` is the documented
shutdown contract: it stops the cached session so no JVM outlives the
process work, and the next ``get_pyspark_session()`` starts a fresh one.

Not in scope (ADR W-47 §7.2): imputation engines on Spark, Dask adapters of
any kind, visualisation on distributed frames, and write-back from a
distributed tier. Measured local-mode evidence lives under
``engineering-docs/benchmarks/``; per ADR W-47 §6 no scale claim is made
without a retained artifact, and cluster-scale claims require cluster
measurements.

.. automodule:: missingly.pyspark_adapter
   :members: