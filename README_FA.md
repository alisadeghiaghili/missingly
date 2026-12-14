<div dir="rtl">

# missingly

<blockquote dir="rtl" align="right">
<p><strong>این README نسخهٔ v1.0.0+ از API عمومی را توصیف می‌کند. برای آزمایش‌های تاریخی به شاخهٔ <a href="https://github.com/alisadeghiaghili/missingly/tree/legacy-experiments">legacy-experiments</a> مراجعه کنید.</strong></p>
</blockquote>

<blockquote dir="rtl" align="right">
<p><strong>تحلیل داده‌های گمشده برای pandas — همه‌چیز در یک بسته.</strong></p>
</blockquote>

<p dir="rtl" align="right">
<a href="https://pypi.org/project/missingly/"><img src="https://img.shields.io/pypi/v/missingly" alt="PyPI"></a>
<a href="https://pypi.org/project/missingly/"><img src="https://img.shields.io/pypi/pyversions/missingly" alt="Python"></a>
<a href="https://github.com/alisadeghiaghili/missingly/actions/workflows/ci.yml"><img src="https://github.com/alisadeghiaghili/missingly/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<a href="https://alisadeghiaghili.github.io/missingly/"><img src="https://img.shields.io/badge/docs-GitHub%20Pages-0969da" alt="Documentation"></a>
<a href="https://codecov.io/gh/alisadeghiaghili/missingly"><img src="https://codecov.io/gh/alisadeghiaghili/missingly/branch/main/graph/badge.svg" alt="codecov"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-BUSL--1.1-blue.svg" alt="License"></a>
<a href="https://github.com/alisadeghiaghili/missingly/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/API-v1.0.0%20stable-brightgreen" alt="API stability"></a>
</p>

<p dir="rtl" align="right">🌐 <a href="README.md">English</a> | <a href="README_DE.md">Deutsch</a> | فارسی</p>

---

<p dir="rtl" align="right">
<code>missingly</code> یک بستهٔ Python برای <strong>تشخیص، تجسم و جایگزینی داده‌های گمشده</strong> در DataFrameهای pandas است. این بسته ارائه می‌دهد:
</p>

<ul dir="rtl" align="right">
<li><bdi dir="ltr">accessor</bdi><sup id="fnref-accessor"><a href="#fn-accessor">۱</a></sup> روان <code>df.miss.*</code> که سهولت استفادهٔ بستهٔ <code>naniar</code> در R را منعکس می‌کند.</li>
<li>مبدل‌های سازگار با sklearn (<code>MissinglyImputer</code>) برای استفاده داخل <code>Pipeline</code>.</li>
<li>گزارش‌های HTML یک‌مرحله‌ای (<code>create_report</code>).</li>
<li>آزمون <bdi dir="ltr">Little's MCAR</bdi><sup id="fnref-mcar"><a href="#fn-mcar">۲</a></sup> و تشخیص‌های محدودِ الگوی غیبت بر مبنای داده‌های مشاهده‌شده.</li>
<li>تحلیل شکاف (gap) و جایگزینی آگاه از سری‌زمانی.</li>
</ul>

<p dir="rtl" align="right"><strong>نسخهٔ پایتون پشتیبانی‌شده:</strong> ۳.۹ و بالاتر.</p>

<p dir="rtl" align="right">این کتابخانه را <a href="https://zil.ink/thedatascientist">سید علی صادقی عقیلی</a> توسعه و نگهداری می‌کند.</p>

---

<h2 dir="rtl" align="right">جایگزینی چندگانه (پیشرفته)</h2>

<p dir="rtl" align="right">
تابع <code>impute_mice(..., n_imputations=m)</code> می‌تواند چند مجموعه‌دادهٔ کامل‌شده تولید کند تا یک جریان کاری تحلیل مبتنی بر آن‌ها انجام شود. قرارداد پیش‌فرض آن برای هدف عددی، نمونه‌برداری از توزیع پسینِ <bdi dir="ltr">Bayesian ridge</bdi><sup id="fnref-ridge"><a href="#fn-ridge">۳</a></sup> است و برای هدف رده‌ای، <bdi dir="ltr">Bayesian ridge</bdi> روی کدهای رتبه‌ای اعمال می‌شود. دومی یک هستهٔ اعتبارسنجی‌شدهٔ چندهمله‌ای یا رتبه‌ای FCS نیست، و بسته ادعای برابری کلی با <code>mice</code> در R یا استنتاج معتبر برای هر مکانیزم داده‌گمشده‌ای را ندارد. پیش از ترکیب نتایج مدل‌ها با <bdi dir="ltr">Rubin's Rules</bdi><sup id="fnref-rubin"><a href="#fn-rubin">۴</a></sup> از طریق <code>missingly.mi</code>، خاستگاه و هشدارهای <code>return_result=True</code> را بررسی کنید، همگرایی را ارزیابی کنید، و فرض‌های اختصاصی مطالعه‌تان را اعتبارسنجی نمایید.
</p>

<p dir="rtl" align="right">
ارائهٔ <code>estimator=</code> برآوردگر هدف عددی را جایگزین می‌کند، اما هدف‌های رده‌ای همچنان پیش از رسیدن به برآوردگرِ ارائه‌شده توسط فراخوان، به کدهای رتبه‌ای نگاشت می‌شوند. آن مسیرِ رده‌ای با برآوردگر سفارشی نیز همچنان یک تقریب است، نه یک هستهٔ اعتبارسنجی‌شدهٔ چندهمله‌ای یا رتبه‌ای FCS.
</p>

```python
import numpy as np
import pandas as pd
from missingly import impute_mice
from missingly.mi import pool_scalar_estimates
from sklearn.linear_model import LinearRegression

# 1) تولید m مجموعه‌دادهٔ کامل‌شده
dfs = impute_mice(df, n_imputations=5)

# 2) برازش مدل روی هر مجموعه‌دادهٔ کامل‌شده
beta1_ests, beta1_vars = [], []
for d in dfs:
    reg = LinearRegression().fit(d[["x"]], d["y"])
    beta1_ests.append(float(reg.coef_[0]))
    resid = d["y"] - reg.predict(d[["x"]])
    ss_x = float(((d["x"] - d["x"].mean()) ** 2).sum())
    beta1_vars.append(float(np.var(resid, ddof=2)) / ss_x)

# 3) ترکیب با قوانین روبین
result = pool_scalar_estimates(beta1_ests, beta1_vars)
print(f"Pooled beta1 = {result['q_bar']:.3f}  (total var = {result['t']:.4f})")
```

<p dir="rtl" align="right">برای مدل‌های چندمتغیره از <code>pool_linear_regression_results(coefs, covs)</code> استفاده کنید که آرایه‌هایی با شکل‌های <code>(m, p)</code> و <code>(m, p, p)</code> می‌پذیرد و یک بردار ضریبِ ترکیب‌شده به‌همراه یک ماتریس کوواریانسِ ترکیب‌شده برمی‌گرداند.</p>

---

<h2 dir="rtl" align="right">API عمومی (v1)</h2>

<p dir="rtl" align="right">نمادهای زیر <strong>سطح API پایدار و پشتیبانی‌شده</strong> برای v1 هستند. تغییرات شکافنده در اینها با یک افزودهٔ نسخهٔ عمده (major-version bump) اعلام خواهد شد.</p>

<h3 dir="rtl" align="right"><bdi dir="ltr">accessor</bdi> <code>df.miss.*</code></h3>

```python
import missingly  # ثبت df.miss به‌صورت خودکار
import pandas as pd
import numpy as np

df = pd.DataFrame({"a": [1, np.nan, 3], "b": [np.nan, np.nan, 6]})

df.miss.n_miss()            # 3  — تعداد کل مقادیر گمشده
df.miss.pct_miss()          # 50.0  — درصد گمشده در کل DataFrame
df.miss.miss_var_summary()  # جدول خلاصه به‌ازای هر ستون
df.miss.vis_miss()          # تجسم ماتریس غیبت
df.miss.impute(strategy="mean")  # DataFrame جایگزین‌شده را برمی‌گرداند
```

<h3 dir="rtl" align="right">خلاصه و تشخیص</h3>

```python
import missingly as mi

mi.n_miss(df)             # int — تعداد کل گمشده‌ها
mi.pct_miss(df)           # float — درصد کل گمشده‌ها
mi.miss_var_summary(df)   # pd.DataFrame — تفکیک به‌ازای هر ستون
mi.miss_case_summary(df)  # pd.DataFrame — تفکیک به‌ازای هر سطر
mi.mcar_test(df)          # نتیجهٔ آزمون MCAR لیتل
# «outcome» باید کاملاً مشاهده‌شده باشد و به‌ازای هر سطر در df یک مقدار داشته باشد.
mi.missingness_association_test(df, outcome)  # غربالگری ارتباط با داده‌های مشاهده‌شده
mi.diagnose_missing(df)   # شواهد MCAR + راهنمایی مبتنی بر فرض‌ها
```

<h3 dir="rtl" align="right">تجسم</h3>

<p dir="rtl" align="right">لایهٔ تجسم در <code>missingly.visualisation</code> قرار دارد و برای سازگاری با گذشته از طریق <code>missingly.visualise</code> نیز در دسترس است.</p>

<blockquote dir="rtl" align="right">
<p><strong>چیدمان ماژول</strong></p>
<table dir="rtl" align="right">
<thead>
<tr><th>ماژول</th><th>محتوا</th></tr>
</thead>
<tbody>
<tr><td><code>missingly.visualisation.static</code></td><td>همهٔ توابع مبتنی بر matplotlib</td></tr>
<tr><td><code>missingly.visualisation.interactive</code></td><td>همهٔ رابط‌های Plotly (هنگام <code>interactive=True</code> فراخوانی می‌شوند)</td></tr>
<tr><td><code>missingly.visualisation._base</code></td><td>کمکی‌های مشترک: <code>_rtl_safe</code>، <code>_safe_labels</code>، <code>_nullity</code>، <code>_pct_labels</code></td></tr>
<tr><td><code>missingly.visualise</code></td><td>رابطِ نازکِ سازگار با گذشته — در کد کاربرد از این استفاده کنید</td></tr>
</tbody>
</table>
</blockquote>

<h4 dir="rtl" align="right">پایه</h4>

```python
import missingly as mi
import pandas as pd, numpy as np

df = pd.DataFrame({
    "سن":      [25, np.nan, 47, 33, np.nan],
    "درآمد":   [50000, 62000, np.nan, np.nan, 71000],
    "شهر":     ["تهران", "مشهد", np.nan, "تهران", "اصفهان"],
})

mi.vis_miss(df)          # ماتریس کاشی‌ای با برچسب‌های درصدی هر ستون
mi.matrix(df)            # heatmap خام حضور/غیاب
mi.bar(df)               # نمودار میله‌ای: تعداد گمشده به‌ازای هر ستون
mi.miss_case(df)         # نمودار میله‌ای: تعداد گمشده به‌ازای هر سطر
mi.miss_var_pct(df)      # میله‌های افقی: درصد گمشده به‌ازای هر متغیر، مرتب‌شده
```

<h4 dir="rtl" align="right">الگوها</h4>

```python
mi.miss_patterns(df)     # میله‌های افقی: N الگوی غیبتِ پرتکرار
mi.miss_cooccurrence(df) # heatmap متقارن: دو ستون چند بار هم‌زمان غیبت دارند
mi.upset(df)             # نمودار UpSet از مجموعه‌های غیبت متقاطع
                         # dict از محورها برمی‌گرداند: {"intersections", "matrix", "totals"}
```

<h4 dir="rtl" align="right">همبستگی / خوشه‌بندی</h4>

```python
# heatmap همبستگیِ غیبت (پیرسون روی شاخص‌های دودویی غیبت).
# هستهٔ اصلیِ رندر محلی، آفلاین و مستقل از DQT است.
mi.heatmap(df)
mi.heatmap(df, mask_insignificant=False)  # mask به‌طور پیش‌فرض روشن است: سلول‌های غیرمعنادار خالی می‌شوند

# خوشه‌بندی سلسله‌مراتبی سطرهای بر اساس الگوی غیبت.
# یک matplotlib.axes.Axes برمی‌گرداند (نه dict).
ax = mi.miss_cluster(df)

# دندروگرام متغیرهایی که بر اساس همبستگی غیبت خوشه‌بندی شده‌اند.
mi.dendrogram(df)
```

<h4 dir="rtl" align="right">تعاملی</h4>

<p dir="rtl" align="right">برای گرفتن یک figure از Plotly که می‌توان در آن پیمایش، بزرگ‌نمایی و خروجی HTML گرفت، <code>interactive=True</code> را به هر تابعی در زیر پاس دهید. وابستگی اختیاری صریح را ابتدا با <code>pip install "missingly[interactive]"</code> نصب کنید. بدون Plotly، فراخوانی‌های تعاملی یک <code>ImportError</code> قابل‌اقدام ایجاد می‌کنند؛ آن‌ها به‌صورت خاموش رابط را عوض نمی‌کنند.</p>

```python
mi.vis_miss(df, interactive=True)
mi.heatmap(df, interactive=True)
mi.matrix(df, interactive=True)
mi.bar(df, interactive=True)
mi.miss_var_pct(df, interactive=True)
mi.miss_cooccurrence(df, interactive=True)
mi.miss_case(df, interactive=True)
mi.upset(df, interactive=True)
mi.miss_patterns(df, interactive=True)
```

<p dir="rtl" align="right">فقط همین نه تابع دارای رابطِ Plotly هستند. آرگومان‌های ظاهری را که رابطِ Plotly نمی‌تواند اعمال کند (برای مثال <code>color</code>، <code>figsize</code> یا <code>cmap</code>) به‌جای حذف بی‌صدا، با هشدار گزارش می‌دهد.</p>

<h4 dir="rtl" align="right">مقادیر بازگشتی و کلیدواژه‌های پشتیبانی‌نشده</h4>

<p dir="rtl" align="right">
توابع ایستا همان <code>matplotlib.axes.Axes</code> را که روی آن رسم کرده‌اند برمی‌گردانند و یک <code>ax=</code> اختیاری می‌پذیرند. استثناها: <code>mi.upset</code><sup id="fnref-upset"><a href="#fn-upset">۵</a></sup> یک dict از محورها برمی‌گرداند (و همیشه figure خودش را می‌سازد)، <code>mi.vis_miss_fct</code> هیچ <code>ax</code> ندارد و محور آخرین facet را برمی‌گرداند، و <code>mi.miss_impute_compare</code> یک <code>Figure</code> برمی‌گرداند (بدون <code>ax</code>).
</p>

<p dir="rtl" align="right">آرگومان‌های کلیدی‌ای را که یک تابع پشتیبانی نمی‌کند (یک گزینهٔ غلط‌املا، یا <code>interactive=True</code> روی تابعی بدون رابطِ Plotly) هنوز نادیده گرفته می‌شوند، اما اکنون یک <code>FutureWarning</code> با نام آرگومان صادر می‌کنند: یک نسخهٔ آینده <code>TypeError</code> ایجاد خواهد کرد. <code>mi.upset</code> همین حالا برای گزینه‌های پشتیبانی‌نشده <code>TypeError</code> می‌دهد.</p>

<h3 dir="rtl" align="right">جایگزینی</h3>

```python
mi.impute_mean(df)           # جایگزینی با میانگین
mi.impute_median(df)         # جایگزینی با میانه
mi.impute_mode(df)           # جایگزینی با نما
mi.impute_knn(df)            # جایگزینی k-NN (فاصلهٔ اقلیدسی، امن برای عددی)
mi.impute_mice(df)           # MICE (IterativeImputer + BayesianRidge)
mi.impute_rf(df)             # جایگزینی با جنگل تصادفی
mi.impute_gb(df)             # جایگزینی با تقویت گرادیانی

# جایگزینی چندگانه — تولید مجموعه‌داده برای ترکیب روبین
dfs = mi.impute_mice(df, n_imputations=5)
```

<h4 dir="rtl" align="right">KNN با فاصلهٔ Gower (عددی + رده‌ای ترکیبی)</h4>

<p dir="rtl" align="right">
به‌طور پیش‌فرض <code>impute_knn</code> ستون‌های رده‌ای را به‌طور ترتیبی کدگذاری می‌کند و از فاصلهٔ اقلیدسی استفاده می‌کند — سریع و مناسب برای مجموعه‌داده‌های عمدتاً عددی.
</p>

<p dir="rtl" align="right">
برای مجموعه‌داده‌هایی که ستون‌های رده‌ای در آن‌ها غالب است، <code>metric="mixed"</code> را پاس دهید تا از <bdi dir="ltr">Gower distance</bdi><sup id="fnref-gower"><a href="#fn-gower">۶</a></sup> استفاده شود. Gower ستون‌های عددی و رده‌ای را به‌درستی رفتار می‌کند: ستون‌های عددی با دامنهٔشان نرمال‌سازی می‌شوند و ستون‌های اسمی با تطابق دقیق مقایسه می‌شوند.
</p>

```python
df_mixed = pd.DataFrame({
    "age":    [25, np.nan, 35, 40],
    "city":   ["London", "Paris", None, "Berlin"],
    "grade":  ["A", "B", "A", None],
})

# KNN اقلیدسی (پیش‌فرض) — سریع، ستون‌های رده‌ای را با رمزگذاری ترتیبی کدگذاری می‌کند
result = mi.impute_knn(df_mixed, n_neighbors=3)

# KNN Gower — از نظر آماری سالم برای داده‌های رده‌ای‌سنگین
result = mi.impute_knn(df_mixed, n_neighbors=3, metric="mixed")
```

<blockquote dir="rtl" align="right">
<p><strong>یادداشت عملکرد:</strong> فاصلهٔ Gower هم در حافظه و هم در زمان اجرا <bdi dir="ltr">O(n)</bdi> است. از <code>metric="mixed"</code> برای مجموعه‌داده‌های با بیش از حدود ۱۰٬۰۰۰ سطر پرهیز کنید.</p>
</blockquote>

<p dir="rtl" align="right">
<code>MissinglyImputer</code> گزینهٔ <code>metric="mixed"</code> را رد می‌کند، چون پیاده‌سازی فعلی Gower فاصله‌ها را در کل frame ارائه‌شده محاسبه می‌کند و بنابراین قراردادِ استقراییِ امنی برای اهداکننده‌های (donor) train/test ندارد. از تابع مستقل فقط برای کاوشِ <bdi dir="ltr">transductive</bdi><sup id="fnref-transductive"><a href="#fn-transductive">۷</a></sup> استفاده کنید؛ در داخل یک pipeline sklearn از حالتِ مبدلِ اقلیدسیِ پیش‌فرض استفاده کنید:
</p>

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

pipe = Pipeline([
    ("impute", mi.MissinglyImputer(strategy="knn", n_neighbors=5)),
    ("model",  LogisticRegression()),
])
pipe.fit(X_train, y_train)
```

<h3 dir="rtl" align="right">غیبت در سری‌زمانی</h3>

<p dir="rtl" align="right">برای داده‌های زمان‌دار، missingly آمارهای خلاصهٔ آگاه از شکاف، کمکی‌های تجسمی، و جایگزینی مبتنی بر میان‌یابی فراهم می‌کند.</p>

```python
import missingly as mi
import pandas as pd
import numpy as np

# ساخت یک سری دما با چند شکاف
index = pd.date_range("2024-01-01", periods=14, freq="D")
temp  = [5.1, 4.8, np.nan, np.nan, 6.2, 6.5, np.nan, 7.0,
         7.3, np.nan, np.nan, np.nan, 8.1, 8.4]
ts = pd.DataFrame({"دما": temp}, index=index)

# 1) خلاصه‌سازی شکاف‌ها
summary = mi.miss_ts_summary(ts)
print(summary)
#           n_miss  pct_miss  n_gaps  mean_gap  max_gap
# variable
# دما           6     42.86       3       2.0        3

# 2) تجسم غیبت روی محور زمان
ax = mi.vis_ts_miss(ts)

# 3) جایگزینی با میان‌یابی خطی
ts_filled = mi.impute_ts(ts, strategy="linear")
print(ts_filled.isnull().sum())  # دما    0
```

<p dir="rtl" align="right"><strong>راهبردهای موجود برای <code>impute_ts</code>:</strong> <code>ffill</code>، <code>bfill</code>، <code>linear</code>، <code>time</code>، <code>spline</code>. برای محدود کردن تعداد NaNهای پی‌درپیِ پرشده از <code>limit=n</code> استفاده کنید.</p>

```python
# حداکثر ۲ NaN پی‌درپی را پر کن، شکاف‌های بلندتر را دست‌نخورده بگذار
ts_partial = mi.impute_ts(ts, strategy="linear", limit=2)
```

<p dir="rtl" align="right"><strong>بازرسی شکاف با <code>gap_table</code>:</strong></p>

```python
from missingly.timeseries import gap_table

gt = gap_table(ts)
print(gt)
#    column  gap_start   gap_end  gap_length
# 0    دما 2024-01-03 2024-01-04           2
# 1    دما 2024-01-07 2024-01-07           1
# 2    دما 2024-01-10 2024-01-12           3
```

<h3 dir="rtl" align="right">یکپارچگی با Pipeline sklearn</h3>

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

pipe = Pipeline([
    ("impute", mi.MissinglyImputer(strategy="knn")),
    ("model",  LogisticRegression()),
])
pipe.fit(X_train, y_train)
```

---

<h2 dir="rtl" align="right">نصب</h2>

```bash
# بستهٔ اصلی
pip install missingly

# با نمودارهای تعاملی Plotly
pip install missingly[interactive]

# با پشتیبانی فارسی/عربی (RTL) برای نمودارهای ایستای matplotlib
# زمانی لازم است که نام ستون‌ها یا برچسب‌ها شامل کاراکترهای فارسی/عربی باشند
pip install missingly[rtl]

# همه‌چیز (interactive + RTL)
pip install missingly[all]
```

<blockquote dir="rtl" align="right">
<p><strong>کاربران فارسی/عربی:</strong> نمودارهای ایستای matplotlib به <code>missingly[rtl]</code> نیاز دارند (که <code>arabic-reshaper</code> و <code>python-bidi</code> را نصب می‌کند) <strong>به‌علاوهٔ</strong> یک فونت سازگار مانند <a href="https://fonts.google.com/specimen/Vazirmatn">Vazirmatn</a> که روی سیستم شما نصب باشد. رندر ایستا هرگز فونت دانلود نمی‌کند و cache فونت را در مسیر کاربر نمی‌نویسد: تنها از فونتِ بسته‌بندی‌شده استفاده می‌کند اگر توزیع به‌طور صریح یکی را گنجانده باشد، و سپس با هشدار به فونت‌های نصب‌شدهٔ سیستم برمی‌گردد. نمودارهای تعاملی Plotly (<code>interactive=True</code>) به extra اختیاری <code>missingly[interactive]</code> که در بالا نشان داده شد نیاز دارند.</p>
</blockquote>

---

<h2 dir="rtl" align="right">مجوز</h2>

<p dir="rtl" align="right"><strong>Business Source License 1.1 (BUSL-1.1)</strong> — به <a href="https://github.com/alisadeghiaghili/missingly/blob/main/LICENSE">LICENSE</a> مراجعه کنید.</p>

<ul dir="rtl" align="right">
<li>✅ برای استفادهٔ غیرتولیدی، پژوهشی و شخصی رایگان است</li>
<li>❌ استفادهٔ تجاری/تولیدی نیازمند توافق‌نامهٔ کتبی با نویسنده است</li>
<li>🔄 در تاریخ <bdi dir="ltr">2030-01-01</bdi> به Apache 2.0 تبدیل می‌شود</li>
<li>📌 آثار مشتق باید <a href="https://github.com/alisadeghiaghili/missingly/blob/main/LICENSE">LICENSE</a> را حفظ کرده و عبارت زیر را شامل شوند:</li>
</ul>

<blockquote dir="rtl" align="right">
<p>بر پایهٔ missingly نوشتهٔ <a href="https://zil.ink/thedatascientist">سید علی صادقی عقیلی</a> — <a href="https://github.com/alisadeghiaghili/missingly">https://github.com/alisadeghiaghili/missingly</a></p>
</blockquote>

<p dir="rtl" align="right">
به‌جای فرض کردن هر یک از دو قطب، شرایط را با دقت بخوانید: <bdi dir="ltr">BUSL-1.1</bdi><sup id="fnref-busl"><a href="#fn-busl">۸</a></sup> نه «تمام حقوق محفوظ» است و نه «متن‌باز». کپی کردن، تغییر دادن و بازنشر مجاز است. چیزی که بدون توافق‌نامهٔ کتبی مجاز <strong>نیست</strong>، استفادهٔ تولیدی از هر نوعی است — از جمله استفادهٔ تولیدی داخلی درون یک شرکت. استقرار این نرم‌افزار برای خدمت‌رسانی به کاربران واقعی، خط‌های لولهٔ واقعی یا داده‌های واقعی کسب‌وکار، استفادهٔ تولیدی است؛ صرف‌نظر از اینکه پولی رد و بدل شود یا نه.
</p>

<p dir="rtl" align="right">
دو تابع در <code>missingly/diagnostics.py</code> (<code>mcar_test</code> و <code>_em_mle_estimation</code>) از پروژهٔ XeroGraph اقتباس شده‌اند و مطابق <a href="https://github.com/alisadeghiaghili/missingly/blob/main/XeroGraph_LICENSE">XeroGraph_LICENSE</a> مستقل از این BUSL همچنان تحت Apache License 2.0 هستند. این تغییر آن بخش از کد را تغییر نمی‌دهد، بازنویسی نمی‌کند و مجوز آن را عوض نمی‌کند.
</p>

<h3 dir="rtl" align="right">شرایط کجا بیان شده‌اند</h3>

<table dir="rtl" align="right">
<thead>
<tr><th>فایل</th><th>مخاطب</th></tr>
</thead>
<tbody>
<tr><td><a href="https://github.com/alisadeghiaghili/missingly/blob/main/LICENSE">LICENSE</a></td><td>خودِ شرایط</td></tr>
<tr><td><a href="https://github.com/alisadeghiaghili/missingly/blob/main/NOTICE">NOTICE</a></td><td>بلوک انتساب که یک اثر مشتق باید حمل کند</td></tr>
<tr><td><a href="https://github.com/alisadeghiaghili/missingly/blob/main/XeroGraph_LICENSE">XeroGraph_LICENSE</a></td><td>شرایط Apache-2.0 برای دو تابع اقتباس‌شدهٔ بالا</td></tr>
<tr><td>سرصفحهٔ SPDX-License-Identifier</td><td>هر فایل <code>.py</code> — با یک فایلِ کپی‌شدهٔ تکی همراه می‌رود</td></tr>
</tbody>
</table>

---

<h2 dir="rtl" align="right">یادداشت‌ها</h2>

<p id="fn-accessor" dir="rtl" align="right"><strong>۱.</strong> <bdi dir="ltr">accessor</bdi> — یک متد/ویژگیِ سوارشده روی شیء داده که رابطی روان فراهم می‌کند؛ در اینجا <code>df.miss.*</code> توابع تحلیل غیبت را مستقیماً روی DataFrame در دسترس قرار می‌دهد. <a href="#fnref-accessor" aria-label="بازگشت به متن">↩</a></p>

<p id="fn-mcar" dir="rtl" align="right"><strong>۲.</strong> <bdi dir="ltr">MCAR</bdi> — «Missing Completely At Random»؛ فرضیه‌ای که در آن احتمال گم‌شدن یک مقدار به هیچ‌کدام از داده‌ها (مشاهده‌شده یا گمشده) وابسته نیست. آزمون لیتل این فرضیه را می‌آزماید. <a href="#fnref-mcar" aria-label="بازگشت به متن">↩</a></p>

<p id="fn-ridge" dir="rtl" align="right"><strong>۳.</strong> <bdi dir="ltr">Bayesian ridge</bdi> — یک رگرسیون بیزین با پیشینِ منظم‌ساز (shrinkage) که به‌جای یک برآورد نقطه‌ای برای ضرایب، توزیع پسین آن‌ها را می‌دهد؛ از آن برای نمونه‌برداری ضریب در هر مرحله از زنجیرهٔ معادلات استفاده می‌شود. <a href="#fnref-ridge" aria-label="بازگشت به متن">↩</a></p>

<p id="fn-rubin" dir="rtl" align="right"><strong>۴.</strong> <bdi dir="ltr">Rubin's Rules</bdi> — «قوانین روبین»؛ قواعدی برای ترکیب برآورد و واریانسِ حاصل از m مجموعه‌دادهٔ کامل‌شدهٔ جایگزینی چندگانه به یک استنتاج واحد. <a href="#fnref-rubin" aria-label="بازگشت به متن">↩</a></p>

<p id="fn-upset" dir="rtl" align="right"><strong>۵.</strong> <bdi dir="ltr">UpSet plot</bdi> — نموداری برای نمایش تقاطع مجموعه‌ها؛ به‌جای نمودار وِن با مجموعه‌های زیاد، هر ستون غیبت و هر ترکیبِ اشتراکی را به‌طور شفاف فهرست می‌کند. <a href="#fnref-upset" aria-label="بازگشت به متن">↩</a></p>

<p id="fn-gower" dir="rtl" align="right"><strong>۶.</strong> <bdi dir="ltr">Gower distance</bdi> — فاصله‌ای که ستون‌های عددی و رده‌ای را به‌طور مشترک و مقیاس‌پذیر مقایسه می‌کند؛ برای داده‌های ترکیبیِ عددی+رده‌ای مناسب‌تر از فاصلهٔ اقلیدسیِ خام است. <a href="#fnref-gower" aria-label="بازگشت به متن">↩</a></p>

<p id="fn-transductive" dir="rtl" align="right"><strong>۷.</strong> <bdi dir="ltr">transductive</bdi> — رویه‌ای که مستقیماً روی داده‌های موجود در دسترس برازش می‌شود و همان داده‌ها را کامل می‌کند؛ در برابرِ inductive که مدلی تعمیم‌یافته می‌سازد تا روی دادهٔ تازه تعمیم یابد. <a href="#fnref-transductive" aria-label="بازگشت به متن">↩</a></p>

<p id="fn-busl" dir="rtl" align="right"><strong>۸.</strong> <bdi dir="ltr">BUSL-1.1</bdi> — «Business Source License 1.1»؛ مجوزی که استفادهٔ غیرتولیدی را آزاد می‌گذارد، استفادهٔ تولیدی را منوط به توافق‌نامه می‌کند، و در تاریخ مشخصی به یک مجوز متن‌باز (اینجا Apache 2.0) تبدیل می‌شود. <a href="#fnref-busl" aria-label="بازگشت به متن">↩</a></p>

</div>