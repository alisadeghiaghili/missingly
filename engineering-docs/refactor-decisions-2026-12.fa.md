<h1 dir="rtl" align="right">سند تصمیم ریفکتور — missingly</h1>

<p dir="rtl" align="right"><bdi dir="ltr">2026-12-12</bdi> · وضعیت: تصمیم‌ها تصویب شد؛ اجرا آغاز نشده · پین ریپازیتوری: <code dir="ltr">d4ab42a7c9a70c7f862da6d44272ca1c491ac82f</code> (درخت کاری تمیز)</p>

<p dir="rtl" align="right"><strong>فارسی</strong> | <a href="refactor-decisions-2026-12.md" dir="ltr">English</a> | <a href="refactor-decisions-2026-12.de.md" dir="ltr">Deutsch</a></p>

<h2 dir="rtl" align="right">۱. پیش‌زمینه</h2>

<p dir="rtl" align="right"><code dir="ltr">missingly</code> (نسخهٔ <bdi dir="ltr">2.0.0</bdi>، مجوز <bdi dir="ltr">BUSL-1.1</bdi>) یک بستهٔ Python برای تشخیص، مصورسازی و جای‌گذاری دادهٔ گمشده در <code dir="ltr">DataFrame</code>های pandas است. در <bdi dir="ltr">2026-12-12</bdi> معماری آن با Archify ترسیم شد و یک تحلیل ایستا<sup id="fnref-static-analysis"><a href="#fn-static-analysis">۱</a></sup> روی کامیت پین‌شده اجرا شد. این سند تصمیم‌های تصویب‌شدهٔ ریفکتور را ثبت می‌کند تا بیرون از جلسهٔ گفتگو حفظ شوند.</p>

<h2 dir="rtl" align="right">۲. نمودار معماری</h2>

<ul dir="rtl" align="right">
<li>نمودار تعاملی در <a href="diagrams/missingly-architecture.html" dir="ltr">diagrams/missingly-architecture.html</a> ذخیره شده است؛ کاندیدای قابل ویرایش در <code dir="ltr">.archify/architecture-missingly-20261212-142700/candidate.json</code> است.</li>
<li>این نمودار <bdi dir="rtl">۱۷</bdi> جزء و <bdi dir="rtl">۳۰</bdi> رابطه را در دو ناحیه — «تحلیل و مصورسازی» و «موتور جای‌گذاری» — به‌همراه وابستگی‌های خارجی <bdi dir="ltr">scikit-learn</bdi> و <bdi dir="ltr">matplotlib/seaborn</bdi> (<bdi dir="ltr">+Plotly</bdi>) نشان می‌دهد.</li>
<li>هر جزء دارچهٔ منبع دارد؛ <bdi dir="rtl">۳۵</bdi> دارچه روی کامیت پین‌شده راستی‌آزمایی شد.</li>
<li>کارگاه تحلیل (یافته‌ها، Atlas و تسک‌های AI) در <code dir="ltr">.archify/code-analysis-missingly-20261212-150500/analysis/repo.analysis.html</code> قرار دارد.</li>
</ul>

<details dir="rtl" align="right">
<summary>بازتولید نمودار</summary>

<p dir="rtl" align="right">دستور کامل در فایل کاندیدای ذکرشده حفظ شده است؛ خروجی دوباره روی مسیر نمودار نوشته می‌شود:</p>

<pre dir="ltr"><code>node &lt;archify&gt;/bin/archify.mjs finalize architecture \
  .archify/architecture-missingly-20261212-142700/candidate.json \
  engineering-docs/diagrams/missingly-architecture.html \
  --repo-root . --quality showcase --json</code></pre>

</details>

<h2 dir="rtl" align="right">۳. یافته‌های تحلیل</h2>

<p dir="rtl" align="right">تحلیل روی درخت کاری با آداپتر Python (<bdi dir="ltr">pyright-parser</bdi>، نحو <bdi dir="ltr">Python 3.14</bdi>) اجرا شد و <bdi dir="rtl">۲۱</bdi> یافته یافت — <bdi dir="rtl">۰</bdi> خطا، <bdi dir="rtl">۴</bdi> هشدار و <bdi dir="rtl">۱۷</bdi> اطلاع — بدون هیچ حلقهٔ import<sup id="fnref-import-cycle"><a href="#fn-import-cycle">۲</a></sup>. پوشش: <bdi dir="rtl">۳۶</bdi> فایل بسته تحلیل شد و <bdi dir="rtl">۱۱۰</bdi> فایل تست/تولیدشده بر اساس نقش کنار گذاشته شدند؛ قواعد اجراشده: <code dir="ltr">coupling/import-cycle</code>، <code dir="ltr">coupling/cycle</code>، <code dir="ltr">coupling/hub</code>، <code dir="ltr">coupling/concentration</code>، <code dir="ltr">coupling/internal-leak</code>، <code dir="ltr">complexity/function</code>. محدودیت‌ها: این تحلیل ایستا<sup id="fnref-static-analysis-2"><a href="#fn-static-analysis">۱</a></sup> است — هیچ تست یا بررسی زمان اجرا انجام نشده؛ <bdi dir="rtl">۷۷۵</bdi> نماد خارجی حل‌نشده‌اند (کتابخانه‌های شخص ثالث)؛ <code dir="ltr">docs-source</code>، <code dir="ltr">manual_tests</code> و <code dir="ltr">tools</code> بیرون از نمودارند.</p>

<table dir="rtl" align="right">
<thead>
<tr><th align="right">#</th><th align="right">یافته</th><th align="right">مکان</th></tr>
</thead>
<tbody>
<tr><td align="right">W1</td><td align="right">پیچیدگی سایکلووماتیک<sup id="fnref-cyclomatic-complexity"><a href="#fn-cyclomatic-complexity">۳</a></sup> <bdi dir="rtl">۳۶</bdi> برای <code dir="ltr">impute_mice</code> در <bdi dir="rtl">۳۴۶</bdi> خط</td><td align="right"><code dir="ltr">missingly/impute.py:1678</code></td></tr>
<tr><td align="right">W2</td><td align="right"><code dir="ltr">impute.py</code> با <bdi dir="rtl">۳۴۳۲</bdi> خط (آستانهٔ <bdi dir="rtl">۱۵۰۰</bdi>)</td><td align="right"><code dir="ltr">missingly/impute.py</code></td></tr>
<tr><td align="right">W3</td><td align="right"><code dir="ltr">static.py</code> با <bdi dir="rtl">۲۷۲۱</bdi> خط (آستانهٔ <bdi dir="rtl">۱۵۰۰</bdi>)</td><td align="right"><code dir="ltr">missingly/visualisation/static.py</code></td></tr>
<tr><td align="right">W4</td><td align="right">پیچیدگی سایکلووماتیک <bdi dir="rtl">۳۲</bdi> برای <code dir="ltr">_canonical_json</code> در <bdi dir="rtl">۷۱</bdi> خط</td><td align="right"><code dir="ltr">missingly/provenance.py:29</code></td></tr>
</tbody>
</table>

<h2 dir="rtl" align="right">۴. تصمیم‌ها (به ترتیب اولویت)</h2>

<ol dir="rtl" align="right">
<li><strong>انتقال کمک‌های مشترک به <code dir="ltr">_dtypes.py</code>.</strong> اکنون <code dir="ltr">hotdeck.py</code> (<code dir="ltr">hotdeck.py:64</code>) و <code dir="ltr">transformer.py</code> (<code dir="ltr">transformer.py:98-102</code>) کمک‌های خصوصی <code dir="ltr">impute.py</code> را وارد می‌کنند (<code dir="ltr">_normalize_missing</code>، <code dir="ltr">_restore_categorical_dtype</code>، <code dir="ltr">_fill_nan_with_col_means</code>، <code dir="ltr">_LEGACY_ENCODED</code>). با انتقال آن‌ها به لایهٔ dtype داخلی، وابستگی معکوس حذف و <code dir="ltr">impute.py</code> سبک‌تر می‌شود.</li>
<li><strong>شکستن <code dir="ltr">visualisation/static.py</code> بر اساس خانوادهٔ نمودارها</strong> — نمودارهای ماتریسی، نمودارهای خلاصه/درصدی و نمودارهای خاص (upset، مختصات موازی). نما (<bdi dir="ltr">facade</bdi>) <code dir="ltr">visualise.py</code> و <bdi dir="ltr">re-export</bdi>های عمومی دست‌نخورده می‌مانند، پس API عمومی جابه‌جا نمی‌شود.</li>
<li><strong>استخراج موتور MICE به <code dir="ltr">mice.py</code> فقط هنگامی که رفتار FCS قرار است تغییر کند.</strong> در غیر این صورت <code dir="ltr">impute_mice</code> با تست‌های هدف‌دار سر جای خود می‌ماند؛ شاخه‌های قابل جداسازی: کدگذاری هدف‌های زمانی، مسیر کدگذاری ordinal برای دسته‌ای‌ها، برازش Bayesian-ridge عددی و حلقهٔ FCS.</li>
<li><strong>جایگزینی زنجیرهٔ <code dir="ltr">if/elif</code> در <code dir="ltr">_canonical_json</code> با جدول <bdi dir="ltr">dispatch</bdi> از dtype به handler.</strong> این تابع خوداتکاست (بدون فراخوان ورودی)، پس تغییر آن کم‌هزینه است و تست‌های provenance موجود پوششش می‌دهند.</li>
</ol>

<p dir="rtl" align="right"><strong>قاعدهٔ ایمنی برای هر گره:</strong> تست‌های طلایی<sup id="fnref-golden-test"><a href="#fn-golden-test">۴</a></sup> زیر <code dir="ltr">tests/golden/</code> — از جمله اوراکل یخ‌زدهٔ <code dir="ltr">tests/golden/legacy_transformer.py</code> — باید پاس بمانند و مجموعه‌تست پروژه بعد از هر گره اجرا شود.</p>

<h2 dir="rtl" align="right">۵. دامنهٔ اجرای تصویب‌شده (<bdi dir="ltr">2026-12-12</bdi>)</h2>

<ul dir="rtl" align="right">
<li>موارد ۱ و ۲ برای اجرای فوری تصویب شدند: هر دو مکانیکی‌اند و تست‌های موجود پوشششان می‌دهد.</li>
<li>موارد ۳ و ۴ تا وجود یک دلیل مشخص به تعویق می‌مانند — برای مورد ۳ تغییر رفتار FCS و برای مورد ۴ تغییر در provenance.</li>
</ul>

<p dir="rtl" align="right"><strong>وضعیت اجرا و انتشار (۲۰۲۶-۱۲-۱۲):</strong> موارد ۱ و ۲ اجرا و در <code dir="ltr">main</code> ادغام شدند (<code dir="ltr">4bd06f6</code> و <code dir="ltr">193b219</code>/<code dir="ltr">034c87a</code>). در همین مسیر دو مانع از قبل موجود نیز رفع شد: قطعیت انتخاب اهداکننده در hot-deck وزنی برای tieهای مسافتی (<code dir="ltr">e41fa07</code>)، و ادغام فیکس هدف‌های زمانی برای sklearn 1.10 (<code dir="ltr">184ab7f</code>، #128) به‌همراه نرمال‌سازی تست وابسته به pandas (<code dir="ltr">903a95c</code>) و هم‌ترازی extras در release workflow (<code dir="ltr">fb3c48b</code>). CI کامل سبز شد و نسخهٔ <code dir="ltr">2.0.1</code> روی PyPI و GitHub Release منتشر شد (تگ <code dir="ltr">v2.0.1</code>). از یافته‌های تحلیل، هشدار اندازهٔ <code dir="ltr">static.py</code> با شکستن آن برطرف شد؛ پیچیدگی <code dir="ltr">impute_mice</code> و <code dir="ltr">_canonical_json</code> و اندازهٔ <code dir="ltr">impute.py</code> پابرجا هستند (موارد ۳ و ۴ همچنان به تعویق افتاده‌اند).</p>

<hr>

<p id="fn-static-analysis" dir="rtl" align="right"><strong>۱.</strong> <bdi dir="ltr">Static analysis</bdi> — بررسی کد منبع بدون اجرای آن. یافته‌ها سیگنال نگهداشت‌اند، نه اثبات نقص زمان اجرا. <a href="#fnref-static-analysis" aria-label="بازگشت به متن">↩</a></p>

<p id="fn-import-cycle" dir="rtl" align="right"><strong>۲.</strong> <bdi dir="ltr">Import cycle</bdi> — ماژول A ماژول B را وارد می‌کند و B نیز A را، به‌طور مستقیم یا غیرمستقیم؛ بنابراین نمی‌توانند مستقل بارگذاری یا بررسی شوند. این تحلیل هیچ‌کدام را در این بسته نیافت. <a href="#fnref-import-cycle" aria-label="بازگشت به متن">↩</a></p>

<p id="fn-cyclomatic-complexity" dir="rtl" align="right"><strong>۳.</strong> <bdi dir="ltr">Cyclomatic complexity</bdi> — تعداد مسیرهای مستقل یک تابع (تقریباً نقاط تصمیم به‌همراه یک). مقدار بالاتر، خواندن و تست کامل را سخت‌تر می‌کند. <a href="#fnref-cyclomatic-complexity" aria-label="بازگشت به متن">↩</a></p>

<p id="fn-golden-test" dir="rtl" align="right"><strong>۴.</strong> <bdi dir="ltr">Golden test</bdi> — تستی که خروجی یک پیاده‌سازی مرجع را میخکوب می‌کند؛ پس از ریفکتور، مقادیر ثبت‌شده باید همچنان مطابقت کنند. <a href="#fnref-golden-test" aria-label="بازگشت به متن">↩</a></p>
