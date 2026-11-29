# Clustering Algorithms Benchmark (ClustBench + Dashboard)

بنجمارك لخوارزميات الـ clustering من قائمة الأستاذ (القسم الأول)، يشتغل على داتا
**ClustBench** (Gagolewski, SoftwareX 2022)، ويطلّع داشبورد HTML للنتائج.

## التشغيل على GitHub Actions (بدون ما يلمس الماك)

```bash
cd ~/Downloads/clustering_benchmark
bash github_run.sh          # يرفع المشروع ويشغّل البنجمارك على 20 سيرفر بالتوازي
bash github_results.sh      # ينطر لحد ما يخلص، وينزّل النتائج، ويفتح الداشبورد
```

- أول مرة ينزّل GitHub CLI (`gh`) بـ Homebrew، ويفتح المتصفح حتى تسجلين دخول.
- يسوي repo عامة باسم `clustering-benchmark`. الدقائق مجانية للـ repos العامة.
- البنجمارك يتقسم على 20 جزء، كل جزء على سيرفر بيه 4 أنوية. بالأخير job
  ثانية تدمج النتائج وتسوي الداشبورد.
- تكدرين تتابعين التقدم من تبويب **Actions** بالـ repo.
- حد وقت مختلف: `bash github_run.sh 120`.

## التشغيل ويا PyCharm

```bash
cd ~/Downloads/clustering_benchmark
bash start.sh
```

`start.sh` يسوي `.venv` وينزّل المكتبات، وبعدين يفتح المشروع بـ PyCharm. بعدها
اختاري من قائمة التشغيل (يم زر ▶ فوگ) وحدة من هذني:

| Run config | شنو يسوي |
|---|---|
| 1 - Quick test | 3 datasets صغيرة، حتى تتأكدين كلشي شغّال |
| 2 - Fast benchmark | حد الوقت 120 ثانية، datasets لحد 2500 نقطة، 30 epoch للنماذج العميقة |
| 3 - Full benchmark | التشغيل الكامل بالإعدادات اللي بـ `config.py` |
| 4 - Rebuild dashboard | يعيد بناء الداشبورد بس |

- الشغل يمشي **بالتوازي**: عدد الـ workers = عدد الأنوية ناقص 2، يعني 6 على M1.
  تكدرين تغيرينه بـ `--workers N`.
- الداشبورد يتسوى تلقائياً بالأخير: `results/dashboard.html`.

بدون PyCharm تكدرين تشغلينه من التيرمنال مباشرة:
`.venv/bin/python run_benchmark.py --quick` (أو `--fast` أو بدون أي خيار للتشغيل الكامل).

- أول تشغيل ينزّل داتا ClustBench تلقائياً (git clone، وإذا ما متوفر يجرب zip).
- كل نتيجة تنكتب بـ `results/results.csv` أول بأول. إذا انقطع التشغيل، شغّليه مرة
  ثانية ويكمّل من وين ما وكف.
- قبل التشغيل الكامل امسحي `results/` إذا بيها نتائج تجربة الـ `--quick`.
- إذا مكتبة ما نزلت (مثلاً `scikit-learn-extra`)، الخوارزمية المرتبطة بيها تنكتب
  `library_missing` وباقي البنجمارك يكمّل عادي.

## الإعدادات (`config.py`)

| الإعداد | الافتراضي | المعنى |
|---|---|---|
| `BATTERIES` | wut, graves, fcps, sipu, uci, other | مجموعات الداتا من ClustBench |
| `MAX_N` | 5000 | أي dataset أكبر يتخطّاه |
| `TIME_LIMIT_SEC` | 300 | أقصى وقت لكل خوارزمية على كل dataset |
| `DEEP_*_EPOCHS` | 50 / 50 | epochs للنماذج العميقة (DEC و IDEC و VaDE و DKM) |
| `ADD_COMMON_SCORE` | True | ARI موحّد لكل الخوارزميات حتى ينرتبون على نفس المقياس |

## المنهجية

- **88 خوارزمية** بعد شيل 3 مكررات: BIRCH بالاسم الكامل، CLIQUE Grid، Leidenalg.
- **51 تشتغل** لأن إلها تطبيق جاهز بمكتبة. الـ **37** الباقية ما تشتغل، والسبب
  مكتوب بالداشبورد وبالأمر `--list`. ماكو شي مكتوب من الصفر.
- كل خوارزمية تنقيّم **بالمقاييس المكتوبة يمها بقائمة الأستاذ**، وفوگها:
  - **Runtime**: وقت الـ fit بالثواني، بدون وقت تحميل المكتبات.
  - **Memory**: ذروة الذاكرة بالـ MB (tracemalloc).
  - **ARI_common**: ARI موحّد لكل الخوارزميات حتى نقدر نرتّبهم كلهم سوه.
- المقاييس الخارجية (ARI و NMI و ACC و F1) تمشي على منهجية ClustBench: نقاط الـ noise
  بالمرجع ما تنحسب، وناخذ أحسن نتيجة من بين الـ reference partitions اللي إلها نفس k.
- الخوارزميات اللي تحتاج k تاخذ k الحقيقي. الخوارزميات اللي ما تحتاجه (DBSCAN و
  HDBSCAN و OPTICS و Mean Shift و AP والـ graph) **ما ينطوها k**.
- الـ hyper-parameters هي الافتراضية مال المكتبات، أو قواعد بسيطة تعتمد على الداتا
  نفسها (مثل eps مال DBSCAN من الـ knee مال k-distance). ماكو أي tuning على الـ labels.
- الخوارزميات الـ graph-based تشتغل على k-NN graph (k=10) متناظر.
- **ملاحظة:** Bayesian GMM و Variational GMM بـ scikit-learn هم نفس الكلاس
  (`BayesianGaussianMixture`)، فنتائجهم تطلع متطابقة.

## الملفات

```
config.py          الإعدادات
data.py            تنزيل وتحميل داتا ClustBench
algorithms.py      سجل الخوارزميات + سبب أي خوارزمية ما تشتغل
metrics.py         كل المقاييس
run_benchmark.py   التشغيل (process منفصل لكل run + time limit + resume)
make_dashboard.py  الداشبورد
results/           results.csv, catalog.json, dashboard.html
```
