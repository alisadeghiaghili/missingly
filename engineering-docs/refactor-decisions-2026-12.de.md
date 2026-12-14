# Refactoring-Entscheidungsprotokoll — missingly

**2026-12-12** · Status: Entscheidungen beschlossen; Ausführung noch nicht gestartet · Repository-Pin: `d4ab42a7c9a70c7f862da6d44272ca1c491ac82f` (sauberes Arbeitsverzeichnis)

[فارسی](refactor-decisions-2026-12.fa.md) | [English](refactor-decisions-2026-12.md) | **Deutsch**

## 1. Hintergrund

`missingly` (Version 2.0.0, Lizenz BUSL-1.1) ist ein Python-Paket zur Diagnose, Visualisierung und Imputation fehlender Werte in pandas-DataFrames. Am 2026-12-12 wurde seine Architektur mit Archify kartiert und eine statische Analyse<sup id="fnref-static-analysis"><a href="#fn-static-analysis">1</a></sup> auf dem gepinnten Commit ausgeführt. Dieses Protokoll hält die beschlossenen Refactoring-Entscheidungen fest, damit sie die Chat-Sitzung überdauern.

## 2. Architekturdiagramm

- Das interaktive Diagramm liegt unter [diagrams/missingly-architecture.html](diagrams/missingly-architecture.html); die editierbare Candidate-Datei ist `.archify/architecture-missingly-20261214-140000/candidate.json` (am 2026-12-14 für die Aufteilung in `mice.py` / `_model_impute.py` neu erzeugt; sie ersetzt die Candidate-Datei vom 2026-12-12 unter `.archify/architecture-missingly-20261212-142700/candidate.json`).
- Es zeigt 19 Komponenten und 31 Beziehungen in zwei Regionen — „Analyse & Visualisierung" und „Imputations-Engine" — plus die externen Abhängigkeiten `scikit-learn` und `matplotlib/seaborn` (+Plotly).
- Jede Komponente trägt Quellverweise; 39 Verweise wurden gegen Commit `35b3da3` verifiziert.
- Die Analyse-Workbench (Befunde, Atlas, AI-Aufgaben) liegt unter `.archify/code-analysis-missingly-20261212-150500/analysis/repo.analysis.html`.

<details>
<summary>Diagramm neu erzeugen</summary>

Der vollständige Befehl ist bei der Candidate-Datei erhalten; die Ausgabe wird auf den Diagrammpfad geschrieben:

```bash
node <archify>/bin/archify.mjs finalize architecture \
  .archify/architecture-missingly-20261214-140000/candidate.json \
  engineering-docs/diagrams/missingly-architecture.html \
  --repo-root . --quality showcase --json
```

</details>

## 3. Analysebefunde

Die Analyse lief auf dem Arbeitsverzeichnis mit dem Python-Adapter (pyright-parser, Python-3.14-Syntax) und fand 21 Befunde — 0 Fehler, 4 Warnungen, 17 Infos — ohne Import-Zyklen<sup id="fnref-import-cycle"><a href="#fn-import-cycle">2</a></sup>. Abdeckung: 36 Paketdateien analysiert, 110 Test-/Generierungsdateien nach Rolle ausgeschlossen; ausgeführte Regeln: `coupling/import-cycle`, `coupling/cycle`, `coupling/hub`, `coupling/concentration`, `coupling/internal-leak`, `complexity/function`. Grenzen: Es handelt sich um eine statische Analyse<sup id="fnref-static-analysis-2"><a href="#fn-static-analysis">1</a></sup> — keine Tests oder Laufzeitprüfungen wurden ausgeführt; 775 externe Symbole bleiben ungelöst (Drittanbieter-Bibliotheken); `docs-source`, `manual_tests` und `tools` liegen außerhalb des Diagramms.

| # | Befund | Fundstelle |
|---|---|---|
| W1 | `impute_mice` hat zyklomatische Komplexität<sup id="fnref-cyclomatic-complexity"><a href="#fn-cyclomatic-complexity">3</a></sup> 36 über 346 Zeilen | `missingly/impute.py:1678` |
| W2 | `impute.py` hat 3432 Zeilen (Schwelle 1500) | `missingly/impute.py` |
| W3 | `static.py` hat 2721 Zeilen (Schwelle 1500) | `missingly/visualisation/static.py` |
| W4 | `_canonical_json` hat zyklomatische Komplexität 32 über 71 Zeilen | `missingly/provenance.py:29` |

## 4. Entscheidungen (Prioritätsreihenfolge)

1. **Gemeinsame Helper nach `_dtypes.py` verschieben.** `hotdeck.py` (`hotdeck.py:64`) und `transformer.py` (`transformer.py:98-102`) importieren derzeit private Helper aus `impute.py` (`_normalize_missing`, `_restore_categorical_dtype`, `_fill_nan_with_col_means`, `_LEGACY_ENCODED`). Ihre Verschiebung in die interne Dtype-Schicht entfernt die umgekehrte Abhängigkeit und verkleinert `impute.py`.
2. **`visualisation/static.py` nach Diagrammfamilien aufteilen** — Matrix-Diagramme, Übersichts-/Prozent-Diagramme und Sonderdiagramme (Upset, parallele Koordinaten). Die Fassade `visualise.py` und die öffentlichen Re-Exports bleiben unverändert, die öffentliche API wandert also nicht.
3. **Die MICE-Engine nur bei geänderter FCS-Verhaltensweise nach `mice.py` extrahieren.** Andernfalls bleibt `impute_mice` mit gezielten Tests an Ort und Stelle; die trennbaren Zweige sind die Zeitziel-Kodierung, der ordinal-kodierte kategorielle Pfad, die numerische Bayesian-Ridge-Anpassung und die FCS-Schleife. *(Am 2026-12-12 als eigenständiger verhaltenssichernder Extrakt ausgeführt — siehe den Hinweis zu Punkt 3 im Statusbereich unten.)*
4. **Die if/elif-Kette in `_canonical_json` durch eine dtype→handler-Dispatch-Tabelle ersetzen.** Die Funktion ist in sich geschlossen (keine einghenden Aufrufer), die Änderung ist also billig und durch die bestehenden Provenance-Tests abgedeckt. *(Am 2026-12-12 nach Contract-Härtigung ausgeführt — siehe den Hinweis zu Punkt 4 im Statusbereich unten.)*

**Sicherheitsregel für jeden Schritt:** Die Golden-Tests<sup id="fnref-golden-test"><a href="#fn-golden-test">4</a></sup> unter `tests/golden/` — inklusive des eingefrorenen Oracles `tests/golden/legacy_transformer.py` — müssen weiter bestehen, und die Projektsuite läuft nach jedem Schritt.

## 5. Beschlossener Ausführungsumfang (2026-12-12)

- Punkte 1 und 2 sind jetzt zur Ausführung freigegeben: beide sind mechanisch und durch bestehende Tests abgedeckt.
- Punkte 3 und 4 bleiben bis zu einem konkreten Anlass zurückgestellt — für Punkt 3 eine FCS-Verhaltensänderung, für Punkt 4 eine Provenance-Änderung. *(Beide wurden anschließend am 2026-12-12 ausgeführt — Punkt 4 nach Contract-Härtigung und Punkt 3 als verhaltenssichernder Extrakt; siehe unten.)*

**Ausführungs- und Release-Status (2026-12-12):** Punkte 1 und 2 wurden ausgeführt und nach `main` gemergt (`4bd06f6` und `193b219`/`034c87a`). Auf demselben Weg wurden zwei vorbestehende Blocker behoben: deterministische Geber-Auswahl im gewichteten Hot-Deck bei Distanz-Gleichständen (`e41fa07`) sowie das Mergen des Zeitziel-Fixes für sklearn 1.10 (`184ab7f`, #128) nebst pandas-versionsrobuster Test-Normalisierung (`903a95c`) und Angleichung der Extras im Release-Workflow (`fb3c48b`). Die komplette CI-Matrix wurde grün und Version `2.0.1` auf PyPI sowie als GitHub Release veröffentlicht (Tag `v2.0.1`). Von den Analysebefunden ist die Warnung zur Größe von `static.py` durch die Aufteilung erledigt; die Komplexitätswarnung für `_canonical_json` ist durch den Dispatch-Tabellen-Refactor erledigt; die Größe von `impute.py` ist durch den MICE-Extrakt reduziert worden und die Komplexitätswarnung für `impute_mice` wandert mit der Engine nach `mice.py` (Punkt 3 ausgeführt).

**Punkt 4 Ausführung (2026-12-12):** Punkt 4 wurde vor der Ausführung neu geprüft; der Contract wurde zuerst gehärtet, damit der Refactor verifizierbar ist. Die Provenance-Tests prüften nur exakte Typen, also wurden zwei Lücken geschlossen: `pd.NaT`, numpy-Ganzzahl-/Bool-Skalare und Unterklassen unterstützter Typen sind jetzt abgedeckt (eine `datetime`-Unterklasse muss den `datetime`-Zweig treffen, und ein `namedtuple` muss sich als Tuple kanonisieren). Die if/elif-Kette wurde dann durch eine geordnete `(predicate, encoder)`-Dispatch-Tabelle ersetzt, die das vorhandene `_dtypes.classify_column`-Idiom wiederverwendet. Der `pd.NA`/`pd.NaT`-Identitäts-Check und der abschließende `pd.isna`-Auffänger bleiben außerhalb der Tabelle erhalten, und die Encoder-Reihenfolge erhält die Unterklassen-Hierarchie (`pd.Timestamp` vor `datetime`, `datetime` vor `date`). Der Refactor ist durch direkten Vergleich verhaltenssichernd: die `dataframe_fingerprint`-Digests für einen repräsentativen Frame, mit und ohne Operation-Kontext, sind vor und nach der Änderung byte-identisch, und die Suite ist grün. Der W4-Komplexitätsbefund ist erledigt — ruff meldet für `provenance.py` jetzt null `C901`-, `PLR0911`- und `PLR0912`-Befunde.

**Punkt 3 Ausführung (2026-12-12):** Die MICE-Engine wurde als verhaltenssichernder Refactor in ein neues `missingly/mice.py` extrahiert, ohne auf eine FCS-Verhaltensänderung zu warten. Die Engine — `impute_mice` und ihre privaten Helper (`_mice_model_failure`, `_run_mice_with_history`, `_drop_boolean_bounds`, `_fill_categorical_gaps`, `_chain_seeds`, `_mice_impute_array`, `_mice_conditional_model_contract` sowie die MICE-eigenen Validatoren `_validate_visit_sequence`, `_validate_bounds_intervals`, `_is_real_number`) — liegt jetzt in `mice.py`. Das kategorielle Ordinal-Encoding-Paar (`_split_encode`, `_decode`) und die gemeinsamen Ausführungsguards (`_resolve_strict_mode`, `_warn_if_large`) wurden in ein neues `missingly/_impute_helpers.py` verschoben, damit `impute.py` und `mice.py` sie ohne Import-Zyklus nutzen können. `impute.py` exportiert `impute_mice` und `_fill_categorical_gaps` erneut, damit die historischen `missingly.impute`-Importpfade weiter funktionieren. Der Refactor ist verhaltenssichernd: `impute.py` schrumpfte von 3432 auf 2364 Zeilen und die komplette Suite (3863 Tests, inklusive der MICE-Golden-Fixtures) ist grün. Ruff verschob die passenden Schulden mit dem Code — `impute.py` C901, E501 und UP006 sanken alle, und die modernisierten Typ-Hints in `mice.py` beseitigten deren UP006/UP035 — und die Baseline wurde aktualisiert. W1 (die `impute_mice`-Komplexität) wandert statt sich zu erledigen (die Funktion ist unverändert, jetzt in `mice.py:533`), und W2 (die `impute.py`-Größe) ist reduziert, aber `impute.py` liegt weiterhin über der 1500-Zeilen-Schwelle.

## 6. Nachfolgereview und Komplexitätsdurchsicht (2026-12-14)

**Nachfolgereview (2026-12-14):** Eine frische Archify-Analyse des refaktorierten Baums fand 19 Befunde — 0 Fehler, 3 Warnungen, 16 Infos: W1 (`impute_mice` mit zyklopatischer Komplexität 36, jetzt in `mice.py`), W2 (`impute.py` mit 2373 Zeilen), eine neue `coupling/concentration`-Warnung (das Paket `missingly` hält 76 % der analysierten Quellzeilen) und 16 Info-Signale zu Komplexität/Verschachtelung über die Module; W3 und W4 wurden als behoben bestätigt. Alle drei Nachfolgerichtungen wurden gebilligt — das Review selbst, die Reduktion der Info-Komplexität und die vollständige Auflösung von W1 und W2 — unter der Auflage, dass nichts Notwendiges oder Noch-zu-Implementierendes gelöscht wird: Jede Änderung ist eine verhaltenssichernde Umorganisation.

**W2-Ausführung (2026-12-14, `4262386`):** Die modellbasierten Imputer wurden in ein neues `missingly/_model_impute.py` extrahiert: `impute_logreg`, `impute_polyreg`, `impute_polr`, `impute_rf`, `impute_gb` und ihre gemeinsamen Helper (`_encode_feature_pair`, `_encode_features`, `_fill_feature_matrix`, `_temporal_target_codes`, `_assign_labels`, `_ordinal_target_categories`, `_is_nan_scalar`, `_missing_to_nan`, `_impute_column_by_column`, `_warn_unsupported_incomplete`). `impute.py` exportiert jeden verschobenen Namen erneut, damit die historischen `missingly.impute`-Importpfade weiter funktionieren, und `_LEGACY_CONDITIONAL` zog neben `_LEGACY_ENCODED` nach `_dtypes.py`. `impute.py` schrumpfte von 2373 auf 1186 Zeilen — W2 aufgelöst. Drei Testdateien, die Estimator-Klassen auf `missingly.impute` monkeypatchten, patchen jetzt stattdessen `missingly._model_impute`.

**W1-Ausführung (2026-12-14, `810a85d`):** `impute_mice` wurde aufgeteilt, indem die Validierung seiner Ausführungssteuerung (`_resolve_imputation_mask`, `_validate_predictor_matrix`, `_resolve_bounds`, `_require_observed_targets`) und seine `return_result`-Zusammenstellung (`_build_imputation_result`) in benannte Helper ausgegliedert wurden; Validierungsreihenfolge, Ausnahmetypen und Meldungen sind unverändert. Der ruff-`C901`-Befund für `mice.py` (Komplexität 28 nach seinem Zähler) ist weg — W1 aufgelöst.

**Info-Durchsicht (2026-12-14):** Alle 16 Info-Befunde wurden mit derselben verhaltenssichernden Methode reduziert (`a7a5f4c`, `e7171f6`, `9db4e9d`, `dca3f1b`): die `mi_contracts`-Validatoren und die opaque-Spaltenaufteilung des Transformers; die statsmodels-Backend-/Fallback-Blöcke von polr und der gemeinsame nominelle Zielspalten-Helper (auch von polyreg genutzt), die Initialisierungs-/Featureauswahl-/Grenzwert-Helper der MICE-History-Schleife, die Methodenaufösung und die methodebasierte Füllung von `impute_ts` sowie die Seed-/Spec-Validierung von `simulate_mixed`; die Signifikanzmaske der Plotly-Heatmap (vektorisert zu identischem Ergebnis), die UpSet-Empty-State-/Kombinationszählungs-/Panel-Trace-Helper, die Signifikanzmaske der matplotlib-Heatmap und die Spaltenauflösung/Zeilenzeichnung von `miss_impute_compare`; die Gower-Helfer für numerische Bereiche und Paardistanz; die Maskierungs-/Scoring-/Finalisierungs-Helfer des Vergleichs; sowie die Argu-/Datenvalidierung und die Chi-Quadrat-Akkumulation von Little's MCAR.

**Abschließende Verifizierung (2026-12-14):** Ein frischer Archify-Lauf meldet 1 Befund — 0 Fehler, 1 Warnung, 0 Infos. Die verbleibende Warnung ist die `coupling/concentration`-Tatsache, dass das Paket `missingly` 76 % der analysierten Quellzeilen hält; sie wird mit Begründung akzeptiert: `missingly` ist das einzige Produktionspaket des Projekts, der Anteil ist eine statische Tatsache über ein Einzelpaket-Projekt statt der Beweis, dass ein Modul geteilt werden müsste, und die Befunde zur Dateigröße, die die früheren Aufteilungen begründeten, sind alle aufgelöst. Qualitäts-Gates: Die komplette Suite ist grün (3863 bestanden, 6 übersprungen, inklusive der Golden-Tests und der MICE-Fixtures), mypy ist über 39 Dateien sauber, und der ruff-Ratchet ist mit der aktualisierten Baseline grün (Gesamtschulden gesunken).

**Veröffentlichung (2026-12-14):** Die komplette CI-Matrix wurde grün und Version `2.0.2` wurde auf PyPI und als GitHub Release (Tag `v2.0.2`) veröffentlicht. Die Veröffentlichung enthält die unter `2.0.2` im Changelog gelisteten Änderungen — alles interne Refaktorisierung ohne Änderung der öffentlichen API — auf Basis von `2.0.1`.

---

<p id="fn-static-analysis" dir="ltr" align="left"><strong>1.</strong> <bdi>Static analysis</bdi> — Untersuchung des Quellcodes ohne seine Ausführung. Befunde sind Wartungssignale, kein Beweis für Laufzeitfehler. <a href="#fnref-static-analysis" aria-label="Zurück zum Text">↩</a></p>

<p id="fn-import-cycle" dir="ltr" align="left"><strong>2.</strong> <bdi>Import cycle</bdi> — Modul A importiert Modul B und B importiert A, direkt oder transitiv, sodass sie nicht unabhängig geladen oder begründet werden können. Die Analyse fand in diesem Paket keinen. <a href="#fnref-import-cycle" aria-label="Zurück zum Text">↩</a></p>

<p id="fn-cyclomatic-complexity" dir="ltr" align="left"><strong>3.</strong> <bdi>Cyclomatic complexity</bdi> — die Zahl der unabhängigen Pfade durch eine Funktion (grob: Verzweigungspunkte plus eins). Höhere Werte erschweren das Lesen und vollständige Testen. <a href="#fnref-cyclomatic-complexity" aria-label="Zurück zum Text">↩</a></p>

<p id="fn-golden-test" dir="ltr" align="left"><strong>4.</strong> <bdi>Golden test</bdi> — ein Test, der die Ausgabe einer Referenzimplementierung festschreibt; nach einem Refactoring müssen die aufgezeichneten Werte weiterhin übereinstimmen. <a href="#fnref-golden-test" aria-label="Zurück zum Text">↩</a></p>
