# Refactoring-Entscheidungsprotokoll — missingly

**2026-12-12** · Status: Entscheidungen beschlossen; Ausführung noch nicht gestartet · Repository-Pin: `d4ab42a7c9a70c7f862da6d44272ca1c491ac82f` (sauberes Arbeitsverzeichnis)

[فارسی](refactor-decisions-2026-12.fa.md) | [English](refactor-decisions-2026-12.md) | **Deutsch**

## 1. Hintergrund

`missingly` (Version 2.0.0, Lizenz BUSL-1.1) ist ein Python-Paket zur Diagnose, Visualisierung und Imputation fehlender Werte in pandas-DataFrames. Am 2026-12-12 wurde seine Architektur mit Archify kartiert und eine statische Analyse<sup id="fnref-static-analysis"><a href="#fn-static-analysis">1</a></sup> auf dem gepinnten Commit ausgeführt. Dieses Protokoll hält die beschlossenen Refactoring-Entscheidungen fest, damit sie die Chat-Sitzung überdauern.

## 2. Architekturdiagramm

- Das interaktive Diagramm liegt unter [diagrams/missingly-architecture.html](diagrams/missingly-architecture.html); die editierbare Candidate-Datei ist `.archify/architecture-missingly-20261212-142700/candidate.json`.
- Es zeigt 17 Komponenten und 30 Beziehungen in zwei Regionen — „Analyse & Visualisierung" und „Imputations-Engine" — plus die externen Abhängigkeiten `scikit-learn` und `matplotlib/seaborn` (+Plotly).
- Jede Komponente trägt Quellverweise; 35 Verweise wurden gegen den gepinnten Commit verifiziert.
- Die Analyse-Workbench (Befunde, Atlas, AI-Aufgaben) liegt unter `.archify/code-analysis-missingly-20261212-150500/analysis/repo.analysis.html`.

<details>
<summary>Diagramm neu erzeugen</summary>

Der vollständige Befehl ist bei der Candidate-Datei erhalten; die Ausgabe wird auf den Diagrammpfad geschrieben:

```bash
node <archify>/bin/archify.mjs finalize architecture \
  .archify/architecture-missingly-20261212-142700/candidate.json \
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
3. **Die MICE-Engine nur bei geänderter FCS-Verhaltensweise nach `mice.py` extrahieren.** Andernfalls bleibt `impute_mice` mit gezielten Tests an Ort und Stelle; die trennbaren Zweige sind die Zeitziel-Kodierung, der ordinal-kodierte kategorielle Pfad, die numerische Bayesian-Ridge-Anpassung und die FCS-Schleife.
4. **Die if/elif-Kette in `_canonical_json` durch eine dtype→handler-Dispatch-Tabelle ersetzen.** Die Funktion ist in sich geschlossen (keine einghenden Aufrufer), die Änderung ist also billig und durch die bestehenden Provenance-Tests abgedeckt.

**Sicherheitsregel für jeden Schritt:** Die Golden-Tests<sup id="fnref-golden-test"><a href="#fn-golden-test">4</a></sup> unter `tests/golden/` — inklusive des eingefrorenen Oracles `tests/golden/legacy_transformer.py` — müssen weiter bestehen, und die Projektsuite läuft nach jedem Schritt.

## 5. Beschlossener Ausführungsumfang (2026-12-12)

- Punkte 1 und 2 sind jetzt zur Ausführung freigegeben: beide sind mechanisch und durch bestehende Tests abgedeckt.
- Punkte 3 und 4 bleiben bis zu einem konkreten Anlass zurückgestellt — für Punkt 3 eine FCS-Verhaltensänderung, für Punkt 4 eine Provenance-Änderung.

**Ausführungs- und Release-Status (2026-12-12):** Punkte 1 und 2 wurden ausgeführt und nach `main` gemergt (`4bd06f6` und `193b219`/`034c87a`). Auf demselben Weg wurden zwei vorbestehende Blocker behoben: deterministische Geber-Auswahl im gewichteten Hot-Deck bei Distanz-Gleichständen (`e41fa07`) sowie das Mergen des Zeitziel-Fixes für sklearn 1.10 (`184ab7f`, #128) nebst pandas-versionsrobuster Test-Normalisierung (`903a95c`) und Angleichung der Extras im Release-Workflow (`fb3c48b`). Die komplette CI-Matrix wurde grün und Version `2.0.1` auf PyPI sowie als GitHub Release veröffentlicht (Tag `v2.0.1`). Von den Analysebefunden ist die Warnung zur Größe von `static.py` durch die Aufteilung erledigt; die Komplexitätswarnungen für `impute_mice` und `_canonical_json` sowie die Größe von `impute.py` bleiben (Punkte 3 und 4 bleiben zurückgestellt).

---

<p id="fn-static-analysis" dir="ltr" align="left"><strong>1.</strong> <bdi>Static analysis</bdi> — Untersuchung des Quellcodes ohne seine Ausführung. Befunde sind Wartungssignale, kein Beweis für Laufzeitfehler. <a href="#fnref-static-analysis" aria-label="Zurück zum Text">↩</a></p>

<p id="fn-import-cycle" dir="ltr" align="left"><strong>2.</strong> <bdi>Import cycle</bdi> — Modul A importiert Modul B und B importiert A, direkt oder transitiv, sodass sie nicht unabhängig geladen oder begründet werden können. Die Analyse fand in diesem Paket keinen. <a href="#fnref-import-cycle" aria-label="Zurück zum Text">↩</a></p>

<p id="fn-cyclomatic-complexity" dir="ltr" align="left"><strong>3.</strong> <bdi>Cyclomatic complexity</bdi> — die Zahl der unabhängigen Pfade durch eine Funktion (grob: Verzweigungspunkte plus eins). Höhere Werte erschweren das Lesen und vollständige Testen. <a href="#fnref-cyclomatic-complexity" aria-label="Zurück zum Text">↩</a></p>

<p id="fn-golden-test" dir="ltr" align="left"><strong>4.</strong> <bdi>Golden test</bdi> — ein Test, der die Ausgabe einer Referenzimplementierung festschreibt; nach einem Refactoring müssen die aufgezeichneten Werte weiterhin übereinstimmen. <a href="#fnref-golden-test" aria-label="Zurück zum Text">↩</a></p>
