# Semestrálna práca

Návrh a implementácia znovupoužiteľného objektovo orientovaného pipeline v Pythone, ktorý načíta surové dáta, overí ich kvalitu, upraví ich a natrénuje regresné modely na predikciu veličiny.

## Téma práce

Navrhnutý pipeline je riadený konfiguračnými súbormi YAML, takže vstupné stĺpce, predspracovanie, modely a mriežku hyperparametrov možno meniť bez zásahu do kódu.

Riešená úloha je regresia. Dátová sada obsahuje 768 záznamov a 24 stĺpcov: 20 vstupných príznakov (geometria miešaného reaktora, parametre miešadiel a otáčky rpm) a 4 cieľové veličiny. Predikovanou veličinou je medián turbulentnej disipácie epsilon_p50, ktorý sa pohybuje v rozsahu od 4 * 10^(-4) do 0,73 [Stirred reactor dataset](https://www.kaggle.com/datasets/novalabs/stirred-reactor-cfd-ml-dataset).

Porovnávajú sa tri modely:

- MeanBaselineModel: referenčný model, ktorý predikuje priemer cieľovej veličiny.
- LogLogLinearModel: lineárna regresia v log-log tvare (mocninový zákon).
- GradientBoostingModel: gradient boosting s ladením hyperparametrov.

## Štruktúra projektu

### Strom priečinkov
```bash
.
├── config
├── data
├── docs
│   └── api
├── report
│   ├── eda
│   ├── evaluation
│   ├── figures
│   │   ├── eda
│   │   ├── evaluation
│   │   └── preprocessing
│   └── preprocessing
├── src
│   ├── data_handling
│   ├── evaluation
│   ├── models
│   ├── utils
│   └── visualisation
├── tests
├── LICENSE
├── mkdocs.yml
├── README.md
└── requirements.txt
```

### Popis priečinkov

- `src/`: zdrojové kódy. `main.py` je vstupný bod, `base.py` obsahuje spoločného predka krokov pipeline.
  - `data_handling/`: načítanie dát, EDA a predspracovanie.
  - `models/`: regresné modely.
  - `evaluation/`: ladenie hyperparametrov, krížová validácia a metriky.
  - `visualisation/`: tvorba grafov.
  - `utils/`: správa konfigurácie.
- `config/`: konfiguračné súbory YAML. Viac v časti **Konfigurácia**.
- `data/`: vstupná dátová sada (`training_data_set.csv`).
- `tests/`: testy funkčnosti modulov v `src/`. Viac v časti **Testy**.
- `report/`: výsledky vo formáte JSON a grafy (PDF).
- `docs/`: dokumentácia projektu (MkDocs).

## Inštalácia a spustenie

Naklonujete repozitár:
```bash
git clone https://github.com/IvanSkvarka/Semestralna_praca_OOP_UI.git
cd Semestralna_praca_OOP_UI
```

> [!TIP]
> Pre izolované závislosti vytvorte virtuálne prostredie (virtual environment):
> ```bash
> python -m venv ./.venv
> source .venv/bin/activate # pre Windows: .venv\Scripts\activate
> ```

Nainštalujte závislosti (Python 3.11 alebo novší):
```bash
pip install -r requirements.txt
```

> [!WARNING]
> **Special Requirements:** Pri nastavení `use_tex: true` v `config/visualization.yaml` musí byť nainštalovaný `LaTeX` aj balík `cm-super`, inak vykresľovanie zlyhá. Predvolene je `use_tex: false` a LaTeX nie je potrebný.

> [!TIP]
> **Konfigurácia projektu:** Projekt je spustiteľný s prednastavenou konfiguráciou. Pre vlastné experimenty alebo iný dataset upravte konfiguráciu (časť **Konfigurácia**).

Pipeline spustite z koreňového adresára projektu:
```bash
python src/main.py
```

Výsledky sa uložia do `report/`.

Dokumentáciu spustíte z koreňového adresára príkazom:
```bash
mkdocs serve
```

## Konfigurácia

Všetky nastavenia sú v priečinku `config/`. `ConfigManager` načíta každý súbor pod jeho menom bez prípony a k hodnotám sa pristupuje bodkovou notáciou, napríklad `cfg["pipeline.tuning.n_splits"]`.
 
| Súbor | Obsah |
|---|---|
| `settings.yaml` | Cesty k dátam (`paths.raw_data`) a výstupom (`paths.output_dir`, `paths.figures_dir`). |
| `data.yaml` | Zoznam vstupných príznakov (`feature_columns`) a cieľových veličín (`target_columns`). Ak je `feature_columns` prázdne, použijú sa všetky stĺpce okrem cieľových. |
| `pipeline.yaml` | Nastavenia jednotlivých krokov: EDA, predspracovanie, vyhodnotenie a ladenie hyperparametrov. |
| `visualization.yaml` | Vzhľad grafov: export, DPI, šírka, písmo, `use_tex`. |
| `dictionary.yaml` | Názvy, symboly a jednotky stĺpcov pre popisy osí v grafoch. |
 
Najdôležitejšie kľúče v `pipeline.yaml`:
 
- `random_state`: seed pre reprodukovateľnosť.
- `eda`: metóda a prah korelácie (`correlation_method`, `correlation_threshold`), násobok IQR (`iqr_multiplier`).
- `preprocessing`:
  - `target`: predikovaná veličina.
  - `group_columns`: stĺpce, ktoré určujú geometrickú rodinu pre `GroupKFold`.
  - `log_target`, `log_features`: logaritmovanie cieľa a vybraných príznakov.
  - `drop_duplicates`, `drop_constant_columns`: čistenie dát.
- `evaluation.n_splits`: počet vonkajších zložení krížovej validácie.
- `tuning`: počet vnútorných zložení (`n_splits`), metrika (`scoring`), počet paralelných procesov (`n_jobs`) a mriežky hyperparametrov (`param_grids`) podľa mena modelu.
Každý krok má prepínače `save_reports` a `generate_plots`, ktoré zapínajú ukladanie JSON reportov a grafov.
 
Mriežka sa zadáva pod menom triedy modelu. Model bez mriežky sa vyhodnotí bez ladenia:
```yaml
tuning:
  param_grids:
    GradientBoostingModel:
      n_estimators: [200, 300]
      learning_rate: [0.01, 0.05, 0.1]
```
## Princípy OOP

### Abstrakcia

Spoločné rozhrania definujú abstraktné triedy (`ABC`), z ktorých sa nedá vytvoriť inštancia:
 
- `BasePipelineComponent` predpisuje každému kroku metódu `run()`. Krok sa preto spúšťa vždy rovnako bez ohľadu na to, čo vnútri robí.
- `BaseModel` predpisuje modelom metódy `fit()` a `predict()`.
- `BaseConfigManager` predpisuje `load_config()` a `get_param()`. Formát súborov (YAML) rieši až konkrétna trieda `ConfigManager`.

### Dedičnosť
```bash
BaseConfigManager
└── ConfigManager

BasePipelineComponent
├── DataLoader
├── EDAnalyzer
├── Preprocessor
├── HyperparameterTuner
├── Evaluator
├── BaseVisualizer
│   ├── EDAVisualizer
│   ├── PreprocessorVisualizer
│   └── EvaluationVisualizer
└── BaseModel   (spolu so sklearn BaseEstimator, RegressorMixin)
    ├── MeanBaselineModel
    ├── LogLogLinearModel
    └── GradientBoostingModel
```

Spoločný kód je v predkoch. `BaseVisualiser` obsahuje nastavenie štýlu, tvorbu mriežky grafov, popisy osí a ukladanie, a potomkovia pridávajú iba svoje typy grafov. `BaseModel` využíva viacnásobnú dedičnosť: od scikit-learn preberá `get_params()`, `set_params()` a `score()`, vďaka čomu modely fungujú s `clone()` a `GridSearchCV`.

### Polymorfizmus

- `Evaluator` pracuje so všetkými modelmi cez rovnaké rozhranie `fit()` / `predict()` a nerozlišuje, ktorý model práve vyhodnocuje. Rovnako spracuje aj `GridSearchCV`, ktorý toto rozhranie tiež má.
- Každý krok pipeline sa dá zavolať ako funkcia (`eda_analyzer(df)`), pretože `__call__` v `BasePipelineComponent` volá konkrétnu implementáciu `run()`.

### Zapuzdrenie

- Vnútorný stav je v atribútoch s podčiarkovníkom (`_data`, `_basic_stats`, `_model`…).
- Navonok sú výsledky dostupné iba cez vlastnosti (`@property`) určené len na čítanie, napríklad `EDAnalyzer.basic_stats` alebo `Evaluator.comparison_table`.
- Ak sa vlastnosť číta pred spustením kroku, vyvolá `RuntimeError` so správou, čo treba urobiť. Modely podobne odmietnu `predict()` pred `fit()`.

### Iné:

\- **Vkladanie závislostí (Dependency Injection):** každý komponent dostane `ConfigManager` v konštruktore a sám si konfiguráciu nenačítava. V testoch sa preto dá podstrčiť testovacia konfigurácia.
- **Šablónová metóda (Template Method):** `BaseVisualiser._plot_grid()` určuje postup kreslenia (mriežka, popisy, uloženie) a konkrétny graf sa doplní ako funkcia. `BaseModel.run()` vždy volá `fit()` a potom `predict()`, ktoré dopĺňajú potomkovia.
- **Stratégia (Strategy):** `Metrics` vyberá sadu metrík podľa toho, či je cieľ na log10 škále. Modely sú zameniteľné stratégie, ktoré `Evaluator` porovnáva.
- **Preťaženie operátorov:** `ConfigManager` podporuje `cfg["a.b"]` a `"a.b" in cfg` (`__getitem__`, `__contains__`), `DataLoader` podporuje `len(loader)` a `loader["rpm"]` (`__len__`, `__getitem__`). Komponenty majú čitateľný `__repr__`.
- **Prepísanie metódy:** `PreprocessorVisualiser._build_label()` prepisuje metódu predka tak, aby logaritmované stĺpce mali v popise osi `log₁₀`. Pre ostatné stĺpce volá `super()._build_label()`.

### Tok dát
```
DataLoader -> EDAnalyzer -> Preprocessor -> HyperparameterTuner -> Evaluator
```
 
1. `DataLoader` načíta CSV a overí, že obsahuje nakonfigurované stĺpce.
2. `EDAnalyzer` analyzuje surové dáta.
3. `Preprocessor` vráti príznaky `X`, cieľ `y` a skupiny `groups`.
4. `HyperparameterTuner` obalí modely s mriežkou do `GridSearchCV`.
5. `Evaluator` ich porovná krížovou validáciou a uloží výsledky.

## Metodika

1. Analýza dát (EDA). EDAnalyzer vypočíta popisné štatistiky, počet chýbajúcich hodnôt a duplicít, konštantné stĺpce, korelácie (Pearson, prah 0,85) a odľahlé hodnoty metódou IQR (násobok 1,5 kvartilov). Odhalí napríklad konštantné stĺpce alebo duplicitné riadky.

2. Predspracovanie. Preprocessor odstráni duplicity a konštantné stĺpce. Vybraný cieľ a príznaky sa logaritmujú (log10), pretože pre veličiny meniace sa v rádoch a fyzikálne vzťahy majú mocninový charakter. Model teda pracuje s log10 hodnotou cieľa.

3. Skupiny a delenie dát. Záznamy patria do geometrických rodín, určených kombináciou parametrov. Riadky jednej rodiny sú si veľmi podobné, takže pri náhodnom delení by sa rodina dostala do trénovacej aj testovacej časti a skóre by bolo nadhodnotené. Preto sa používa GroupKFold. Rodina je vždy celá buď v trénovacej, alebo v testovacej časti.

4. Vnorená krížová validácia.

- Vonkajšia slučka: GroupKFold s `n` zloženiami meria výkon na dátach, ktoré model nevidel.
- Vnútorná slučka: GridSearchCV s GroupKFold (`m` zložení) volí hyperparametre iba z trénovacej časti vonkajšieho zloženia, takže testovacie dáta neovplyvnia výber.
- Hľadá sa najnižšie RMSE (`neg_root_mean_squared_error`) a po výbere sa model znova natrénuje na celej trénovacej časti.

5. Hyperparametre Gradient Boostingu. Mriežka cez všetky zadané kombinácie: `n_estimators`, `learning_rate`, `max_depth`, `min_samples_leaf`, `subsample`. Ostatné modely sa neladia.

6. Metriky. Na log10 škále sa počíta R2, RMSE a MAE, na pôvodnej škále RMSE a MAE (po spätnej transformácii 10^x). Hodnotia sa predikcie zo všetkých zložení dokopy, priemer a smerodajná odchýlka cez zloženia. Modely sa radia podľa R2 na log10 škále.

## Testy
Testy používajú malú syntetickú dátovú sadu z `tests/configuration.py`. Spustíte ich z koreňového adresára:
```bash
python tests/run_all_tests.py
```

Skript vypíše výsledok každého testu a na konci súhrn, napríklad `32 passed, 0 failed`.

## Autor a licencia
Autor: Ivan Škvarka, Strojní fakulta ČVUT v Praze, odbor Automatizace a průmyslová informatika (magisterské štúdium, 1. ročník).
Predmet: Umělá inteligence a Objektově orientované programování, akademický rok 2026/2027.

Licencia: Projekt je vydaný pod licenciou MIT, pozri súbor LICENSE. Copyright © 2026 IvanSkvarka.