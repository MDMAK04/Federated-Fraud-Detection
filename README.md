# Federated Fraud Detection

**Détection de fraudes financières par apprentissage fédéré horizontal en environnement Non-IID**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?logo=pytorch&logoColor=white) ![Kaggle](https://img.shields.io/badge/Training-Kaggle-20BEFF?logo=kaggle&logoColor=white) ![License](https://img.shields.io/badge/License-MIT-green) ![Version](https://img.shields.io/badge/Version-2.1-315E8A)

Projet académique d'apprentissage fédéré : comparaison de sept méthodes d'agrégation, étude de l'hétérogénéité des mises à jour et évaluation de la robustesse face à un client malveillant. La classification est binaire : `0` = transaction normale, `1` = fraude, quel que soit son sous-type.

| Configurations traitées | Modèles finaux | Évaluations finales | Meilleur F1 des agrégations (complet / 17k) |
|:---:|:---:|:---:|:---:|
| 30/30 | 29 (+ 1 divergence) | 58 | 48.40 % / 77.25 % |

> **Provenance.** Les résultats présentés dans ce README proviennent de la campagne Kaggle historique (commit [`9a75ca5`](https://github.com/MDMAK04/Federated-Fraud-Detection/commit/9a75ca532617fa6912e4a7ed3264a55cd8bd1a05), seed 42). La version 2.1 améliore la gestion des divergences et les exports ; elle n'est pas présentée comme une nouvelle campagne entraînée. Les tableaux et figures sont issus de `FL_results.zip` ; le graphique de convergence sous Model Poisoning a été régénéré à partir des historiques archivés.

## Sommaire

- [Architecture](#1-architecture)
- [Données et partitionnement](#2-données-et-partitionnement)
- [Protocole expérimental](#3-protocole-expérimental)
- [Résultats](#4-résultats)
- [Installation et exécution](#5-installation-et-exécution)
- [Structure du dépôt](#6-structure-du-dépôt)
- [Limites et reproductibilité](#7-limites-et-reproductibilité)
- [Références](#8-références)

## 1. Architecture

Le serveur central distribue le modèle global aux trois clients. Chaque client entraîne localement le même MLP sur des données non identiquement distribuées, puis transmet sa mise à jour au serveur. L'agrégation produit le modèle du round suivant. Les expériences de sécurité ajoutent une attaque simulée et/ou une défense côté serveur.

```mermaid
flowchart TD
    D[Dataset de transactions] --> P[Prétraitement et partition Non-IID]
    P --> C1[Client 1 : normales et fraude T1]
    P --> C2[Client 2 : normales et fraude T2]
    P --> C3[Client 3 : normales et fraude T3]
    S[Serveur central : modèle global] --> C1
    S --> C2
    S --> C3
    C1 --> A[Agrégation et défense éventuelle]
    C2 --> A
    C3 --> A
    A --> S
    S --> V[Validation globale par round]
    S --> F[Modèle final]
    F --> T1[Test complet]
    F --> T2[Test 17k]
```

**Modèle commun :** MLP `12 → 64 → 32 → 1`, ReLU et dropout 0.2 après chaque couche cachée. La sortie est un logit ; la sigmoïde et le seuil de 0.5 sont utilisés pour la prédiction. Le projet simule le FL sur une seule machine, sans réseau distribué réel.

## 2. Données et partitionnement

Dataset : [Credit Card Transactions Fraud Detection — kartik2112](https://www.kaggle.com/datasets/kartik2112/fraud-detection). Les fichiers originaux contiennent 1 296 675 transactions d'entraînement et 555 719 transactions de test. Les taux de fraude sont respectivement d'environ 0.58 % et 0.39 %.

### Analyse exploratoire

| Fraudes par catégorie | Fraudes selon l'heure |
| :---: | :---: |
| ![Fraudes par catégorie](docs/figures/eda_category.png) | ![Fraudes selon l'heure](docs/figures/eda_hour.png) |
| **Montants des transactions** | **Variation hebdomadaire** |
| ![Distribution des montants](docs/figures/eda_amount.png) | ![Fraudes selon le jour](docs/figures/eda_dayofweek.png) |

Les groupes T1 (magasins/POS), T2 (transactions en ligne) et T3 (mobilité, services et autres) sont des regroupements expérimentaux de catégories, et non des mécanismes de fraude annotés par le dataset original.

| Client | Normales (train) | T1 | T2 | T3 | Train | Validation |
|---|---:|---:|---:|---:|---:|---:|
| Client 1 | 10 200 | 1 530 | 0 | 0 | 11 730 | 2 070 |
| Client 2 | 10 200 | 0 | 1 530 | 0 | 11 730 | 2 070 |
| Client 3 | 10 200 | 0 | 0 | 1 530 | 11 730 | 2 070 |
| **Total** | **30 600** | **1 530** | **1 530** | **1 530** | **35 190** | **6 210** |

![Distribution des données Non-IID](docs/figures/data_distribution.png)

Le pipeline extrait 12 caractéristiques financières, géographiques, temporelles et catégorielles, exclut `is_fraud` et `fraud_type` des entrées et standardise les données avec les statistiques du train. La séparation de validation est stratifiée par client (15 %). Les tests ne sont pas utilisés pour sélectionner le modèle final.

| Jeu de test | Normales | T1 | T2 | T3 | Total |
|---|---:|---:|---:|---:|---:|
| Complet | 553 574 | 770 | 814 | 561 | 555 719 |
| 17k | 15 317 | 561 | 561 | 561 | 17 000 |

Le test complet est la référence principale. Le test 17k est un sous-ensemble enrichi en fraudes, équilibré entre les trois sous-types, mais pas entre les classes binaires. Les deux tests ne sont pas indépendants.

## 3. Protocole expérimental

| Paramètre | Valeur |
|---|---|
| Clients / rounds / époques locales | 3 / 30 / 3 |
| Optimiseur / learning rate | SGD / 0.03 |
| Batch size / dropout | 256 / 0.2 |
| Loss | BCEWithLogitsLoss |
| FedProx μ / FedAvgM β | 0.01 / 0.9 |
| Seed / seuil | 42 / 0.5 |
| Environnement historique | Kaggle, Tesla T4, PyTorch 2.11.0+cu130 |

### Méthodes d'agrégation

| Méthode | Principe |
|---|---|
| FedAvg | Moyenne pondérée des modèles locaux |
| FedProx | Régularisation proximale de la perte locale |
| FedNova | Normalisation par le nombre de pas locaux SGD |
| FedMA (adapté) | Alignement bijectif des neurones (algorithme hongrois), puis moyenne |
| FedProx + FedNova | Régularisation locale et normalisation des mises à jour |
| FedAvgM | Momentum au serveur |
| SCAFFOLD | Variables de contrôle pour corriger la dérive locale |

### Sécurité et plan d'expérience

Les trois attaques simulées sont Data Poisoning, Backdoor et Model Poisoning, avec un seul client malveillant (client 1). Les trois défenses sont le clipping de norme des mises à jour côté serveur, Krum (adapté) et la médiane coordonnée par coordonnée. Les scénarios sains et sans défense servent de références.

| Suite | Configurations | Terminées | Divergentes |
|---|---:|---:|---:|
| Agrégations | 7 | 7 | 0 |
| Hétérogénéité | 4 | 4 | 0 |
| Sécurité | 16 | 15 | 1 |
| Modèles locaux | 3 | 3 | 0 |
| **Total** | **30** | **29** | **1** |

## 4. Résultats

### 4.1. Performances des agrégations

Les valeurs de classification sont en pourcentage. AP = Average Precision ; le temps correspond au cumul de l'entraînement local, hors agrégation, validation et test.

| Méthode | Precision complet | Recall complet | F1 complet | AP complet | F1 17k | Temps (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| FedAvg | 27.40 | 67.37 | 38.95 | 19.15 | 73.37 | 27.75 |
| FedProx | 27.27 | 67.27 | 38.81 | 19.07 | 73.25 | 39.74 |
| FedNova | 27.40 | 67.37 | 38.96 | 19.15 | 73.37 | 27.71 |
| FedMA (adapté) | 27.40 | 67.37 | 38.95 | 19.15 | 73.37 | 28.25 |
| FedProx + FedNova | 27.26 | 67.27 | 38.80 | 19.07 | 73.25 | 39.38 |
| FedAvgM | **36.60** | **71.42** | **48.40** | **51.21** | **77.25** | 27.91 |
| SCAFFOLD | 26.80 | 70.26 | 38.80 | 19.24 | 75.27 | 30.07 |

![Métriques de classification sur le test complet](docs/figures/aggregations_full_metrics.png)

FedAvgM fournit le meilleur F1 et la meilleure AP de cette campagne sur les deux jeux de test. Sur le test complet, il détecte 87 fraudes supplémentaires et produit 1 175 fausses alertes de moins que FedAvg. FedMA (adapté) conserve l'ordre des neurones sur les 30 rounds et donne le même modèle final que FedAvg. FedNova est presque équivalent à FedAvg lorsque tous les clients effectuent le même nombre de pas.

**Résultats complémentaires : test 17k et matrice de confusion FedAvgM**

![Métriques de classification sur le test 17k](docs/figures/aggregations_17k_metrics.png)

![Matrice de confusion FedAvgM sur le test complet](docs/figures/fedavgm_confusion_full.png)


### 4.2. Convergence et coût de calcul

![Convergence F1 sur validation](docs/figures/aggregations_convergence_f1.png)

![Comparaison des temps de calcul](docs/figures/aggregations_times.png)

FedAvgM combine un meilleur F1 final avec un coût local comparable à FedAvg. FedProx et l'hybride nécessitent davantage de calcul local pour la régularisation proximale. Les mesures correspondent à une simulation séquentielle, sans coût de réseau réel.

### 4.3. Hétérogénéité du nombre de pas locaux

Les configurations `(3,3,3)` et `(1,3,5)` époques locales conservent le même budget total de 414 pas par round.

| Méthode | F1 17k homogène (%) | F1 17k hétérogène (%) | Variation (points) |
|---|---:|---:|---:|
| FedAvg | 73.37 | 64.26 | -9.11 |
| FedProx | 73.25 | 64.08 | -9.17 |
| FedNova | 73.37 | 74.61 | +1.24 |
| FedProx + FedNova | 73.25 | 74.49 | +1.23 |

![Comparaison des méthodes avec pas locaux hétérogènes](docs/figures/heterogeneous_17k_metrics.png)

FedNova et l'hybride compensent mieux cette hétérogénéité selon le F1 au seuil 0.5. L'avantage n'est pas uniforme pour toutes les métriques : l'AP de FedAvg hétérogène sur 17k est supérieure à celle de FedNova hétérogène.

### 4.4. Robustesse aux attaques

F1 (%) sur le test 17k :

| Attaque | Sans défense | Clipping | Krum (adapté) | Médiane |
|---|---:|---:|---:|---:|
| Sans attaque | 73.37 | 73.31 | 75.64 | 74.40 |
| Data Poisoning | 59.70 | 59.64 | 6.99 | 59.39 |
| Backdoor | 69.39 | 69.39 | 71.31 | 69.12 |
| Model Poisoning | Divergence | 47.37 | 58.35 | 19.83 |

| Test complet | Test 17k |
| :---: | :---: |
| ![Heatmap F1 test complet](docs/figures/security_full_f1.png) | ![Heatmap F1 test 17k](docs/figures/security_17k_f1.png) |

Le Model Poisoning sans défense diverge au round 15 : aucun F1 final valide n'est attribué à ce scénario. Les trois défenses permettent de terminer les 30 rounds, mais ne restaurent pas entièrement la qualité de détection. Krum (adapté) obtient le meilleur F1 parmi les défenses dans ce scénario, tandis qu'il dégrade fortement les performances face au Data Poisoning. L'absence de modèle final sans défense empêche de calculer un gain chiffré par rapport à cette référence.

![Convergence avec et sans défense sous Model Poisoning](docs/figures/model_poisoning_convergence.png)

### 4.5. Backdoor : Attack Success Rate (ASR)

L'ASR mesure la proportion de fraudes déclenchées classées normales. L'ASR conditionnel porte uniquement sur celles qui étaient correctement détectées avant déclenchement. Les modèles sains soumis au même déclencheur constituent un contrôle expérimental. Le tableau ci-dessous concerne les quatre références saines de la suite sécurité (et non toutes les agrégations).

| Défense | ASR sain (%) | ASR attaqué (%) | ASR conditionnel attaqué (%) |
|---|---:|---:|---:|
| Aucune | 0.00 | 99.49 | 99.24 |
| Clipping | 0.00 | 99.49 | 99.24 |
| Krum (adapté) | 0.00 | 99.95 | 100.00 |
| Médiane | 0.00 | 99.35 | 99.24 |

![ASR des modèles sains et attaqués sur le test complet](docs/figures/security_full_asr_control.png)

Aucune défense ne neutralise efficacement la Backdoor dans cette configuration, malgré un F1 sur données propres relativement élevé.

### 4.6. Généralisation aux sous-types de fraude

| Modèle | F1 complet (%) | Recall T1 (%) | Recall T2 (%) | Recall T3 (%) |
|---|---:|---:|---:|---:|
| Client 1 | 37.83 | 91.17 | 93.86 | 12.48 |
| Client 2 | 31.72 | 28.96 | 94.84 | 5.88 |
| Client 3 | 10.54 | 2.08 | 15.23 | 16.22 |
| FedAvg | 38.95 | 79.09 | 94.84 | 11.41 |
| FedAvgM | 48.40 | 86.23 | 94.72 | 17.29 |

![Comparaison modèles locaux et global FedAvg](docs/figures/transfer_full_comparison.png)

![Rappel par sous-type pour les agrégations](docs/figures/aggregations_full_recall_types.png)

FedAvgM dépasse les trois modèles locaux en F1 sur les deux tests. Le partage de connaissances est particulièrement visible pour le client 3 sur les types 1 et 2. Le rappel T3 reste toutefois faible : 17.29 % pour FedAvgM, soit 97 fraudes détectées sur 561. Le gain n'est donc pas uniforme entre tous les clients et sous-types.

## 5. Installation et exécution

### Option A — Kaggle (recommandé)

1. Créer un notebook Kaggle et ajouter le [dataset public](https://www.kaggle.com/datasets/kartik2112/fraud-detection).
2. Importer [`notebooks/Kaggle_Run_All.ipynb`](notebooks/Kaggle_Run_All.ipynb).
3. Activer Internet et un GPU si disponible. Le notebook clone le tag `v2.1` (ce tag doit avoir été publié sur GitHub).
4. Exécuter les cellules dans l'ordre : EDA, tests unitaires, smoke test, quatre suites d'entraînement, contrôle d'intégrité et export.
5. Télécharger `FL_results_v21.zip` depuis `/kaggle/working/`.

### Option B — Exécution locale

```bash
git clone --branch v2.1 https://github.com/MDMAK04/Federated-Fraud-Detection.git
cd Federated-Fraud-Detection
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Ajouter les deux CSV originaux dans `data/raw/`, puis lancer :

```bash
python -m experiments.eda --data-dir data --output eda_v21
python -m experiments.run --data-dir data --output results_smoke_v21 --source raw --smoke
python -m experiments.run --data-dir data --output results_v21 --source raw --suite all --rounds 30
python -m experiments.plots --output results_v21
```

Le mode `--source processed` accepte aussi les quatre CSV prétraités historiques dans `data/processed/`, mais le mode raw est recommandé. L'option `--suite` permet de lancer `aggregations`, `heterogeneous`, `security` ou `local` indépendamment, avec la même configuration et le même dossier de sortie. Le smoke test ne constitue pas un résultat scientifique.

> Ne pas reprendre les checkpoints historiques avec la version 2.1 : la signature des expériences inclut l'empreinte du code et des données. Utiliser un nouveau dossier de sortie. Les divergences sont journalisées dans `failure.json`, sans métrique artificielle, et les autres expériences continuent.

## 6. Structure du dépôt

```text
Federated-Fraud-Detection/
├── src/                  # Données, MLP, agrégations, attaques, défenses, métriques
├── experiments/          # EDA, entraînement, export des graphiques
├── notebooks/            # Notebook Kaggle complet
├── tests/                # Tests des algorithmes et de la récupération
├── docs/
│   ├── figures/          # Figures sélectionnées de la campagne historique
│   └── metrics/          # Tableaux agrégés et provenance historique
├── data/                 # À ajouter localement (ignoré par Git)
├── eda/                  # Sorties EDA historiques (ignorées)
├── eda_v21/              # Nouvelles sorties EDA (à ignorer dans Git)
├── results/              # Archive historique extraite localement (ignorée)
├── results_v21/          # Nouvelles expériences (ignorées)
├── requirements.txt
├── README.md
└── LICENSE
```

Les modèles et checkpoints restent dans les archives de résultats, hors Git. Les sorties comprennent `history.csv`, `metrics.json`, `model.pt`, `checkpoint.pt`, `failure.json` le cas échéant, les tableaux CSV et les graphiques.

Les données agrégées publiables sont accessibles dans [`docs/metrics`](docs/metrics) : [métriques des agrégations (test complet)](docs/metrics/aggregations_full.csv), [sécurité](docs/metrics/security_17k.csv), [statut des 30 configurations](docs/metrics/experiment_status.csv) et [provenance Kaggle](docs/metrics/notebook_provenance.json).

## 7. Limites et reproductibilité

- **FedMA (adapté)** : adaptation à largeur fixe, non reproduction intégrale du FedMA original.
- **Krum (adapté)** : avec trois clients et un malveillant, la condition théorique `n > 2f + 2` n'est pas satisfaite. La version utilisée est une heuristique sans garantie byzantine originale.
- Le clipping limite les mises à jour reçues par le serveur, et non les gradients locaux ; les défenses n'ont pas d'efficacité universelle.
- Le prétraitement est centralisé dans cette simulation. Aucune garantie de confidentialité formelle ni de performance en production n'est établie.
- Le rappel du type 3 reste faible. Une seule seed et une seule configuration principale ne suffisent pas à établir la significativité statistique.
- Les deux jeux de test ont des prévalences différentes. Comparer les méthodes à jeu de test fixé. L'accuracy seule est trompeuse sur les données très déséquilibrées.
- Les nouvelles exécutions peuvent différer légèrement, notamment à cause des opérations CUDA non déterministes. La version 2.1 ajoute des contrôles numériques susceptibles de détecter un échec plus tôt.

## 8. Références

- McMahan et al. (2017), [Communication-Efficient Learning of Deep Networks from Decentralized Data (FedAvg)](https://proceedings.mlr.press/v54/mcmahan17a.html).
- Li et al. (2020), [Federated Optimization in Heterogeneous Networks (FedProx)](https://arxiv.org/abs/1812.06127).
- Wang et al. (2020), [Tackling the Objective Inconsistency Problem in Heterogeneous Federated Optimization (FedNova)](https://arxiv.org/abs/2007.07481).
- Wang et al. (2020), [Federated Learning with Matched Averaging (FedMA)](https://arxiv.org/abs/2002.06440).
- Hsu et al. (2019), [Measuring the Effects of Non-Identical Data Distribution for Federated Visual Classification (FedAvgM)](https://arxiv.org/abs/1909.06335).
- Karimireddy et al. (2020), [SCAFFOLD: Stochastic Controlled Averaging for Federated Learning](https://proceedings.mlr.press/v119/karimireddy20a.html).
- Blanchard et al. (2017), [Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent (Krum)](https://arxiv.org/abs/1703.02757).

---

Projet académique | [MDMAK04/Federated-Fraud-Detection](https://github.com/MDMAK04/Federated-Fraud-Detection) | [Licence MIT](LICENSE)
