# Federated Fraud Detection

**Détection de fraudes financières par apprentissage fédéré horizontal Non-IID**

![Python](https://img.shields.io/badge/Python-3.13-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c) ![Kaggle](https://img.shields.io/badge/Kaggle-GPU-20beff)

Projet académique : comparaison des agrégations et de la robustesse face à un client malveillant. Classification binaire, trois clients spécialisés, serveur central. Le meilleur F1 observé sur le test global est **91,85 % (FedAvgM)**.

## Sommaire

[Architecture](#architecture) · [Données](#données-et-prétraitement) · [Protocole](#protocole-expérimental) · [Agrégations](#résultats-des-agrégations) · [Sécurité](#sécurité-et-robustesse) · [Reproduction](#reproduction) · [Limites](#limites-et-références)

## Architecture

```mermaid
flowchart TD
    S[Serveur central : agrégation]
    S <--> C1[Client 1 : normales + fraude A]
    S <--> C2[Client 2 : normales + fraude B]
    S <--> C3[Client 3 : normales + fraude C]
    S --> T[Test global : normales + A + B + C]
```

À chaque round, les trois clients reçoivent le même MLP global, réalisent trois époques locales, transmettent leurs mises à jour, puis le serveur agrège. Le type de fraude sert à partitionner et à évaluer, mais la cible reste binaire (0/1).

## Données et prétraitement

Dataset : [Credit Card Transactions Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection). Les 1 296 675 transactions de `fraudTrain.csv` sont séparées chronologiquement (85 % / 15 %). Aucun sous-échantillonnage. `fraudTest.csv` contient 555 719 transactions, évaluées au seuil 0,5.

| Ensemble | Normales | Fraudes | Total |
|---|---:|---:|---:|
| client_1_train | 365,267 | 2,237 | 367,504 |
| client_2_train | 365,267 | 2,357 | 367,624 |
| client_3_train | 365,266 | 1,779 | 367,045 |
| validation | 193,369 | 1,133 | 194,502 |
| test_full | 553,574 | 2,145 | 555,719 |

| Client | Groupe | Catégories de fraude |
|---|---|---|
| 1 | A | `grocery_pos`, `gas_transport`, `food_dining`, `travel` |
| 2 | B | `shopping_net`, `misc_net`, `grocery_net` |
| 3 | C | `shopping_pos`, `misc_pos`, `entertainment`, `home`, `kids_pets`, `health_fitness`, `personal_care` |

### Caractéristiques comportementales

43 entrées : 12 variables statiques (montant et population logarithmiques, âge, distance Haversine, heure et jour cycliques, nuit, week-end, genre), 2 écarts de montant par catégorie (médiane et IQR), 5 variables d’historique de carte et de catégorie, 5 intervalles avec les transactions précédentes (1, 2, 3, 5, 10), 3 variables de montants récents (cinq achats précédents), 1 intervalle par catégorie, 1 déplacement entre commerçants et 14 indicateurs One-Hot. L’historique est causal et sans étiquette ; les statistiques de catégorie et la standardisation sont ajustées sur le train. L’identifiant de carte sert uniquement à calculer les historiques. La construction centralisée représente une simulation avec fournisseur de caractéristiques partagé.

![Partition](docs/figures/partition.png)

<details><summary>Analyse exploratoire (4 figures)</summary>

![amount](docs/figures/eda/amount.png)

![category](docs/figures/eda/category.png)

![dayofweek](docs/figures/eda/dayofweek.png)

![hour](docs/figures/eda/hour.png)

</details>

## Protocole expérimental

MLP 43 → 128 → 64 → 1, ReLU, dropout 0,2 / 0,1, 13 953 paramètres. SGD, 60 rounds, trois époques par client, batch 1024, learning rate 0,05, seed 42, seuil 0,5. FedProx : μ=0,01 ; FedAvgM : momentum 0,9. Les 23 configurations se composent de 7 agrégations et 16 scénarios de sécurité. Les divergences sont enregistrées sans score fictif.

### Choix de la fonction de perte

Deux pilotes FedAvg de 12 rounds évalués exclusivement sur la validation. La BCE pondérée (poids positif 5) est retenue au F1 final de validation.

| Poids | F1 | Précision | Rappel | AP | Rappel type C |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 65.19 % | 95.73 % | 49.43 % | 81.85 % | 40.06 % |
| 5.0 | 76.75 % | 91.14 % | 66.28 % | 87.28 % | 57.27 % |

![Pilotes BCE](docs/figures/pilot_f1.png)

### Méthodes

| Méthode | Principe |
|---|---|
| FedAvg | Moyenne pondérée par le nombre d’exemples |
| FedProx | Pénalité proximale pendant l’apprentissage local |
| FedNova | Normalisation par le nombre de pas locaux |
| FedMA* | Alignement hongrois des neurones à largeur fixe avant moyenne |
| Prox+Nova | Pénalité proximale et normalisation FedNova |
| FedAvgM | Momentum du serveur |
| SCAFFOLD | Variables de contrôle contre la dérive locale |

## Résultats des agrégations

Les tableaux utilisent le test final, les courbes par round utilisent la validation.

| Méthode | Accuracy | Précision | Rappel | F1 | AP | AUC-PR | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| FedAvg | 99.91 % | 96.23 % | 79.63 % | 87.14 % | 92.95 % | 92.95 % | 99.80 % |
| FedProx | 99.90 % | 94.71 % | 78.51 % | 85.85 % | 91.95 % | 91.95 % | 99.74 % |
| FedNova | 99.91 % | 96.12 % | 79.63 % | 87.10 % | 92.99 % | 92.99 % | 99.80 % |
| FedMA* | 99.91 % | 96.23 % | 79.63 % | 87.14 % | 92.95 % | 92.95 % | 99.80 % |
| Prox+Nova | 99.90 % | 94.61 % | 78.60 % | 85.87 % | 91.93 % | 91.93 % | 99.74 % |
| FedAvgM | 99.94 % | 96.08 % | 87.97 % | 91.85 % | 95.31 % | 95.31 % | 99.69 % |
| SCAFFOLD | 99.91 % | 88.18 % | 89.70 % | 88.93 % | 94.67 % | 94.67 % | 99.81 % |

FedAvgM offre le meilleur compromis F1/AP (1 887 fraudes détectées, 77 faux positifs). SCAFFOLD atteint le meilleur rappel global. FedMA* conserve exactement les mêmes poids que FedAvg dans cette campagne (aucune permutation). FedNova reste proche de FedAvg puisque les budgets locaux sont presque identiques.

![Métriques agrégations](docs/figures/composites/aggregation_metrics.png)

![Convergence multimetrique](docs/figures/aggregations_convergence_all.png)

![Rappel des types](docs/figures/aggregations_full_recall_types.png)

![Rappel par catégorie](docs/figures/recall_by_category.png)

SCAFFOLD détecte 77,93 % du type C, FedAvgM 75,25 %. Le rappel par type évalue les trois groupes sans transformer la tâche en classification multiclasse.

![Temps](docs/figures/aggregations_times.png)

![Matrices de confusion des agrégations](docs/figures/composites/aggregation_confusions.png)

## Sécurité et robustesse

FedAvg sert de référence. Quatre états (sain, Data Poisoning, Backdoor, Model Poisoning) sont croisés avec quatre défenses (aucune, clipping, Krum*, médiane). Le client 1 est malveillant dans les scénarios attaqués. Les attaques sont simulées uniquement sur le jeu expérimental ; les défenses agissent sur les mises à jour.

| Attaque | Principe |
|---|---|
| Data Poisoning | Altération des étiquettes locales |
| Backdoor | Apprentissage d’un comportement ciblé en présence d’un déclencheur |
| Model Poisoning | Altération de la mise à jour envoyée au serveur |

| Défense | Principe |
|---|---|
| Clipping | Limitation de la norme des mises à jour |
| Krum* | Sélection heuristique d’une mise à jour proche des autres |
| Médiane | Agrégation par médiane coordonnée par coordonnée |

| Attaque | Aucune | Clipping | Krum* | Médiane |
|---|---:|---:|---:|---:|
| Sans attaque | 87.36 % | 86.90 % | 58.28 % | 82.19 % |
| Data poisoning | 85.24 % | 85.25 % | 47.72 % | 79.29 % |
| Backdoor | 86.29 % | 86.18 % | 58.28 % | 81.50 % |
| Model poisoning | N/D (divergence) | 24.65 % | 58.28 % | 57.48 % |

Le clipping limite certaines perturbations mais ne garantit pas la robustesse. Krum* est exploratoire : avec trois clients et un malveillant, la condition du Krum classique n’est pas satisfaite. La médiane et Krum* stabilisent le Model Poisoning dans cette configuration, sans restaurer le F1 de la référence saine. Sans défense, le Model Poisoning diverge après 11 rounds valides (logits non finis au round 12). Le F1 final est indisponible.

![Métriques sécurité](docs/figures/composites/security_metrics.png)

![Convergence sécurité](docs/figures/security_convergence_all.png)

### Backdoor

Le F1 sur données propres ne mesure pas directement la vulnérabilité au déclencheur. L’ASR conditionnel porte sur les fraudes initialement détectées ; les modèles sains sont soumis au même déclencheur comme contrôle.

![ASR contrôle](docs/figures/security_full_asr_control.png)

| Défense | ASR conditionnel (sain) | ASR conditionnel (Backdoor) |
|---|---:|---:|
| Aucune | 4.78 % | 90.88 % |
| Clipping | 7.34 % | 93.63 % |
| Krum* | 0.52 % | 0.52 % |
| Médiane | 8.16 % | 93.36 % |

![Matrices sécurité](docs/figures/composites/security_confusions.png)

<details><summary>Autres figures et diagnostics de sécurité</summary>

![security_convergence_average_precision](docs/figures/security_convergence_average_precision.png)

![security_convergence_f1](docs/figures/security_convergence_f1.png)

![security_full_average_precision](docs/figures/security_full_average_precision.png)

![security_full_f1](docs/figures/security_full_f1.png)

![security_full_macro_fraud_recall](docs/figures/security_full_macro_fraud_recall.png)

![security_full_trigger_asr](docs/figures/security_full_trigger_asr.png)

![security_convergence_accuracy](docs/figures/composites/security_convergence_accuracy.png)

![security_convergence_auc_pr](docs/figures/composites/security_convergence_auc_pr.png)

![security_convergence_auc_roc](docs/figures/composites/security_convergence_auc_roc.png)

![security_convergence_average_precision](docs/figures/composites/security_convergence_average_precision.png)

![security_convergence_f1](docs/figures/composites/security_convergence_f1.png)

![security_convergence_macro_fraud_recall](docs/figures/composites/security_convergence_macro_fraud_recall.png)

![security_convergence_precision](docs/figures/composites/security_convergence_precision.png)

![security_convergence_recall](docs/figures/composites/security_convergence_recall.png)

</details>

## Reproduction

```text
src/          Prétraitement, modèle, agrégations, sécurité, évaluation
experiments/  EDA, runner et figures
notebooks/    Notebook Kaggle autonome
tests/        Tests unitaires
docs/figures/ Graphiques et figures composites
docs/metrics/ CSV, historiques et provenance
```

Le notebook `notebooks/Federated_Fraud_Detection.ipynb` reproduit le protocole complet, y compris les pilotes. Importer sur Kaggle, ajouter le dataset, activer le GPU, exécuter les cellules dans l’ordre. Le notebook est une copie nettoyée pour reproduction (sans sorties historiques). Les résultats publiés sont les fichiers de la campagne exécutée, et non une nouvelle exécution.

Pour une exécution locale après choix de la BCE :

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m experiments.run --data-dir data/raw --output smoke --smoke --suite all
python -m experiments.run --data-dir data/raw --output results --rounds 60 --batch-size 1024 --lr 0.05 --pos-weight 5 --suite all
```

Pour régénérer les figures composites à partir des CSV publiés, sans entraînement : `python -m experiments.composite_plots`.

Le CLI applique le poids déjà sélectionné ; pour refaire l’étude BCE, utiliser le notebook. Les checkpoints permettent la reprise dans un environnement compatible, avec les mêmes paramètres et données. Les données brutes et poids ne sont pas publiés. Les fichiers de résultats historiques dans `docs/metrics` sont en lecture seule par convention. Le nettoyage du périmètre CLI et des graphiques change l’empreinte du code de reproduction, pas les calculs d’apprentissage. Ne pas reprendre les checkpoints historiques avec cette copie nettoyée.

## Limites et références

- Simulation à trois clients ; prétraitement centralisé, pas de garantie de confidentialité réelle.
- Une seule seed, pas de preuve statistique de supériorité générale. Le test a déjà été consulté au cours du développement ; les résultats sont descriptifs.
- FedMA* à largeur fixe ; Krum* hors conditions théoriques.
- Les caractéristiques comportementales sont inspirées du projet de Salah Eddine EL-MAKHLOUFY (document de travail fourni), avec adaptation du découpage, de l’historique récent et du protocole.

Références : [FedAvg](https://proceedings.mlr.press/v54/mcmahan17a.html), [FedProx](https://arxiv.org/abs/1812.06127), [FedNova](https://arxiv.org/abs/2007.07481), [FedMA](https://arxiv.org/abs/2002.06440), [FedAvgM](https://arxiv.org/abs/1909.06335), [SCAFFOLD](https://proceedings.mlr.press/v119/karimireddy20a.html), [Krum](https://arxiv.org/abs/1703.02757).

Résultats détaillés : [CSV des agrégations](docs/metrics/aggregations_full.csv), [CSV sécurité](docs/metrics/security_full.csv), [historiques](docs/metrics/all_histories.csv), [statuts](docs/metrics/experiment_status.csv), [provenance](docs/metrics/notebook_provenance.json).

[Galerie de toutes les figures](docs/FIGURES.md) · [Détails de reproductibilité](docs/REPRODUCIBILITY.md)
