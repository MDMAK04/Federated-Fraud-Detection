# Détection de fraudes financières en apprentissage fédéré horizontal (Non-IID)

Projet académique — Choix 3. Simulation locale d'un serveur et de trois clients, classification binaire. Les sous-types 1, 2 et 3 sont des regroupements expérimentaux de catégories de transactions, pas des mécanismes de fraude annotés par l'auteur du dataset.

## Démarrage sur Kaggle (recommandé)

1. Créer un dataset Kaggle privé contenant `FL_Fraud_Kaggle.zip` (ou les fichiers extraits).
2. Créer/attacher un second dataset privé avec `fraudTrain.csv` et `fraudTest.csv`. Les quatre anciens CSV traités sont aussi acceptés.
3. Importer `notebooks/Kaggle_Run_All.ipynb` dans un notebook Kaggle. Ajouter les deux datasets (Add Input). Le notebook recherche les chemins sous `/kaggle/input`; si plusieurs copies existent, renseigner les chemins manuellement dans la cellule de configuration.
4. Choisir CPU ou GPU dans Settings. Le MLP est petit, un CPU peut être suffisant. Exécuter les cellules dans l'ordre. Les dépendances sont normalement préinstallées; aucune connexion Internet requise si elles sont présentes.
5. Le test rapide est distinct de l'entraînement complet. Le notebook lance ensuite les 30 entraînements à 30 rounds. Télécharger `FL_results.zip` dans Output. Conserver les checkpoints si une session s'arrête; les recopier dans `/kaggle/working/results` avant une reprise, avec le même code, les mêmes données et paramètres.

Ne pas publier de données financières personnelles. Aucun dataset ni résultat antérieur n'est inclus dans ce dépôt.

## Exécution locale

Python 3.10+ et PyTorch 2.3+ (installer le build CUDA approprié si nécessaire).

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m experiments.eda --data-dir data --output eda
python -m experiments.run --data-dir data --output results_smoke --smoke
python -m experiments.run --data-dir data --output results --suite all
python -m experiments.plots --output results
```

Disposition facultative des données (à ajouter soi-même):

```text
data/raw/fraudTrain.csv
data/raw/fraudTest.csv
```

ou `data/processed/client_1.csv`, `client_2.csv`, `client_3.csv`, `test_global.csv`. Le mode `--source raw` est préférable car les encodages sont appris après séparation de validation. Le mode `--source processed` garde les encodages historiques qui ont pu utiliser des lignes désormais en validation. Les statistiques de standardisation sont recalculées sur le train seulement. Les dossiers imbriqués sont détectés automatiquement; `--data-dir` peut pointer directement vers les CSV.

## Pipeline

- 3 clients, chacun 12 000 normales et 1 800 fraudes d'un seul type avant séparation de validation.
- 15 % réservés à la validation, stratifiée par classe dans chaque client : 11 730 train / 2 070 validation par client. Aucun test utilisé pour le choix d'un round. Le modèle final correspond au dernier round.
- Variables : 12 caractéristiques de l'ancien projet; `is_fraud` et `fraud_type` jamais utilisées comme entrées. Standardisation apprise sur les partitions d'entraînement propres. Prétraitement centralisé : simulation, pas un protocole de confidentialité réel.
- Test complet : 555 719 lignes (2 145 fraudes) sur le dataset d'origine. Test 17k : 561 de chaque sous-type et 15 317 normales, sous-ensemble du test complet. Les deux tests ont des prévalences différentes et ne sont pas indépendants.
- MLP 12→64→32→1, ReLU, dropout 0,2, BCEWithLogitsLoss, SGD sans momentum local, lr 0,03, batch 256, 3 époques par round, 30 rounds, seed 42, seuil 0,5. Le choix de SGD rend les formulations FedNova/SCAFFOLD compatibles; absence de BatchNorm évite les états non entraînables et facilite l'alignement. Les hyperparamètres sont de nouveaux choix, pas une configuration optimisée. `--pos-weight` et `--lr` disponibles pour une campagne séparée, à régler uniquement sur validation.

## 30 entraînements

| Suite | Nombre | Description |
|---|---:|---|
| aggregations | 7 | FedAvg, FedProx, FedNova, FedMA adapté, hybride Prox+Nova, FedAvgM, SCAFFOLD |
| heterogeneous | 4 | FedAvg, FedProx, FedNova, hybride avec 1/3/5 époques locales |
| security | 16 | 4 conditions d'attaque × 4 conditions de défense |
| local | 3 | Chaque modèle local entraîné indépendamment, budget local identique au FL |

`--suite all` lance les quatre suites. Pour exécuter séparément, garder le même dossier de sortie et les mêmes paramètres. Le scénario sécurité none/none répète volontairement FedAvg comme référence de contrôle. `--malicious-client 1` par défaut : un seul client malveillant. Les autres clients peuvent être étudiés dans des sorties distinctes. Le mode `--smoke` utilise de petits échantillons et 1 round; ses scores ne sont pas des résultats scientifiques.

### Agrégations

FedAvg : moyenne pondérée par les tailles. FedProx : perte BCE + mu/2 ||w-w_global||², mu=0,01. FedNova (SGD vanilla) : normalisation par les vrais pas locaux et multiplication par leur moyenne pondérée. Hybride : entraînement FedProx, agrégation FedNova. FedAvgM : momentum serveur beta=0,9. SCAFFOLD : gradient corrigé par c-c_i et contrôle option II, participation complète (clients de taille identique). FedMA adapté : correspondance bijective des neurones par distance euclidienne des signatures poids/biais et algorithme hongrois, permutation cohérente des poids sortants, puis moyenne. Cette adaptation à largeur fixe n'est pas la reproduction intégrale de FedMA original (matching probabiliste et entraînement par couche). L'équivalence FedAvg/FedNova à pas égaux est attendue à l'arrondi près; celle de FedMA si aucune permutation n'est trouvée est aussi possible. Les permutations et pas locaux sont enregistrés.

### Sécurité

Les attaques ne concernent que la simulation et des copies des données locales. Trois attaques distinctes (empoisonnement des labels, backdoor, empoisonnement de mise à jour) et trois défenses (clipping de la norme L2 des mises à jour reçues, Krum adapté, médiane coordonnée par coordonnée). Le clipping est côté serveur, donc plus précisément **update clipping**, pas une limitation des gradients locaux. Krum original nécessite n>2f+2; n=3, f=1 ne satisfait pas cette condition. Notre Krum* utilise un voisin comme adaptation expérimentale sans garantie théorique. Les mises à jour des clients et le client sélectionné sont journalisés.

## Résultats

- `results/config.json`: configuration, seed, matériel logique, versions Python/PyTorch, empreintes du code et des données.
- `results/dataset/`: distribution train/validation/test, encodages et scaler.
- `results/<suite>/<experience>/history.csv`: convergence sur validation, pertes locales, temps séparés, pas locaux, normes, alignement.
- `metrics.json`: accuracy, precision, recall, F1, AUC-ROC, AP, AUC-PR trapézoïdale, matrice de confusion, recall des trois sous-types, macro recall, ASR, ASR conditionnel, contrôle sans déclencheur, temps d'évaluation pour chaque test.
- `model.pt`: poids finaux, dimension, seuil, ordre des features. `checkpoint.pt`: reprise au dernier round enregistré. Pas de reprise entre configurations différentes.
- `results/tables/`: CSV comparatifs et effets des défenses, comparatif local/global.
- `results/plots/`: courbes F1/AP, barres, temps, rappel par type, heatmaps, ASR avec contrôle, matrices de confusion.

L'ASR mesure le taux de fraudes classées normales après déclencheur; le taux conditionnel mesure cet effet sur les fraudes initialement détectées. Le même contrôle est calculé sur les modèles non attaqués. L'accuracy est trompeuse avec la faible prévalence. Comparer les modèles sur le même test; ne pas comparer directement les F1 entre test complet et test 17k comme une amélioration. Le temps mesuré correspond à une simulation séquentielle sur une machine, sans réseau réel. Une seule seed par campagne n'établit pas de significativité. Les modèles locaux servent à comparer le transfert de connaissances; ils ne sont pas entraînés sur les données des autres clients. Les résultats ne sont pas garantis meilleurs que ceux de l'ancien projet; en particulier le rappel type 3 reste à mesurer.

## Références

- McMahan et al., FedAvg, AISTATS 2017 : https://proceedings.mlr.press/v54/mcmahan17a.html
- Li et al., FedProx : https://arxiv.org/abs/1812.06127
- Wang et al., FedNova : https://arxiv.org/abs/2007.07481
- Wang et al., FedMA : https://arxiv.org/abs/2002.06440
- Hsu et al., FedAvgM : https://arxiv.org/abs/1909.06335
- Karimireddy et al., SCAFFOLD : https://proceedings.mlr.press/v119/karimireddy20a.html
- Blanchard et al., Krum : https://arxiv.org/abs/1703.02757
