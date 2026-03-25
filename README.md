# Policy Reuse Mini

Mini-projet RL étudiant la **réutilisation d’une politique de locomotion** après changement d’objectif.

L’idée est simple : on entraîne d’abord une politique PPO sur une tâche source, puis on regarde si cette politique peut être **réutilisée efficacement** sur une tâche proche, plutôt que de réentraîner une nouvelle politique depuis zéro.

## Question

> Une politique déjà entraînée sur une tâche de locomotion peut-elle se réadapter plus vite et mieux qu’un entraînement from scratch quand la consigne change ?

## Setup

- **Algorithme** : PPO
- **Environnement** : locomotion MuJoCo
- **Tâche source** : suivre une vitesse cible de `0.8`
- **Tâche cible** : suivre une vitesse cible de `1.2`

## Méthodes comparées

- **From scratch** : nouvelle politique entraînée depuis zéro sur la tâche cible
- **Fine-tuning** : reprise de la politique source, puis adaptation sur la tâche cible

## Métriques

- **Mean return**
- **Mean episode length**
- **Mean tracking error**

---

## Structure du repo

```text
policy-reuse-mini/
├── README.md
├── requirements.txt
├── train_source.py
├── train_transfer.py
├── eval.py
└── plot_results.py
```

---

## Figures

### 1. Apprentissage de la politique source

![Source training](results/figures/source_learning_curve.png)

La politique source apprend de manière stable. La reward augmente rapidement au début, puis atteint un plateau plus haut au fil de l’entraînement, ce qui indique que la politique apprend effectivement un comportement de locomotion exploitable.

### 2. Comparaison sur la tâche cible : scratch vs fine-tuning

![Transfer comparison](results/figures/transfer_comparison.png)

Le fine-tuning démarre immédiatement à un niveau de performance élevé, alors que l’entraînement from scratch part de beaucoup plus bas et progresse plus lentement.  
Visuellement, cela montre déjà un signal fort de **sample efficiency** en faveur de la politique préentraînée.

### 3. Résumé d’évaluation

![Evaluation summary](results/figures/eval_barplot.png)

---

## Résultats quantitatifs

| Label | Target velocity | Mean return | Std return | Mean episode length | Mean tracking error |
|---|---:|---:|---:|---:|---:|
| `finetune_on_target` | 1.2 | 333.60 | 45.69 | 83.2 | 0.6296 |
| `scratch_on_target` | 1.2 | 176.08 | 10.31 | 48.2 | 0.7538 |
| `source_on_source` | 0.8 | 282.13 | 22.39 | 61.8 | 0.3866 |
| `source_on_target` | 1.2 | 253.62 | 22.62 | 61.8 | 0.6180 |

---

## Interprétation des résultats

### 1. Le fine-tuning surpasse nettement le training from scratch

Le résultat principal est clair :

- **Fine-tuning sur la cible** : `333.6`
- **Scratch sur la cible** : `176.1`

L’écart est important. Cela suggère qu’une politique préentraînée sur une tâche proche fournit une base utile pour l’adaptation, et que repartir de cette politique est bien plus efficace que tout réapprendre depuis zéro.

Le fine-tuning produit aussi des **épisodes plus longs** :

- fine-tuning : `83.2`
- scratch : `48.2`

Cela va dans le sens d’un comportement plus stable.

### 2. La politique source montre déjà une généralisation partielle en zéro-shot

Autre résultat intéressant :

- **Source sur cible** : `253.6`
- **Scratch sur cible** : `176.1`

Donc, même **sans adaptation**, la politique source obtient déjà un score supérieur à celui d’une politique entraînée from scratch sur la tâche cible dans cette expérience.

  
La politique source ne semble pas avoir appris un comportement totalement rigide ; elle possède déjà une **certaine transférabilité** vers une tâche proche.

### 3. Le fine-tuning exploite cette base et améliore fortement la performance finale

Le fine-tuning part d’un niveau déjà élevé dans la courbe d’apprentissage, puis reste au-dessus du scratch sur toute la durée de l’entraînement.  
Autrement dit :

- la politique source **généralise partiellement**
- puis le fine-tuning **convertit cette généralisation partielle en meilleure performance finale**

### 4. Nuance sur la métrique de tracking

Le **mean tracking error** de `source_on_target` (`0.6180`) est légèrement meilleur que celui de `finetune_on_target` (`0.6296`), alors que le fine-tuning a un return bien supérieur.

Cela suggère que la reward globale ne dépend pas uniquement du suivi de vitesse.  
Le fine-tuning semble probablement améliorer d’autres dimensions du comportement, par exemple :

- stabilité,
- survie plus longue,
- contrôle plus cohérent,
- ou meilleure exploitation de la reward shaping globale.

---

## Conclusion

Ce mini-benchmark montre trois choses :

1. **Une politique source peut déjà présenter une généralisation partielle** vers une tâche proche.
2. **Le fine-tuning à partir de cette politique est nettement plus performant** qu’un entraînement from scratch.
3. **La réutilisation de politique est donc pertinente**, même dans un protocole simple de locomotion.



## Commandes

```bash
python train_source.py
python train_transfer.py
python eval.py
python plot_results.py
```

---

