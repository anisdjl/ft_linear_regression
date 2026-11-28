# ft_linear_regression

## 1. Les fondamentaux du Machine Learning

### Qu'est-ce que le Machine Learning ?
Le **Machine Learning** (apprentissage automatique) est une branche de l'intelligence artificielle qui consiste à programmer une machine pour qu'elle apprenne à résoudre un problème à partir de **données** (l'expérience), sans que l'on ait besoin de coder explicitement toutes les règles métier à la main.

En résumé :
* **Programmation classique :** Données + Règles écrites par l'humain $\rightarrow$ Résultats.
* **Machine Learning :** Données + Résultats attendus $\rightarrow$ La machine trouve les règles (le modèle).

---

### L'apprentissage supervisé (Supervised Learning)
Dans l'apprentissage supervisé, on fournit à l'algorithme un jeu de données d'entraînement déjà **étiqueté** (on connaît déjà la bonne réponse pour chaque exemple). Le modèle cherche à apprendre la relation mathématique entre les entrées ($X$, les *features*) et la sortie ($y$, la *target*).

Il se divise en deux grandes familles :

#### 1. La Régression (Regression)
* **Objectif :** Prédire une **valeur numérique continue** (un nombre qui peut prendre une infinité de valeurs).
* **Exemples concrets :** Prédire le prix d'une voiture en fonction de son kilométrage (`ft_linear_regression`), estimer la température de demain ou le prix d'un appartement.

#### 2. La Classification (Classification)
* **Objectif :** Prédire une **catégorie discrète** (une classe parmi un choix fini).
* **Exemples concrets :** Déterminer à quelle maison de Poudlard appartient un élève (`dslr`), détecter si un email est un spam ou non, reconnaître un chiffre manuscrit.

---

### L'apprentissage non supervisé (Unsupervised Learning)
Dans l'apprentissage non supervisé, on donne à l'algorithme des données brutes **sans étiquettes** (aucune réponse n'est fournie au préalable). La machine doit explorer les données toute seule pour en découvrir la structure cachée.

* **Exemples concrets :**
  * **Clustering (regroupement) :** Segmenter des clients ayant des comportements d'achat similaires sans connaître les groupes à l'avance (ex: algorithme *K-means*).
  * **Détection d'anomalies :** Repérer une transaction bancaire frauduleuse inhabituelle.
  * **Réduction de dimension :** Compresser des données complexes tout en gardant l'essentiel de l'information.

---

## 2. Les étapes et éléments clés du Machine Learning

Pour construire un algorithme d'apprentissage supervisé, on s'appuie sur 4 éléments fondamentaux :

### 1. Le Dataset $(X, y)$
Le *dataset* est le tableau de données utilisé pour entraîner le modèle. Il se divise en deux parties :
* **La *target* ($y$) :** la valeur cible que l'on cherche à prédire (ex : le prix d'un appartement). Elle forme un vecteur colonne $y \in \mathbb{R}^{m \times 1}$.
* **Les *features* ($X$) :** les variables d'entrée (caractéristiques) qui servent à faire la prédiction (ex : surface, qualité, adresse postale). Elles forment une matrice $X \in \mathbb{R}^{m \times n}$.

**Conventions de notation :**
* **$m$ :** le nombre d'**exemples** (le nombre de lignes du dataset).
* **$n$ :** le nombre de ***features*** (le nombre de colonnes d'entrée, soit le nombre total de colonnes moins la colonne *target*).
* **Désigner une cellule précise :** on note $x_{\text{feature}}^{(\text{exemple})}$ la valeur d'une *feature* donnée pour un exemple précis. Par exemple, $x_3^{(2)}$ correspond à la 3e *feature* du 2e exemple.

![Exemple de Dataset sur des appartements](images/dataset_exemple.jpg)

![Représentation matricielle du Dataset (x, y)](images/dataset_matrices.jpg)

---

### 2. Le Modèle et ses paramètres
Le **modèle** est la fonction mathématique $f(x)$ qui établit la relation entre les *features* $X$ et la prédiction.
* Il repose sur des **paramètres** ($a$, $b$, $c$, etc.) — par exemple $f(x) = ax + b$ pour un modèle linéaire, ou $f(x) = ax^2 + bx + c$ pour un modèle polynomial.
* Au départ, ces paramètres sont choisis arbitrairement : le rôle de l'entraînement est justement de trouver leurs valeurs optimales.

---

### 3. La Fonction Coût (Cost Function)
La **fonction coût** mesure l'erreur du modèle : elle quantifie la différence entre les **vraies valeurs** ($y$) du dataset et les **valeurs prédites** par le modèle ($f(x)$).
* Plus le résultat de la fonction coût est faible, plus les prédictions du modèle sont proches de la réalité.
* L'objectif de l'apprentissage est donc de trouver les paramètres ($a, b, c, \dots$) qui rendent ce coût le plus petit possible.

---

### 4. L'Algorithme de minimisation du coût
C'est l'algorithme d'optimisation qui va automatiquement ajuster les paramètres du modèle ($a, b, c, \dots$) pour **minimiser la fonction coût**.
* **Exemple classique :** la **descente de gradient** (*Gradient Descent*), qui met à jour les paramètres étape par étape dans la direction qui diminue le plus l'erreur, jusqu'à converger vers un minimum.

---

## 3. Résolution d'un premier modèle : la Régression Linéaire

Voici comment les 4 éléments clés s'enchaînent concrètement pour résoudre un problème de régression linéaire simple (avec une seule *feature* $x$) :

### Étape 1 : Définir le Dataset
On commence par préparer notre jeu de données avec :
* Les **features** $x$ (l'entrée, ex : la surface ou le kilométrage).
* La **target** $y$ (la vraie valeur à prédire, ex : le prix).

### Étape 2 : Définir le Modèle et ses paramètres initiaux
Dans le cas d'une régression linéaire simple, le modèle est l'équation d'une droite :
$$f(x) = ax + b$$
* On commence par choisir des **paramètres initiaux par défaut** pour $a$ (la pente) et $b$ (l'ordonnée à l'origine).
* Cela nous donne une première droite sur le graphique, qui est généralement imprécise au départ.

### Étape 3 : Construire et tracer la Fonction Coût $J(a, b)$
Pour savoir si notre droite est bonne ou mauvaise, on calcule les **erreurs** sur chaque exemple $i$ (de $1$ à $m$) :
$$\text{erreur}^{(i)} = f(x^{(i)}) - y^{(i)}$$

* **Pourquoi mettre l'erreur au carré ?**
  Les écarts $f(x^{(i)}) - y^{(i)}$ peuvent être **positifs** (prédiction trop haute) ou **négatifs** (prédiction trop basse). Si on les additionnait directement, ils s'annuleraient entre eux.
  On pourrait prendre la valeur absolue $|f(x^{(i)}) - y^{(i)}|$, mais on préfère **élever l'erreur au carré** : $(f(x^{(i)}) - y^{(i)})^2$. En plus de rendre toutes les erreurs positives, le carré donne une fonction mathématique lisse (facile à dériver) et pénalise davantage les grosses erreurs.

> **💡 C'est quoi la distance euclidienne ?**
> La **distance euclidienne** est tout simplement la distance "en ligne droite" (à vol d'oiseau) entre deux points, issue du théorème de Pythagore.
> Pour chaque point $i$, l'écart $(f(x^{(i)}) - y^{(i)})^2$ représente le carré de la distance verticale entre la prédiction et la vraie valeur. Lorsqu'on additionne toutes ces erreurs au carré sur les $m$ exemples, cela correspond au carré de la distance euclidienne globale entre le vecteur de nos prédictions et le vecteur des vraies valeurs $y$.

* **La fonction $J(a, b)$ :**
  On rassemble toutes ces erreurs dans une seule fonction coût, notée **$J$** par convention. Comme les données du dataset $(x^{(i)}, y^{(i)})$ sont fixes, **$J$ ne dépend que des paramètres $a$ et $b$** du modèle :
  $$J(a, b) = \frac{1}{2m} \sum_{i=1}^{m} \left(f(x^{(i)}) - y^{(i)}\right)^2$$
  *(On divise par $m$ pour obtenir une erreur moyenne indépendante du nombre de lignes, et le facteur $\frac{1}{2}$ est une astuce pratique qui simplifie le calcul lorsqu'on dérive le carré).*

* **Dessiner la fonction coût :**
  Si l'on trace $J$ en fonction de $a$ (ou en 3D en fonction de $a$ et $b$), on obtient une courbe en forme de **bol** (une parabole convexe) qui possède un seul point le plus bas : le **minimum**.

### Étape 4 : Trouver le minimum de $J$
L'objectif est maintenant de trouver les valeurs de $a$ (et $b$) pour lesquelles la fonction coût $J(a, b)$ atteint son **minimum**. Pour cela, deux grandes approches existent :

#### Option A : La méthode des moindres carrés (*Ordinary Least Squares*)
* **C'est quoi ?** Le nom "moindres carrés" signifie littéralement qu'on cherche à **rendre la somme des erreurs au carré la plus petite possible**.
* **Comment ça marche ?** Puisque $J(a, b)$ a une forme de parabole/bol, son point le plus bas est exactement l'endroit où la pente (la dérivée) est nulle ($\frac{\partial J}{\partial a} = 0$ et $\frac{\partial J}{\partial b} = 0$). La méthode des moindres carrés consiste à résoudre cette équation algébriquement pour obtenir **directement la formule exacte** des meilleurs paramètres $a$ et $b$, en une seule fois, sans tâtonnement.
* **Limite :** C'est exact et rapide sur de petits datasets, mais beaucoup trop lourd en calcul dès qu'il y a énormément de *features* $n$ (ou pour des modèles non linéaires).

#### Option B : La Descente de Gradient (*Gradient Descent*)
* **C'est quoi ?** C'est un algorithme **itératif** (qui procède étape par étape) pour trouver le minimum d'une fonction coût.
* **L'intuition :** Imagine que tu es dans le brouillard sur le flanc d'une vallée (la courbe en bol de $J$) et que tu veux rejoindre le fond de la vallée (le minimum). Tu ne vois pas toute la carte, mais tu peux sentir la **pente** sous tes pieds :
  1. Tu calcules la pente actuelle de $J$ par rapport au paramètre $a$ (c'est le **gradient**, c'est-à-dire la dérivée).
  2. Tu fais un petit pas dans la **direction opposée à la pente** (pour descendre) :
     * Si la pente monte vers la droite (dérivée positive), tu **diminues** $a$ pour aller vers le creux.
     * Si la pente descend vers la droite (dérivée négative), tu **augmentes** $a$ pour aller vers le creux.
  3. On répète cette mise à jour en boucle :
     $$a := a - \alpha \frac{\partial J}{\partial a}$$
     *(où $\alpha$, appelé **learning rate** ou taux d'apprentissage, règle la taille de chaque pas).*
* **Avantage :** On converge progressivement vers le minimum de $J$ où la pente devient nulle, et cette méthode passe très bien à l'échelle même avec énormément de données et de *features* (c'est la base de l'entraînement en Machine Learning et Deep Learning).

---

## 4. La Descente de Gradient en détail

La **descente de gradient** (*Gradient Descent*) est un algorithme d'optimisation itératif qui cherche à trouver les paramètres qui minimisent une fonction coût $J$.
* Si la fonction coût est **convexe** (en forme de bol avec un seul creux, comme pour la régression linéaire), la descente de gradient converge vers le **minimum global** (le meilleur résultat possible).
* *(Nuance importante : si la fonction n'est pas convexe et possède plusieurs collines et vallées, l'algorithme peut s'arrêter dans un **minimum local** selon son point de départ).*

### 1. L'analogie de la montagne
Imagine que tu es au sommet ou sur le flanc d'une montagne dans le brouillard et que tu veux rejoindre le point le plus bas de la vallée :
1. **Initialisation :** On part d'un point aléatoire (ou par défaut) pour nos paramètres initiaux $a$ et $b$.
2. **Calcul de la pente :** On calcule la **dérivée** (la pente) de la fonction coût $J$ par rapport à $a$ et $b$ à l'endroit où l'on se trouve. Cela nous donne le sens de la descente.
3. **Avancer d'un pas :** On ajuste $a$ et $b$ dans la direction qui descend, avec un pas proportionnel au **learning rate** ($\alpha$).
4. **Répéter en boucle :** On recommence les étapes 2 et 3 jusqu'à arriver au fond de la vallée (là où la pente devient nulle).

![Analogie de la montagne pour la descente de gradient](images/descente_gradient_3d.jpg)

---

### 2. Mini-tuto : Comment calculer une dérivée (et le gradient) ?

#### Qu'est-ce qu'une dérivée ?
La dérivée d'une fonction $f(x)$, notée $f'(x)$ ou $\frac{df}{dx}$, mesure **la pente de la courbe** à un endroit précis :
* Si $f'(x) > 0$ : la courbe **monte**.
* Si $f'(x) < 0$ : la courbe **descend**.
* Si $f'(x) = 0$ : la courbe est **plate** (on est au minimum ou au maximum !).

#### Les 4 règles de base pour dériver
| Fonction | Dérivée | Exemple |
| :--- | :--- | :--- |
| Une constante $c$ | $0$ | $(5)' = 0$ |
| $a \cdot x$ | $a$ | $(3x)' = 3$ |
| $x^n$ | $n \cdot x^{n-1}$ | $(x^2)' = 2x$ |
| Fonction composée $(u(x))^2$ *(règle de la chaîne)* | $2 \cdot u'(x) \cdot u(x)$ | $\big((3x + 1)^2\big)' = 2 \cdot 3 \cdot (3x + 1)$ |

#### Dérivée partielle et Gradient
Comme notre fonction coût $J(a, b)$ dépend de **deux paramètres** ($a$ et $b$), on ne fait pas une simple dérivée, mais deux **dérivées partielles** (notées avec le symbole $\partial$) :
* $\frac{\partial J}{\partial a}$ : on dérive par rapport à **$a$**, en considérant **$b$ comme une simple constante** (donc sa dérivée vaut $0$).
* $\frac{\partial J}{\partial b}$ : on dérive par rapport à **$b$**, en considérant **$a$ comme une simple constante**.

Le **gradient** de $J$, noté $\nabla J$, est tout simplement le vecteur qui regroupe ces dérivées partielles :
$$\nabla J(a, b) = \begin{pmatrix} \frac{\partial J}{\partial a} \\ \frac{\partial J}{\partial b} \end{pmatrix}$$
Ce vecteur pointe vers la direction où $J$ **monte** le plus vite. Donc pour **descendre**, il suffit d'aller dans la direction opposée ($-\nabla J$).

---

### 3. Comprendre la formule itérative (avec exemples)

Pour mettre à jour le paramètre $a$ étape par étape, on utilise la formule suivante dans une boucle :

$$a_{t+1} = a_t - \alpha \frac{\partial J}{\partial a}(a_t, b_t)$$

*(Note : on utilise l'indice $t$ pour le numéro d'itération de la boucle afin de ne pas confondre avec l'indice $i$ qui désigne les lignes du dataset).*

**À quoi sert chaque morceau ?**
* **$a_t$** : la valeur actuelle du paramètre à l'étape $t$.
* **$a_{t+1}$** : la nouvelle valeur du paramètre après le pas.
* **$\alpha$ (*learning rate*)** : c'est un **hyperparamètre** (une valeur que *nous* choisissons avant l'entraînement). Attention : $\alpha$ n'est pas directement la taille du pas, mais un **coefficient multiplicateur** appliqué à la pente ($\text{pas} = \alpha \times \text{pente}$). Ainsi, plus on approche du fond (où la pente est faible), plus les pas deviennent automatiquement petits !
* **Le signe $-$** : il garantit qu'on avance toujours à l'opposé de la pente (pour descendre).

#### Exemple concret pas à pas
Imaginons une fonction coût très simple avec un seul paramètre : $J(a) = a^2$.
Son minimum est clairement en $a = 0$ (là où $J(0) = 0$). Sa dérivée (pente) vaut $\frac{dJ}{da} = 2a$.

* **Cas 1 : On part à droite du minimum ($a_0 = 4$) avec $\alpha = 0{,}1$**
  * **Itération 0 :** pente $= 2 \times 4 = 8$ (positive, ça monte vers la droite).
    $$a_1 = 4 - 0{,}1 \times 8 = 4 - 0{,}8 = 3{,}2$$
  * **Itération 1 :** pente $= 2 \times 3{,}2 = 6{,}4$.
    $$a_2 = 3{,}2 - 0{,}1 \times 6{,}4 = 2{,}56$$
  * **Itération 2 :** pente $= 2 \times 2{,}56 = 5{,}12$.
    $$a_3 = 2{,}56 - 0{,}1 \times 5{,}12 = 2{,}048$$
  * On se rapproche progressivement de $0$ !

* **Cas 2 : On part à gauche du minimum ($a_0 = -4$) avec $\alpha = 0{,}1$**
  * **Itération 0 :** pente $= 2 \times (-4) = -8$ (négative, ça descend vers la droite).
    $$a_1 = -4 - 0{,}1 \times (-8) = -4 + 0{,}8 = -3{,}2$$
  * Grâce au signe **moins** devant $\alpha$, le $-8$ devient $+0{,}8$ : on avance bien vers $0$ !

---

### 4. L'importance du *Learning Rate* ($\alpha$)
Le choix de $\alpha$ détermine la vitesse et la réussite de la convergence :
* **Si $\alpha$ est trop grand :** les pas sont géants, l'algorithme saute par-dessus le minimum à chaque itération, oscille de plus en plus fort et **diverge** au lieu de converger.
  * *Exemple sur $J(a) = a^2$ avec $a_0 = 4$ et $\alpha = 1{,}1$ :* $a_1 = 4 - 1{,}1 \times 8 = -4{,}8$, puis $a_2 = +5{,}76$, puis $-6{,}91 \dots$ On s'éloigne du minimum !
* **Si $\alpha$ est trop petit :** l'algorithme descend bien vers le minimum, mais à pas de fourmi, ce qui demande un nombre gigantesque d'itérations (très lent).
  * *Exemple avec $\alpha = 0{,}001$ :* $a_1 = 4 - 0{,}001 \times 8 = 3{,}992 \dots$
* **En pratique :** il faut tester plusieurs valeurs (par exemple $0{,}1$, $0{,}01$, $0{,}001$, etc.) et observer la courbe de $J$ au fil des itérations pour choisir le meilleur $\alpha$.

---

### 5. Calcul du gradient pour la Régression Linéaire ($f(x) = ax + b$)

Reprenons notre fonction coût :
$$J(a, b) = \frac{1}{2m} \sum_{i=1}^{m} \left(a x^{(i)} + b - y^{(i)}\right)^2$$

En appliquant la règle de dérivation d'une fonction composée $(u)^2 \rightarrow 2 \cdot u' \cdot u$ sur chaque terme de la somme :

1. **Dérivée partielle par rapport à $a$** *(ici $u(a) = a x^{(i)} + b - y^{(i)}$, donc $u'(a) = x^{(i)}$)* :
   $$\frac{\partial J}{\partial a} = \frac{1}{2m} \sum_{i=1}^{m} 2 \cdot x^{(i)} \left(a x^{(i)} + b - y^{(i)}\right) = \frac{1}{m} \sum_{i=1}^{m} x^{(i)} \left(a x^{(i)} + b - y^{(i)}\right)$$
   *(Le $2$ de la dérivée simplifie le $\frac{1}{2}$ devant la somme).*

2. **Dérivée partielle par rapport à $b$** *(ici $u(b) = a x^{(i)} + b - y^{(i)}$, donc $u'(b) = 1$)* :
   $$\frac{\partial J}{\partial b} = \frac{1}{2m} \sum_{i=1}^{m} 2 \cdot 1 \left(a x^{(i)} + b - y^{(i)}\right) = \frac{1}{m} \sum_{i=1}^{m} \left(a x^{(i)} + b - y^{(i)}\right)$$

#### Mise à jour simultanée dans la boucle d'entraînement
À chaque itération $t$, il est crucial de calculer les deux gradients avec les **mêmes** valeurs actuelles $a_t$ et $b_t$, puis de les mettre à jour **en même temps** :

```python
# Exemple conceptuel d'une boucle de descente de gradient
a = 0.0
b = 0.0
alpha = 0.01

for t in range(1000):
    # 1. Calcul des gradients avec les valeurs actuelles de a et b
    grad_a = (1 / m) * sum(x[i] * (a * x[i] + b - y[i]) for i in range(m))
    grad_b = (1 / m) * sum((a * x[i] + b - y[i]) for i in range(m))

    # 2. Mise à jour simultanée de a et b
    a = a - alpha * grad_a
    b = b - alpha * grad_b
```


