# ft_linear_regression

> 🇬🇧 *[English version below](#english-version)*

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

---

## 5. Matrices et NumPy pour le Machine Learning

### 1. Qu'est-ce qu'une matrice et quel est son lien avec le ML ?
Une **matrice** est un tableau rectangulaire de nombres organisés en **lignes** et en **colonnes** (un tableau à 2 dimensions).

**Pourquoi c'est indispensable en Machine Learning ?**
* **Représenter les données et paramètres :** Nos données d'entrée (*features* $X$) forment une matrice, nos cibles ($y$) forment un vecteur colonne, et les paramètres du modèle ($a, b, \dots$, souvent notés $\theta$) peuvent aussi être regroupés dans un vecteur/matrice.
* **Vectoriser les calculs (avec NumPy) :** Au lieu d'écrire des boucles `for` en Python (qui sont lentes sur de gros datasets), l'algèbre matricielle permet de calculer les prédictions, le coût et les gradients pour **tous les exemples d'un seul coup**, de façon ultra-rapide et en quelques lignes de code.

---

### 2. Dimensions d'une matrice (`np.array` et `.shape`)
Par convention (en mathématiques comme en NumPy), on exprime toujours la dimension d'une matrice dans cet ordre :
$$\text{Dimension} = (\text{nombre de lignes} \times \text{nombre de colonnes})$$
*(Par exemple, une matrice $n \times m$ possède $n$ lignes et $m$ colonnes. Dans notre notation ML de la section 2, le dataset $X$ a $m$ exemples et $n$ features, donc sa dimension est $m \times n$).*

En Python avec la bibliothèque **NumPy**, on crée une matrice avec `np.array()` (une liste de lignes) et on vérifie ses dimensions avec `.shape` :

```python
import numpy as np

# Matrice de 3 lignes et 2 colonnes (dimension 3 x 2)
A = np.array([
    [1, 2],
    [3, 4],
    [5, 6]
])

print(A.shape)  # Affiche : (3, 2) -> 3 lignes, 2 colonnes
```

---

### 3. La Transposée d'une matrice
**Transposer** une matrice $A$ (notée $A^T$) consiste à **échanger ses lignes et ses colonnes** : la 1ère ligne devient la 1ère colonne, la 2ème ligne devient la 2ème colonne, etc.
Si $A$ a pour dimension $(m \times n)$, alors $A^T$ aura pour dimension $(n \times m)$.

* **À la main :**
  $$A = \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{pmatrix}_{(2 \times 3)} \quad \Longrightarrow \quad A^T = \begin{pmatrix} 1 & 4 \\ 2 & 5 \\ 3 & 6 \end{pmatrix}_{(3 \times 2)}$$

* **Avec NumPy :** on utilise simplement `.T` (ou `np.transpose(A)`).
  ```python
  A_T = A.T
  print(A_T.shape)  # Passe de (3, 2) à (2, 3)
  ```

---

### 4. Addition et Soustraction matricielles
* **En mathématiques :** L'addition ($A + B$) et la soustraction ($A - B$) se font **élément par élément**. Elles ne sont donc possibles **que si les deux matrices ont exactement les mêmes dimensions**.
  $$\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix} + \begin{pmatrix} 10 & 20 \\ 30 & 40 \end{pmatrix} = \begin{pmatrix} 11 & 22 \\ 33 & 44 \end{pmatrix}$$

* **Avec NumPy (le *Broadcasting*) :** Contrairement aux mathématiques strictes, NumPy permet parfois d'additionner ou de soustraire des tableaux de dimensions différentes grâce au **broadcasting**. NumPy "étire" automatiquement le plus petit tableau (par exemple un simple nombre ou une matrice $3 \times 1$) pour qu'il s'adapte à l'autre.
  ```python
  A = np.array([[1, 2], [3, 4]])  # (2, 2)
  B = np.array([[10], [20]])      # (2, 1)

  # NumPy étire B sur les 2 colonnes -> [[10, 10], [20, 20]]
  print(A + B)
  # [[11, 12],
  #  [23, 24]]
  ```
  *(Attention : si les dimensions sont incompatibles et ne peuvent pas être étirées, comme `(3, 2)` et `(2, 3)`, NumPy renvoie une `ValueError`).*

---

### 5. Le Produit Matriciel (et l'astuce de la transposée)
> ⚠️ **Attention en NumPy :** `A * B` effectue une multiplication **élément par élément** (qui suit les mêmes règles que l'addition). Le vrai **produit matriciel** s'écrit `A.dot(B)` ou `A @ B`.

#### Règle des dimensions
Pour multiplier une matrice $A$ par une matrice $B$ ($A \cdot B$), il faut impérativement que **le nombre de colonnes de $A$ soit égal au nombre de lignes de $B$** :
$$(m \times \mathbf{n}) \cdot (\mathbf{n} \times p) \Longrightarrow (m \times p)$$
* Les deux dimensions intérieures ($\mathbf{n}$) doivent être **identiques**.
* Le résultat aura pour dimension **le nombre de lignes de $A$** $\times$ **le nombre de colonnes de $B$** ($m \times p$).
* *Note :* Le produit matriciel n'est **pas commutatif** ($A \cdot B \neq B \cdot A$).

#### L'astuce de la Transposée quand les dimensions bloquent
Si l'on veut faire le produit matriciel de deux matrices mais que leurs dimensions ne correspondent pas, on peut **transposer l'une des deux matrices** pour faire correspondre les dimensions intérieures !

* **Exemple :** Soient $A$ de taille $(3 \times 2)$ et $B$ de taille $(3 \times 2)$.
  * $A \cdot B$ est **impossible** : $(3 \times \mathbf{2}) \cdot (\mathbf{3} \times 2)$ car $2 \neq 3$.
  * En transposant $A$ en $A^T$ de taille $(2 \times 3)$ :
    $$A^T \cdot B : (2 \times \mathbf{3}) \cdot (\mathbf{3} \times 2) \Longrightarrow \text{matrice } (2 \times 2)$$
  * Ou en transposant $B$ en $B^T$ de taille $(2 \times 3)$ :
    $$A \cdot B^T : (3 \times \mathbf{2}) \cdot (\mathbf{2} \times 3) \Longrightarrow \text{matrice } (3 \times 3)$$

* **En NumPy :**
  ```python
  A = np.array([[1, 2], [3, 4], [5, 6]])  # (3, 2)
  B = np.array([[1, 1], [2, 2], [3, 3]])  # (3, 2)

  # A.dot(B) -> Erreur ! (3, 2) et (3, 2) sont incompatibles
  C = A.T.dot(B)  # ou A.T @ B -> (2, 3) @ (3, 2) = (2, 2)
  D = A.dot(B.T)  # ou A @ B.T -> (3, 2) @ (2, 3) = (3, 3)
  ```

---

## 6. Représentation Matricielle de la Régression (Vectorisation)

L'objectif est de réécrire **toutes les formules** de notre régression (le modèle, la fonction coût, le gradient et la descente de gradient) sous forme de **matrices et vecteurs**.
Pourquoi ? Parce que cela rend les formules universelles : que l'on ait 1 seule *feature* ou 100, ou même un modèle polynomial complexe, le code et les équations restent **strictement identiques** !

---

### 1. Le Modèle sous forme matricielle ($F = X \cdot \theta$) et le rôle du Biais

#### Le problème à résoudre
Pour un dataset de $m$ exemples et $n = 1$ *feature*, notre modèle prédit pour chaque exemple $i$ :
$$f(x^{(i)}) = a \cdot x^{(i)} + b$$

On veut calculer **toutes les prédictions d'un seul coup** dans un vecteur $F$ (de dimension $m \times 1$) :
$$F = \begin{pmatrix} f(x^{(1)}) \\ f(x^{(2)}) \\ \vdots \\ f(x^{(m)}) \end{pmatrix} = X \cdot \theta$$

#### 💡 C'est quoi le Biais (et pourquoi ajouter une colonne de `1` dans $X$) ?
Dans $f(x) = ax + b$ :
* **$a$** multiplie la *feature* $x$ (c'est le poids de $x$).
* **$b$** est un terme constant appelé le **biais** (*bias* ou *intercept*). Il permet à la droite de se décaler vers le haut ou vers le bas au lieu d'être forcée de passer par l'origine $(0, 0)$. *(Par exemple, le prix d'un produit ou d'un bien a souvent une base fixe même quand la variable $x$ vaut $0$).*

Le souci pour écrire un produit matriciel $X \cdot \theta$, c'est que dans un produit matriciel, chaque paramètre de $\theta$ **doit** multiplier un nombre d'une colonne de $X$. Or $b$ est tout seul !
**L'astuce :** comme $b = b \times \mathbf{1}$, on ajoute à la matrice $X$ une **colonne remplie de `1`** (la colonne du biais). Ainsi :
$$a \cdot x^{(i)} + b \cdot \mathbf{1} = \begin{pmatrix} x^{(i)} & \mathbf{1} \end{pmatrix} \cdot \begin{pmatrix} a \\ b \end{pmatrix}$$

#### Les dimensions de $X$, $\theta$ et $F$
Si le dataset initial a $m$ exemples (lignes) et $n$ *features* (colonnes), en ajoutant la colonne de `1` :
* **$X$** a pour dimension **$m \times (n + 1)$** : les $n$ colonnes de *features* + la colonne de `1`.
* **$\theta$** (vecteur des paramètres) a pour dimension **$(n + 1) \times 1$** : les $n$ paramètres des *features* + le biais $b$.
* **$F = X \cdot \theta$** a pour dimension **$(m \times (n + 1)) \cdot ((n + 1) \times 1) = (m \times 1)$** : un vecteur contenant les $m$ prédictions !

*Exemple pour $n = 1$ feature ($f(x) = ax + b$) :*
$$X = \begin{pmatrix} x^{(1)} & 1 \\ x^{(2)} & 1 \\ \vdots & \vdots \\ x^{(m)} & 1 \end{pmatrix}_{(m \times 2)} \quad \theta = \begin{pmatrix} a \\ b \end{pmatrix}_{(2 \times 1)} \quad \Longrightarrow \quad F = X \cdot \theta = \begin{pmatrix} a x^{(1)} + b \\ a x^{(2)} + b \\ \vdots \\ a x^{(m)} + b \end{pmatrix}_{(m \times 1)}$$

---

### 2. La Fonction Coût sous forme matricielle : $J(\theta)$

On part de notre fonction coût classique (on transforme uniquement le **membre de droite** de l'égalité) :
$$J(a, b) = \frac{1}{2m} \sum_{i=1}^{m} \left(f(x^{(i)}) - y^{(i)}\right)^2$$

Comme :
* Le vecteur $X\theta$ (dimension $m \times 1$) contient toutes les prédictions $f(x^{(i)})$,
* Le vecteur $Y$ (dimension $m \times 1$) contient toutes les vraies valeurs $y^{(i)}$,

alors la simple soustraction **$X\theta - Y$** calcule d'un seul coup le **vecteur des $m$ erreurs** (dimension $m \times 1$). Il ne reste plus qu'à mettre chaque erreur au carré et en faire la somme :
$$J(\theta) = \frac{1}{2m} \sum (X\theta - Y)^2$$

> *(Note : en algèbre linéaire pure sans symbole $\sum$, la somme des carrés d'un vecteur $E = X\theta - Y$ s'écrit aussi $E^T \cdot E$, donc $J(\theta) = \frac{1}{2m}(X\theta - Y)^T(X\theta - Y)$, ce qui donne un seul nombre $1 \times 1$). En NumPy : `np.sum((X @ theta - Y) ** 2) / (2 * m)`.*

---

### 3. Le Gradient sous forme matricielle : $\frac{\partial J(\theta)}{\partial \theta}$

Précédemment, nous avions trouvé les deux dérivées partielles séparément :
$$\begin{bmatrix} \dfrac{\partial J(a, b)}{\partial a} \\[1em] \dfrac{\partial J(a, b)}{\partial b} \end{bmatrix} = \begin{bmatrix} \dfrac{1}{m} \sum_{i=1}^{m} x^{(i)} \left(a x^{(i)} + b - y^{(i)}\right) \\[1em] \dfrac{1}{m} \sum_{i=1}^{m} \mathbf{1} \cdot \left(a x^{(i)} + b - y^{(i)}\right) \end{bmatrix}$$

Regardons comment cette écriture se transforme en **un seul produit matriciel** :
1. La parenthèse $(a x^{(i)} + b - y^{(i)})$ pour tous les exemples est notre vecteur erreur **$(X\theta - Y)$** de dimension $(m \times 1)$.
2. Pour la 1ère ligne, on multiplie chaque erreur par $x^{(i)}$ et on additionne tout. Pour la 2ème ligne, on multiplie chaque erreur par $1$ et on additionne tout.
3. Or, la colonne des $x^{(i)}$ et la colonne des $1$ sont justement les colonnes de $X$ ! En **transposant** $X$ en **$X^T$** (de dimension $(n+1) \times m$), ces colonnes deviennent des **lignes** :
   $$X^T = \begin{pmatrix} x^{(1)} & x^{(2)} & \dots & x^{(m)} \\ 1 & 1 & \dots & 1 \end{pmatrix}_{((n+1) \times m)}$$
4. Quand on fait le produit matriciel $X^T \cdot (X\theta - Y)$, chaque ligne de $X^T$ multiplie le vecteur d'erreur $(X\theta - Y)$ et additionne tout automatiquement !

On obtient la formule universelle du gradient :
$$\frac{\partial J(\theta)}{\partial \theta} = \frac{1}{m} X^T (X\theta - Y)$$

**Vérification des dimensions :**
$$\underbrace{X^T}_{((n+1) \times \mathbf{m})} \cdot \underbrace{(X\theta - Y)}_{(\mathbf{m} \times 1)} \Longrightarrow \text{Vecteur de taille } \mathbf{(n + 1) \times 1}$$
Exactement la même dimension que $\theta$ ! (Une dérivée par paramètre).



---

### 4. La Descente de Gradient complète sous forme matricielle

Maintenant que $\theta$ et $\frac{\partial J(\theta)}{\partial \theta}$ sont tous les deux des vecteurs de taille $(n + 1) \times 1$, **toute la mise à jour simultanée de tous les paramètres** tient en une seule formule :

$$\theta_{t+1} = \theta_t - \alpha \frac{\partial J(\theta_t)}{\partial \theta} = \theta_t - \frac{\alpha}{m} X^T (X\theta_t - Y)$$

#### Comment ça fonctionne concrètement à chaque tour de boucle ?
Imaginons un mini-exemple avec **2 appartements** ($m = 2$, $n = 1$) où $Y = 2x + 1$ :
* Données : $(x^{(1)} = 1, y^{(1)} = 3)$ et $(x^{(2)} = 2, y^{(2)} = 5)$.
* Matrices :
  $$X = \begin{pmatrix} 1 & 1 \\ 2 & 1 \end{pmatrix}_{(2 \times 2)}, \quad Y = \begin{pmatrix} 3 \\ 5 \end{pmatrix}_{(2 \times 1)}$$
* On part de paramètres aléatoires/nuls : $\theta_0 = \begin{pmatrix} 0 \\ 0 \end{pmatrix}$, avec $\alpha = 0{,}1$ et $m = 2$.

**Itération 1 :**
1. **Prédictions ($X\theta_0$)** : $\begin{pmatrix} 1 & 1 \\ 2 & 1 \end{pmatrix} \begin{pmatrix} 0 \\ 0 \end{pmatrix} = \begin{pmatrix} 0 \\ 0 \end{pmatrix}$
2. **Erreurs ($X\theta_0 - Y$)** : $\begin{pmatrix} 0 \\ 0 \end{pmatrix} - \begin{pmatrix} 3 \\ 5 \end{pmatrix} = \begin{pmatrix} -3 \\ -5 \end{pmatrix}$ *(on sous-estime de 3 et 5)*.
3. **Gradient ($\frac{1}{2} X^T (X\theta_0 - Y)$)** :
   $$\frac{1}{2} \begin{pmatrix} 1 & 2 \\ 1 & 1 \end{pmatrix} \begin{pmatrix} -3 \\ -5 \end{pmatrix} = \frac{1}{2} \begin{pmatrix} 1(-3) + 2(-5) \\ 1(-3) + 1(-5) \end{pmatrix} = \frac{1}{2} \begin{pmatrix} -13 \\ -8 \end{pmatrix} = \begin{pmatrix} -6{,}5 \\ -4 \end{pmatrix}$$
4. **Mise à jour de $\theta$ ($\theta_1 = \theta_0 - \alpha \cdot \text{gradient}$)** :
   $$\theta_1 = \begin{pmatrix} 0 \\ 0 \end{pmatrix} - 0{,}1 \begin{pmatrix} -6{,}5 \\ -4 \end{pmatrix} = \begin{pmatrix} 0{,}65 \\ 0{,}40 \end{pmatrix}$$
   En **un seul calcul matriciel**, $a$ est passé de $0$ à $0{,}65$ et $b$ de $0$ à $0{,}40$ simultanément, se rapprochant déjà de $(2, 1)$ !

#### Implémentation complète en Python / NumPy
```python
import numpy as np

# 1. Modèle : F = X . theta
def model(X, theta):
    return X.dot(theta)

# 2. Fonction Coût : J(theta) = 1/(2m) * sum((X.theta - Y)^2)
def cost_function(X, y, theta):
    m = len(y)
    return (1 / (2 * m)) * np.sum((model(X, theta) - y) ** 2)

# 3. Gradient : (1/m) * X^T . (X.theta - Y)
def grad(X, y, theta):
    m = len(y)
    return (1 / m) * X.T.dot(model(X, theta) - y)

# 4. Descente de gradient : boucle itérative
def gradient_descent(X, y, theta, learning_rate, n_iterations):
    for _ in range(n_iterations):
        theta = theta - learning_rate * grad(X, y, theta)
    return theta
```

---

### 5. Généralisation : Régression Multiple et Régression Polynomiale

C'est ici que la forme matricielle montre toute sa puissance : **les 4 fonctions ci-dessus ne changent jamais**, quel que soit le modèle ! Seules les **dimensions de $X$ et $\theta$** s'adaptent :

1. **Régression Linéaire Multiple** (ex : $n = 3$ features : surface $x_1$, qualité $x_2$, adresse $x_3$) :
   * Modèle : $f(x) = a_1 x_1 + a_2 x_2 + a_3 x_3 + b$
   * $X$ devient de dimension **$m \times 4$** : colonnes $[x_1,\; x_2,\; x_3,\; 1]$
   * $\theta$ devient de dimension **$4 \times 1$** : $\begin{pmatrix} a_1 & a_2 & a_3 & b \end{pmatrix}^T$
   * Et $X \cdot \theta$ calcule exactement $a_1 x_1 + a_2 x_2 + a_3 x_3 + b$ !

2. **Régression Polynomiale** (ex : une courbe du 2nd degré $f(x) = a x^2 + b x + c$) :
   * Même si le graphique forme une **courbe** (parabole) et non plus une droite, le modèle reste linéaire par rapport aux paramètres $a, b, c$.
   * L'astuce consiste à ajouter $x^2$ comme une **nouvelle colonne (*feature*)** dans la matrice $X$ !
   * $X$ devient de dimension **$m \times 3$** : colonnes $[x^2,\; x,\; 1]$
   * $\theta$ devient de dimension **$3 \times 1$** : $\begin{pmatrix} a \\ b \\ c \end{pmatrix}$
   * Le produit matriciel $X \cdot \theta$ donne automatiquement :
     $$\begin{pmatrix} (x^{(1)})^2 & x^{(1)} & 1 \\ \vdots & \vdots & \vdots \\ (x^{(m)})^2 & x^{(m)} & 1 \end{pmatrix} \cdot \begin{pmatrix} a \\ b \\ c \end{pmatrix} = \begin{pmatrix} a(x^{(1)})^2 + b x^{(1)} + c \\ \vdots \\ a(x^{(m)})^2 + b x^{(m)} + c \end{pmatrix}$$
   * **Bilan :** Il suffit de rajouter des colonnes dans $X$ ($x^2, x^3, \dots$) et d'agrandir $\theta$ en conséquence — tout le reste (`model`, `cost_function`, `grad`, `gradient_descent`) fonctionne sans modifier une seule ligne de code !

---

# English Version

## 1. Machine Learning Fundamentals

### What is Machine Learning?
**Machine Learning** is a branch of artificial intelligence that consists of programming a machine to learn how to solve a problem from **data** (experience), without having to explicitly hard-code every business rule by hand.

In short:
* **Traditional programming:** Data + Human-written rules $\rightarrow$ Results.
* **Machine Learning:** Data + Expected results $\rightarrow$ The machine finds the rules (the model).

---

### Supervised Learning
In supervised learning, the algorithm is given a training dataset that is already **labeled** (the correct answer is already known for each example). The model tries to learn the mathematical relationship between the inputs ($X$, the *features*) and the output ($y$, the *target*).

It is divided into two main families:

#### 1. Regression
* **Goal:** Predict a **continuous numerical value** (a number that can take infinitely many values).
* **Concrete examples:** Predicting the price of a car based on its mileage (`ft_linear_regression`), estimating tomorrow's temperature, or predicting an apartment's price.

#### 2. Classification
* **Goal:** Predict a **discrete category** (a class from a finite set of choices).
* **Concrete examples:** Determining which Hogwarts house a student belongs to (`dslr`), detecting whether an email is spam or not, or recognizing a handwritten digit.

---

### Unsupervised Learning
In unsupervised learning, the algorithm is given raw data **without labels** (no answers are provided beforehand). The machine must explore the data on its own to discover its hidden structure.

* **Concrete examples:**
  * **Clustering:** Grouping customers with similar purchasing behaviors without knowing the groups in advance (e.g., *K-means* algorithm).
  * **Anomaly detection:** Spotting an unusual fraudulent bank transaction.
  * **Dimensionality reduction:** Compressing complex data while keeping the essential information.

---

## 2. Key Steps and Components of Machine Learning

To build a supervised learning algorithm, we rely on 4 fundamental components:

### 1. The Dataset $(X, y)$
The *dataset* is the data table used to train the model. It is split into two parts:
* **The *target* ($y$):** the target value we want to predict (e.g., the price of an apartment). It forms a column vector $y \in \mathbb{R}^{m \times 1}$.
* **The *features* ($X$):** the input variables (characteristics) used to make the prediction (e.g., area, quality, street address). They form a matrix $X \in \mathbb{R}^{m \times n}$.

**Notation conventions:**
* **$m$:** the number of **examples** (the number of rows in the dataset).
* **$n$:** the number of ***features*** (the number of input columns, i.e., total columns minus the *target* column).
* **Referring to a specific cell:** we write $x_{\text{feature}}^{(\text{example})}$ for the value of a given *feature* for a specific example. For instance, $x_3^{(2)}$ corresponds to the 3rd *feature* of the 2nd example.

![Apartment Dataset Example](images/dataset_exemple.jpg)

![Matrix Representation of the Dataset (x, y)](images/dataset_matrices.jpg)

---

### 2. The Model and its Parameters
The **model** is the mathematical function $f(x)$ that establishes the relationship between the *features* $X$ and the prediction.
* It relies on **parameters** ($a$, $b$, $c$, etc.) — for example $f(x) = ax + b$ for a linear model, or $f(x) = ax^2 + bx + c$ for a polynomial model.
* Initially, these parameters are chosen arbitrarily: the whole point of training is to find their optimal values.

---

### 3. The Cost Function
The **cost function** measures the model's error: it quantifies the difference between the **true values** ($y$) in the dataset and the **predicted values** from the model ($f(x)$).
* The lower the cost function output, the closer the model's predictions are to reality.
* The goal of training is therefore to find the parameters ($a, b, c, \dots$) that make this cost as small as possible.

---

### 4. The Cost Minimization Algorithm
This is the optimization algorithm that automatically adjusts the model's parameters ($a, b, c, \dots$) to **minimize the cost function**.
* **Classic example:** **Gradient Descent**, which updates the parameters step by step in the direction that decreases the error the most, until it converges to a minimum.

---

## 3. Solving a First Model: Linear Regression

Here is how the 4 key components come together in practice to solve a simple linear regression problem (with a single *feature* $x$):

### Step 1: Define the Dataset
We start by preparing our dataset with:
* The **features** $x$ (the input, e.g., area or mileage).
* The **target** $y$ (the true value to predict, e.g., price).

### Step 2: Define the Model and its Initial Parameters
In the case of simple linear regression, the model is the equation of a straight line:
$$f(x) = ax + b$$
* We start by choosing **default initial parameters** for $a$ (the slope) and $b$ (the y-intercept).
* This gives us an initial line on the graph, which is usually inaccurate at first.

### Step 3: Build and Plot the Cost Function $J(a, b)$
To know whether our line is good or bad, we compute the **errors** on each example $i$ (from $1$ to $m$):
$$\text{error}^{(i)} = f(x^{(i)}) - y^{(i)}$$

* **Why square the error?**
  The differences $f(x^{(i)}) - y^{(i)}$ can be **positive** (prediction too high) or **negative** (prediction too low). If we simply added them together, they would cancel each other out.
  We could take the absolute value $|f(x^{(i)}) - y^{(i)}|$, but we prefer **squaring the error**: $(f(x^{(i)}) - y^{(i)})^2$. Besides making all errors positive, squaring yields a smooth mathematical function (easy to differentiate) and penalizes large errors more heavily.

> **💡 What is Euclidean distance?**
> The **Euclidean distance** is simply the "straight-line" distance ("as the crow flies") between two points, derived from the Pythagorean theorem.
> For each point $i$, the difference $(f(x^{(i)}) - y^{(i)})^2$ represents the squared vertical distance between the prediction and the true value. When we sum all these squared errors over the $m$ examples, it corresponds to the squared overall Euclidean distance between our vector of predictions and the vector of true values $y$.

* **The function $J(a, b)$:**
  We combine all these errors into a single cost function, conventionally denoted **$J$**. Since the dataset values $(x^{(i)}, y^{(i)})$ are fixed, **$J$ depends only on the model parameters $a$ and $b$**:
  $$J(a, b) = \frac{1}{2m} \sum_{i=1}^{m} \left(f(x^{(i)}) - y^{(i)}\right)^2$$
  *(We divide by $m$ to obtain an average error independent of the number of rows, and the factor $\frac{1}{2}$ is a convenient trick that simplifies the math when differentiating the square).*

* **Plotting the cost function:**
  If we plot $J$ as a function of $a$ (or in 3D as a function of $a$ and $b$), we get a **bowl-shaped** curve (a convex parabola) that has a single lowest point: the **minimum**.

### Step 4: Find the Minimum of $J$
The goal is now to find the values of $a$ (and $b$) for which the cost function $J(a, b)$ reaches its **minimum**. Two main approaches exist for this:

#### Option A: Ordinary Least Squares
* **What is it?** The name "least squares" literally means trying to **make the sum of squared errors as small as possible**.
* **How does it work?** Since $J(a, b)$ has a parabola/bowl shape, its lowest point is exactly where the slope (the derivative) is zero ($\frac{\partial J}{\partial a} = 0$ and $\frac{\partial J}{\partial b} = 0$). Ordinary least squares solves this equation algebraically to **directly obtain the exact formula** for the best parameters $a$ and $b$, in one shot, without trial and error.
* **Limitation:** It is exact and fast on small datasets, but becomes far too computationally expensive as soon as there are many *features* $n$ (or for non-linear models).

#### Option B: Gradient Descent
* **What is it?** It is an **iterative** algorithm (proceeding step by step) to find the minimum of a cost function.
* **The intuition:** Imagine you are in thick fog on the side of a valley (the bowl-shaped curve of $J$) and want to reach the bottom of the valley (the minimum). You cannot see the whole map, but you can feel the **slope** under your feet:
  1. You compute the current slope of $J$ with respect to parameter $a$ (this is the **gradient**, i.e., the derivative).
  2. You take a small step in the **opposite direction of the slope** (to go downhill):
     * If the slope goes up to the right (positive derivative), you **decrease** $a$ to move toward the bottom.
     * If the slope goes down to the right (negative derivative), you **increase** $a$ to move toward the bottom.
  3. You repeat this update in a loop:
     $$a := a - \alpha \frac{\partial J}{\partial a}$$
     *(where $\alpha$, called the **learning rate**, controls the size of each step).*
* **Advantage:** It gradually converges toward the minimum of $J$ where the slope becomes zero, and this method scales very well even with huge amounts of data and *features* (it is the foundation of training in Machine Learning and Deep Learning).

---

## 4. Gradient Descent in Detail

**Gradient Descent** is an iterative optimization algorithm that seeks to find the parameters minimizing a cost function $J$.
* If the cost function is **convex** (bowl-shaped with a single bottom, as in linear regression), gradient descent converges to the **global minimum** (the best possible result).
* *(Important caveat: if the function is non-convex and has multiple hills and valleys, the algorithm can stop in a **local minimum** depending on its starting point).*

### 1. The Mountain Analogy
Imagine you are at the summit or on the side of a mountain in the fog and want to reach the lowest point of the valley:
1. **Initialization:** We start from a random (or default) point for our initial parameters $a$ and $b$.
2. **Slope calculation:** We compute the **derivative** (the slope) of the cost function $J$ with respect to $a$ and $b$ at our current position. This tells us which way is downhill.
3. **Take a step:** We adjust $a$ and $b$ in the downhill direction, with a step proportional to the **learning rate** ($\alpha$).
4. **Repeat in a loop:** We repeat steps 2 and 3 until we reach the bottom of the valley (where the slope becomes zero).

![Mountain analogy for gradient descent](images/descente_gradient_3d.jpg)

---

### 2. Mini-Tutorial: How to Compute a Derivative (and the Gradient)?

#### What is a derivative?
The derivative of a function $f(x)$, denoted $f'(x)$ or $\frac{df}{dx}$, measures **the slope of the curve** at a specific point:
* If $f'(x) > 0$: the curve is **going up**.
* If $f'(x) < 0$: the curve is **going down**.
* If $f'(x) = 0$: the curve is **flat** (we are at a minimum or a maximum!).

#### The 4 Basic Derivative Rules
| Function | Derivative | Example |
| :--- | :--- | :--- |
| A constant $c$ | $0$ | $(5)' = 0$ |
| $a \cdot x$ | $a$ | $(3x)' = 3$ |
| $x^n$ | $n \cdot x^{n-1}$ | $(x^2)' = 2x$ |
| Composite function $(u(x))^2$ *(chain rule)* | $2 \cdot u'(x) \cdot u(x)$ | $\big((3x + 1)^2\big)' = 2 \cdot 3 \cdot (3x + 1)$ |

#### Partial Derivative and Gradient
Since our cost function $J(a, b)$ depends on **two parameters** ($a$ and $b$), we don't take a single ordinary derivative, but two **partial derivatives** (written with the $\partial$ symbol):
* $\frac{\partial J}{\partial a}$: we differentiate with respect to **$a$**, treating **$b$ as a simple constant** (so its derivative is $0$).
* $\frac{\partial J}{\partial b}$: we differentiate with respect to **$b$**, treating **$a$ as a simple constant**.

The **gradient** of $J$, denoted $\nabla J$, is simply the vector that groups these partial derivatives together:
$$\nabla J(a, b) = \begin{pmatrix} \frac{\partial J}{\partial a} \\ \frac{\partial J}{\partial b} \end{pmatrix}$$
This vector points in the direction where $J$ **increases** the fastest. So to **go downhill**, we simply move in the opposite direction ($-\nabla J$).

---

### 3. Understanding the Iterative Formula (with Examples)

To update parameter $a$ step by step, we use the following formula inside a loop:

$$a_{t+1} = a_t - \alpha \frac{\partial J}{\partial a}(a_t, b_t)$$

*(Note: we use index $t$ for the loop iteration number so as not to confuse it with index $i$, which refers to rows in the dataset).*

**What does each part do?**
* **$a_t$**: the current value of the parameter at step $t$.
* **$a_{t+1}$**: the new value of the parameter after the step.
* **$\alpha$ (*learning rate*)**: this is a **hyperparameter** (a value that *we* choose before training). Note: $\alpha$ is not directly the step size, but a **multiplier** applied to the slope ($\text{step} = \alpha \times \text{slope}$). Thus, the closer we get to the bottom (where the slope is small), the smaller the steps automatically become!
* **The $-$ sign**: it ensures we always move opposite to the slope (to go downhill).

#### Step-by-Step Concrete Example
Imagine a very simple cost function with a single parameter: $J(a) = a^2$.
Its minimum is clearly at $a = 0$ (where $J(0) = 0$). Its derivative (slope) is $\frac{dJ}{da} = 2a$.

* **Case 1: Starting to the right of the minimum ($a_0 = 4$) with $\alpha = 0.1$**
  * **Iteration 0:** slope $= 2 \times 4 = 8$ (positive, going up to the right).
    $$a_1 = 4 - 0.1 \times 8 = 4 - 0.8 = 3.2$$
  * **Iteration 1:** slope $= 2 \times 3.2 = 6.4$.
    $$a_2 = 3.2 - 0.1 \times 6.4 = 2.56$$
  * **Iteration 2:** slope $= 2 \times 2.56 = 5.12$.
    $$a_3 = 2.56 - 0.1 \times 5.12 = 2.048$$
  * We progressively move closer to $0$!

* **Case 2: Starting to the left of the minimum ($a_0 = -4$) with $\alpha = 0.1$**
  * **Iteration 0:** slope $= 2 \times (-4) = -8$ (negative, going down to the right).
    $$a_1 = -4 - 0.1 \times (-8) = -4 + 0.8 = -3.2$$
  * Thanks to the **minus** sign in front of $\alpha$, $-8$ becomes $+0.8$: we indeed move toward $0$!

---

### 4. The Importance of the *Learning Rate* ($\alpha$)
The choice of $\alpha$ determines the speed and success of convergence:
* **If $\alpha$ is too large:** the steps are huge, the algorithm overshoots the minimum at every iteration, oscillates more and more wildly, and **diverges** instead of converging.
  * *Example on $J(a) = a^2$ with $a_0 = 4$ and $\alpha = 1.1$:* $a_1 = 4 - 1.1 \times 8 = -4.8$, then $a_2 = +5.76$, then $-6.91 \dots$ We move away from the minimum!
* **If $\alpha$ is too small:** the algorithm descends toward the minimum, but at a snail's pace, requiring a massive number of iterations (very slow).
  * *Example with $\alpha = 0.001$:* $a_1 = 4 - 0.001 \times 8 = 3.992 \dots$
* **In practice:** you need to test several values (e.g., $0.1$, $0.01$, $0.001$, etc.) and observe the curve of $J$ over iterations to pick the best $\alpha$.

---

### 5. Computing the Gradient for Linear Regression ($f(x) = ax + b$)

Let's go back to our cost function:
$$J(a, b) = \frac{1}{2m} \sum_{i=1}^{m} \left(a x^{(i)} + b - y^{(i)}\right)^2$$

Applying the chain rule $(u)^2 \rightarrow 2 \cdot u' \cdot u$ to each term in the sum:

1. **Partial derivative with respect to $a$** *(here $u(a) = a x^{(i)} + b - y^{(i)}$, so $u'(a) = x^{(i)}$)*:
   $$\frac{\partial J}{\partial a} = \frac{1}{2m} \sum_{i=1}^{m} 2 \cdot x^{(i)} \left(a x^{(i)} + b - y^{(i)}\right) = \frac{1}{m} \sum_{i=1}^{m} x^{(i)} \left(a x^{(i)} + b - y^{(i)}\right)$$
   *(The $2$ from the derivative cancels out the $\frac{1}{2}$ in front of the sum).*

2. **Partial derivative with respect to $b$** *(here $u(b) = a x^{(i)} + b - y^{(i)}$, so $u'(b) = 1$)*:
   $$\frac{\partial J}{\partial b} = \frac{1}{2m} \sum_{i=1}^{m} 2 \cdot 1 \left(a x^{(i)} + b - y^{(i)}\right) = \frac{1}{m} \sum_{i=1}^{m} \left(a x^{(i)} + b - y^{(i)}\right)$$

#### Simultaneous Update in the Training Loop
At each iteration $t$, it is crucial to compute both gradients using the **same** current values $a_t$ and $b_t$, and then update them **at the same time**:

```python
# Conceptual example of a gradient descent loop
a = 0.0
b = 0.0
alpha = 0.01

for t in range(1000):
    # 1. Compute gradients using current values of a and b
    grad_a = (1 / m) * sum(x[i] * (a * x[i] + b - y[i]) for i in range(m))
    grad_b = (1 / m) * sum((a * x[i] + b - y[i]) for i in range(m))

    # 2. Simultaneous update of a and b
    a = a - alpha * grad_a
    b = b - alpha * grad_b
```

---

## 5. Matrices and NumPy for Machine Learning

### 1. What is a Matrix and How Does it Relate to ML?
A **matrix** is a rectangular grid of numbers organized into **rows** and **columns** (a 2-dimensional array).

**Why is it essential in Machine Learning?**
* **Representing data and parameters:** Our input data (*features* $X$) forms a matrix, our targets ($y$) form a column vector, and the model's parameters ($a, b, \dots$, often denoted $\theta$) can also be grouped into a vector/matrix.
* **Vectorizing computations (with NumPy):** Instead of writing Python `for` loops (which are slow on large datasets), matrix algebra lets us compute predictions, cost, and gradients for **all examples at once**, blazingly fast and in just a few lines of code.

---

### 2. Matrix Dimensions (`np.array` and `.shape`)
By convention (both in math and in NumPy), we always express the dimensions of a matrix in this order:
$$\text{Dimension} = (\text{number of rows} \times \text{number of columns})$$
*(For example, an $n \times m$ matrix has $n$ rows and $m$ columns. In our ML notation from Section 2, the dataset $X$ has $m$ examples and $n$ features, so its shape is $m \times n$).*

In Python with the **NumPy** library, we create a matrix with `np.array()` (a list of rows) and check its dimensions with `.shape`:

```python
import numpy as np

# Matrix with 3 rows and 2 columns (shape 3 x 2)
A = np.array([
    [1, 2],
    [3, 4],
    [5, 6]
])

print(A.shape)  # Output: (3, 2) -> 3 rows, 2 columns
```

---

### 3. Matrix Transpose
**Transposing** a matrix $A$ (denoted $A^T$) means **swapping its rows and columns**: the 1st row becomes the 1st column, the 2nd row becomes the 2nd column, and so on.
If $A$ has dimensions $(m \times n)$, then $A^T$ will have dimensions $(n \times m)$.

* **By hand:**
  $$A = \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{pmatrix}_{(2 \times 3)} \quad \Longrightarrow \quad A^T = \begin{pmatrix} 1 & 4 \\ 2 & 5 \\ 3 & 6 \end{pmatrix}_{(3 \times 2)}$$

* **With NumPy:** simply use `.T` (or `np.transpose(A)`).
  ```python
  A_T = A.T
  print(A_T.shape)  # Changes from (3, 2) to (2, 3)
  ```

---

### 4. Matrix Addition and Subtraction
* **In mathematics:** Addition ($A + B$) and subtraction ($A - B$) are performed **element-wise**. Therefore, they are **only possible if both matrices have the exact same dimensions**.
  $$\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix} + \begin{pmatrix} 10 & 20 \\ 30 & 40 \end{pmatrix} = \begin{pmatrix} 11 & 22 \\ 33 & 44 \end{pmatrix}$$

* **With NumPy (*Broadcasting*):** Unlike strict math, NumPy sometimes lets you add or subtract arrays of different shapes thanks to **broadcasting**. NumPy automatically "stretches" the smaller array (e.g., a single scalar or a $3 \times 1$ matrix) so that it matches the other.
  ```python
  A = np.array([[1, 2], [3, 4]])  # (2, 2)
  B = np.array([[10], [20]])      # (2, 1)

  # NumPy stretches B across both columns -> [[10, 10], [20, 20]]
  print(A + B)
  # [[11, 12],
  #  [23, 24]]
  ```
  *(Warning: if the shapes are incompatible and cannot be broadcast, such as `(3, 2)` and `(2, 3)`, NumPy raises a `ValueError`).*

---

### 5. Matrix Multiplication (and the Transpose Trick)
> ⚠️ **Watch out in NumPy:** `A * B` performs **element-wise** multiplication (which follows the same rules as addition). True **matrix multiplication** is written `A.dot(B)` or `A @ B`.

#### Dimension Rule
To multiply a matrix $A$ by a matrix $B$ ($A \cdot B$), **the number of columns in $A$ must equal the number of rows in $B$**:
$$(m \times \mathbf{n}) \cdot (\mathbf{n} \times p) \Longrightarrow (m \times p)$$
* The two inner dimensions ($\mathbf{n}$) must be **identical**.
* The result will have dimensions **rows of $A$** $\times$ **columns of $B$** ($m \times p$).
* *Note:* Matrix multiplication is **not commutative** ($A \cdot B \neq B \cdot A$).

#### The Transpose Trick When Dimensions Don't Match
If you want to multiply two matrices together but their dimensions don't align, you can **transpose one of the two matrices** so the inner dimensions match!

* **Example:** Let $A$ be of size $(3 \times 2)$ and $B$ of size $(3 \times 2)$.
  * $A \cdot B$ is **impossible**: $(3 \times \mathbf{2}) \cdot (\mathbf{3} \times 2)$ because $2 \neq 3$.
  * By transposing $A$ into $A^T$ of size $(2 \times 3)$:
    $$A^T \cdot B : (2 \times \mathbf{3}) \cdot (\mathbf{3} \times 2) \Longrightarrow (2 \times 2) \text{ matrix}$$
  * Or by transposing $B$ into $B^T$ of size $(2 \times 3)$:
    $$A \cdot B^T : (3 \times \mathbf{2}) \cdot (\mathbf{2} \times 3) \Longrightarrow (3 \times 3) \text{ matrix}$$

* **In NumPy:**
  ```python
  A = np.array([[1, 2], [3, 4], [5, 6]])  # (3, 2)
  B = np.array([[1, 1], [2, 2], [3, 3]])  # (3, 2)

  # A.dot(B) -> Error! (3, 2) and (3, 2) are incompatible
  C = A.T.dot(B)  # or A.T @ B -> (2, 3) @ (3, 2) = (2, 2)
  D = A.dot(B.T)  # or A @ B.T -> (3, 2) @ (2, 3) = (3, 3)
  ```

---

## 6. Matrix Representation of Regression (Vectorization)

The goal is to rewrite **all the formulas** of our regression (the model, the cost function, the gradient, and gradient descent) in terms of **matrices and vectors**.
Why? Because this makes the formulas universal: whether we have 1 *feature* or 100, or even a complex polynomial model, the code and equations remain **strictly identical**!

---

### 1. The Model in Matrix Form ($F = X \cdot \theta$) and the Role of Bias

#### The Problem to Solve
For a dataset of $m$ examples and $n = 1$ *feature*, our model predicts for each example $i$:
$$f(x^{(i)}) = a \cdot x^{(i)} + b$$

We want to compute **all predictions at once** in a vector $F$ (of shape $m \times 1$):
$$F = \begin{pmatrix} f(x^{(1)}) \\ f(x^{(2)}) \\ \vdots \\ f(x^{(m)}) \end{pmatrix} = X \cdot \theta$$

#### 💡 What is Bias (and Why Add a Column of `1`s to $X$)?
In $f(x) = ax + b$:
* **$a$** multiplies the *feature* $x$ (it is the weight of $x$).
* **$b$** is a constant term called the **bias** (or *intercept*). It allows the line to shift up or down instead of being forced to pass through the origin $(0, 0)$. *(For example, the price of a product or property often has a fixed base value even when the variable $x$ is $0$).*

The catch with writing a matrix product $X \cdot \theta$ is that in matrix multiplication, every parameter in $\theta$ **must** multiply a number from a column of $X$. Yet $b$ stands alone!
**The trick:** since $b = b \times \mathbf{1}$, we append a **column filled with `1`s** (the bias column) to the matrix $X$. Thus:
$$a \cdot x^{(i)} + b \cdot \mathbf{1} = \begin{pmatrix} x^{(i)} & \mathbf{1} \end{pmatrix} \cdot \begin{pmatrix} a \\ b \end{pmatrix}$$

#### Dimensions of $X$, $\theta$, and $F$
If the initial dataset has $m$ examples (rows) and $n$ *features* (columns), after adding the column of `1`s:
* **$X$** has shape **$m \times (n + 1)$**: the $n$ *feature* columns + the column of `1`s.
* **$\theta$** (parameter vector) has shape **$(n + 1) \times 1$**: the $n$ *feature* parameters + the bias $b$.
* **$F = X \cdot \theta$** has shape **$(m \times (n + 1)) \cdot ((n + 1) \times 1) = (m \times 1)$**: a vector containing all $m$ predictions!

*Example for $n = 1$ feature ($f(x) = ax + b$):*
$$X = \begin{pmatrix} x^{(1)} & 1 \\ x^{(2)} & 1 \\ \vdots & \vdots \\ x^{(m)} & 1 \end{pmatrix}_{(m \times 2)} \quad \theta = \begin{pmatrix} a \\ b \end{pmatrix}_{(2 \times 1)} \quad \Longrightarrow \quad F = X \cdot \theta = \begin{pmatrix} a x^{(1)} + b \\ a x^{(2)} + b \\ \vdots \\ a x^{(m)} + b \end{pmatrix}_{(m \times 1)}$$

---

### 2. The Cost Function in Matrix Form: $J(\theta)$

We start from our standard cost function (transforming only the **right-hand side** of the equation):
$$J(a, b) = \frac{1}{2m} \sum_{i=1}^{m} \left(f(x^{(i)}) - y^{(i)}\right)^2$$

Since:
* The vector $X\theta$ (shape $m \times 1$) holds all predictions $f(x^{(i)})$,
* The vector $Y$ (shape $m \times 1$) holds all true values $y^{(i)}$,

then the simple subtraction **$X\theta - Y$** computes the **vector of $m$ errors** (shape $m \times 1$) in one shot. All that remains is to square each error and sum them up:
$$J(\theta) = \frac{1}{2m} \sum (X\theta - Y)^2$$

> *(Note: in pure linear algebra without the $\sum$ symbol, the sum of squares of a vector $E = X\theta - Y$ is also written $E^T \cdot E$, so $J(\theta) = \frac{1}{2m}(X\theta - Y)^T(X\theta - Y)$, yielding a single $1 \times 1$ scalar. In NumPy: `np.sum((X @ theta - Y) ** 2) / (2 * m)`.)*

---

### 3. The Gradient in Matrix Form: $\frac{\partial J(\theta)}{\partial \theta}$

Earlier, we derived the two partial derivatives separately:
$$\begin{bmatrix} \dfrac{\partial J(a, b)}{\partial a} \\[1em] \dfrac{\partial J(a, b)}{\partial b} \end{bmatrix} = \begin{bmatrix} \dfrac{1}{m} \sum_{i=1}^{m} x^{(i)} \left(a x^{(i)} + b - y^{(i)}\right) \\[1em] \dfrac{1}{m} \sum_{i=1}^{m} \mathbf{1} \cdot \left(a x^{(i)} + b - y^{(i)}\right) \end{bmatrix}$$

Let's see how this expression turns into **a single matrix product**:
1. The term $(a x^{(i)} + b - y^{(i)})$ across all examples is our error vector **$(X\theta - Y)$** of shape $(m \times 1)$.
2. For the 1st row, we multiply each error by $x^{(i)}$ and sum everything up. For the 2nd row, we multiply each error by $1$ and sum everything up.
3. Notice that the column of $x^{(i)}$ values and the column of $1$s are precisely the columns of $X$! By **transposing** $X$ into **$X^T$** (shape $(n+1) \times m$), those columns become **rows**:
   $$X^T = \begin{pmatrix} x^{(1)} & x^{(2)} & \dots & x^{(m)} \\ 1 & 1 & \dots & 1 \end{pmatrix}_{((n+1) \times m)}$$
4. When we compute the matrix product $X^T \cdot (X\theta - Y)$, each row of $X^T$ multiplies the error vector $(X\theta - Y)$ and sums everything automatically!

We get the universal gradient formula:
$$\frac{\partial J(\theta)}{\partial \theta} = \frac{1}{m} X^T (X\theta - Y)$$

**Dimension check:**
$$\underbrace{X^T}_{((n+1) \times \mathbf{m})} \cdot \underbrace{(X\theta - Y)}_{(\mathbf{m} \times 1)} \Longrightarrow \text{Vector of size } \mathbf{(n + 1) \times 1}$$
The exact same shape as $\theta$! (One derivative per parameter).

---

### 4. Complete Gradient Descent in Matrix Form

Now that $\theta$ and $\frac{\partial J(\theta)}{\partial \theta}$ are both vectors of size $(n + 1) \times 1$, **the entire simultaneous update of all parameters** fits in a single formula:

$$\theta_{t+1} = \theta_t - \alpha \frac{\partial J(\theta_t)}{\partial \theta} = \theta_t - \frac{\alpha}{m} X^T (X\theta_t - Y)$$

#### How Does This Work in Practice at Each Loop Iteration?
Let's imagine a tiny example with **2 apartments** ($m = 2$, $n = 1$) where $Y = 2x + 1$:
* Data: $(x^{(1)} = 1, y^{(1)} = 3)$ and $(x^{(2)} = 2, y^{(2)} = 5)$.
* Matrices:
  $$X = \begin{pmatrix} 1 & 1 \\ 2 & 1 \end{pmatrix}_{(2 \times 2)}, \quad Y = \begin{pmatrix} 3 \\ 5 \end{pmatrix}_{(2 \times 1)}$$
* We start from random/zero parameters: $\theta_0 = \begin{pmatrix} 0 \\ 0 \end{pmatrix}$, with $\alpha = 0.1$ and $m = 2$.

**Iteration 1:**
1. **Predictions ($X\theta_0$):** $\begin{pmatrix} 1 & 1 \\ 2 & 1 \end{pmatrix} \begin{pmatrix} 0 \\ 0 \end{pmatrix} = \begin{pmatrix} 0 \\ 0 \end{pmatrix}$
2. **Errors ($X\theta_0 - Y$):** $\begin{pmatrix} 0 \\ 0 \end{pmatrix} - \begin{pmatrix} 3 \\ 5 \end{pmatrix} = \begin{pmatrix} -3 \\ -5 \end{pmatrix}$ *(we underestimate by 3 and 5)*.
3. **Gradient ($\frac{1}{2} X^T (X\theta_0 - Y)$):**
   $$\frac{1}{2} \begin{pmatrix} 1 & 2 \\ 1 & 1 \end{pmatrix} \begin{pmatrix} -3 \\ -5 \end{pmatrix} = \frac{1}{2} \begin{pmatrix} 1(-3) + 2(-5) \\ 1(-3) + 1(-5) \end{pmatrix} = \frac{1}{2} \begin{pmatrix} -13 \\ -8 \end{pmatrix} = \begin{pmatrix} -6.5 \\ -4 \end{pmatrix}$$
4. **Updating $\theta$ ($\theta_1 = \theta_0 - \alpha \cdot \text{gradient}$):**
   $$\theta_1 = \begin{pmatrix} 0 \\ 0 \end{pmatrix} - 0.1 \begin{pmatrix} -6.5 \\ -4 \end{pmatrix} = \begin{pmatrix} 0.65 \\ 0.40 \end{pmatrix}$$
   In **a single matrix operation**, $a$ went from $0$ to $0.65$ and $b$ from $0$ to $0.40$ simultaneously, already moving closer to $(2, 1)$!

#### Full Implementation in Python / NumPy
```python
import numpy as np

# 1. Model: F = X . theta
def model(X, theta):
    return X.dot(theta)

# 2. Cost Function: J(theta) = 1/(2m) * sum((X.theta - Y)^2)
def cost_function(X, y, theta):
    m = len(y)
    return (1 / (2 * m)) * np.sum((model(X, theta) - y) ** 2)

# 3. Gradient: (1/m) * X^T . (X.theta - Y)
def grad(X, y, theta):
    m = len(y)
    return (1 / m) * X.T.dot(model(X, theta) - y)

# 4. Gradient Descent: iterative loop
def gradient_descent(X, y, theta, learning_rate, n_iterations):
    for _ in range(n_iterations):
        theta = theta - learning_rate * grad(X, y, theta)
    return theta
```

---

### 5. Generalization: Multiple Regression and Polynomial Regression

This is where the matrix formulation shows its true power: **the 4 functions above never change**, regardless of the model! Only the **dimensions of $X$ and $\theta$** adapt:

1. **Multiple Linear Regression** (e.g., $n = 3$ features: area $x_1$, quality $x_2$, address $x_3$):
   * Model: $f(x) = a_1 x_1 + a_2 x_2 + a_3 x_3 + b$
   * $X$ becomes of shape **$m \times 4$**: columns $[x_1,\; x_2,\; x_3,\; 1]$
   * $\theta$ becomes of shape **$4 \times 1$**: $\begin{pmatrix} a_1 & a_2 & a_3 & b \end{pmatrix}^T$
   * And $X \cdot \theta$ computes $a_1 x_1 + a_2 x_2 + a_3 x_3 + b$ directly!

2. **Polynomial Regression** (e.g., a 2nd-degree curve $f(x) = a x^2 + b x + c$):
   * Even though the graph forms a **curve** (a parabola) rather than a straight line, the model remains linear with respect to the parameters $a, b, c$.
   * The trick is to add $x^2$ as a **new column (*feature*)** in the matrix $X$!
   * $X$ becomes of shape **$m \times 3$**: columns $[x^2,\; x,\; 1]$
   * $\theta$ becomes of shape **$3 \times 1$**: $\begin{pmatrix} a \\ b \\ c \end{pmatrix}$
   * The matrix product $X \cdot \theta$ automatically gives:
     $$\begin{pmatrix} (x^{(1)})^2 & x^{(1)} & 1 \\ \vdots & \vdots & \vdots \\ (x^{(m)})^2 & x^{(m)} & 1 \end{pmatrix} \cdot \begin{pmatrix} a \\ b \\ c \end{pmatrix} = \begin{pmatrix} a(x^{(1)})^2 + b x^{(1)} + c \\ \vdots \\ a(x^{(m)})^2 + b x^{(m)} + c \end{pmatrix}$$
   * **Takeaway:** You only need to add columns to $X$ ($x^2, x^3, \dots$) and expand $\theta$ accordingly — everything else (`model`, `cost_function`, `grad`, `gradient_descent`) works without changing a single line of code!





