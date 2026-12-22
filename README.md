# Sujet 13 : Recherche d'Images par Similarité Visuelle (CBIR)

Ce projet implémente un système complet de **Recherche d'Images par le Contenu (Content-Based Image Retrieval - CBIR)** basé sur la similarité visuelle sur la base de données **Caltech-101** (9 144 images réparties en 102 catégories).

---

##  Architecture et Déroulement du Projet

Le système respecte rigoureusement les 4 étapes du cahier des charges :

```
                                  PIPELINE CBIR
                                  
 [Image Requête] ────────► [1. Prétraitement] ──────► [2. Extraction Signature]
                                   │                              │
                     - Redimensionnement 128x128      - Histogramme HSV (128 dims)
                     - Espaces HSV & Grayscale        - Texture GLCM & LBP (263 dims)
                                                                  │
                                                                  ▼
 [Base Caltech-101] ───► [3. Indexation / Matrice Ref] ──► [4. Reconnaissance]
                                 (9144 x 391)                     │
                                                      - Distance de Bhattacharyya
                                                      - Distance Euclidienne / Chi2
                                                                  │
                                                                  ▼
                                                      [Top-N Images Similaires]
```

### 1. Phase de Prétraitement (Preprocessing)
- **Redimensionnement uniforme** : Toutes les images sont ramenées à une taille standardisée de $128 \times 128$ pixels par interpolation surfacique (`cv2.INTER_AREA`).
- **Conversions d'espaces colorimétriques** :
  - **Espace HSV (Teinte, Saturation, Valeur)** : Séparation optimale de la composante chromatique (Teinte $H \in [0, 180[$) de la luminosité ($V \in [0, 256[$) et de la pureté ($S \in [0, 256[$), insensible aux ombres et aux variations d'éclairage.
  - **Niveaux de gris (Grayscale)** : Préparation pour l'analyse spectrale et spatiale des micro-textures.

### 2. Extraction de Caractéristiques (Feature Extraction)
Génération d'une signature visuelle globale à **391 dimensions** combinant :
- **Histogramme de Couleur HSV 3D (128 dimensions)** :
  - Quantification en $8 \times 4 \times 4$ bins (8 pour H, 4 pour S, 4 pour V).
  - Normalisation $L_1$ ($\sum_{i} P_i = 1$) formant une distribution discrète de probabilité.
- **Descripteurs de Texture Globaux (263 dimensions)** :
  - **LBP (Local Binary Patterns) à 8 voisins (256 dimensions)** : Encode les micro-structures locales (bords, coins, aplats, taches) sous forme d'histogramme de fréquences.
  - **GLCM (Matrice de Co-occurrence des Niveaux de Gris) & Descripteurs de Haralick (5 dimensions)** :
    - Calculée sur 4 orientations spatiales ($0^\circ, 45^\circ, 90^\circ, 135^\circ$).
    - Extraction des 5 moments classiques :
      1. *Contraste* : Mesure la variance locale des intensités.
      2. *Dissimilarité* : Variation absolue moyenne.
      3. *Homogénéité (IDM)* : Clarté diagonale de la texture.
      4. *Énergie (ASM)* : Répétitivité et uniformité de la texture.
      5. *Corrélation* : Dépendance linéaire des niveaux de gris.
  - **Statistiques de gradient (2 dimensions)** : Moyenne et écart-type de la magnitude du filtre de Sobel.

### 3. Apprentissage / Indexation (Learning & Indexing)
- Extraction parallèle multi-cœurs (12 threads/processus) indexant **9 144 images en ~46 secondes** (~200 images/s).
- Stockage de la matrice de référence compressée dans `index/features.npz` (12 Mo) et du registre des métadonnées dans `index/metadata.json`.

### 4. Reconnaissance / Inférence (Recognition)
Calcul de similarité vectorisé (moins de 15 ms pour scanner les 9 144 images) :
- **Distance de Bhattacharyya** (recommandée pour comparer des distributions de probabilité) :
  $$D_B(P, Q) = \sqrt{1 - \sum_{i=1}^{D} \sqrt{P_i \cdot Q_i}}$$
- **Distance Euclidienne ($L_2$)** :
  $$D_E(P, Q) = \sqrt{\sum_{i=1}^{D} (P_i - Q_i)^2}$$
- **Distance du $\chi^2$ (Chi-Square)** :
  $$D_{\chi^2}(P, Q) = \frac{1}{2} \sum_{i=1}^{D} \frac{(P_i - Q_i)^2}{P_i + Q_i + \epsilon}$$
- **Distance Cosinus** :
  $$D_{cos}(P, Q) = 1 - \frac{P \cdot Q}{\|P\|_2 \|Q\|_2}$$
- **Distance Hybride Pondérée** :
  $$D_{total} = w_{couleur} \cdot D(P_{color}, Q_{color}) + w_{texture} \cdot D(P_{texture}, Q_{texture})$$

---

## 📊 Résultats et Évaluation Quantitative (Benchmark)

Résultats obtenus lors de l'évaluation sur Caltech-101 (requêtes aléatoires, Top-5, image requête exclue du calcul) :

| Métrique de Distance | Mode de Caractéristiques | Précision@5 | mAP (Mean Average Precision) | Temps / Requête |
| :--- | :--- | :---: | :---: | :---: |
| **Bhattacharyya** | **Hybride (Couleur + Texture)** | **43.33 %** | **0.5400** | **13.1 ms** |
| Bhattacharyya | Texture (LBP + GLCM) | 41.33 % | 0.4222 | 12.2 ms |
| Bhattacharyya | Couleur HSV seule | 36.67 % | 0.4979 | 12.2 ms |
| $\chi^2$ (Chi-Square) | Hybride (Couleur + Texture) | 39.33 % | 0.5258 | 32.4 ms |
| $\chi^2$ (Chi-Square) | Texture (LBP + GLCM) | 41.33 % | 0.4222 | 26.2 ms |
| Euclidienne ($L_2$) | Hybride (Couleur + Texture) | 34.00 % | 0.4505 | 20.9 ms |
| Euclidienne ($L_2$) | Texture (LBP + GLCM) | 34.67 % | 0.3799 | 17.8 ms |
| Cosinus | Hybride (Couleur + Texture) | 28.00 % | 0.4196 | 17.9 ms |

### Analyse des Résultats :
1. **Supériorité de la Distance de Bhattacharyya** : Surpasse l'Euclidienne de près de **+9.3% de précision** et affiche le meilleur score mAP (0.5400). Cela s'explique par sa nature probabiliste qui quantifie le chevauchement d'histogrammes plutôt que les distances géométriques brutes.
2. **Apport de la Fusion Multimodale (Couleur + Texture)** : Le mode hybride surpasse la couleur seule (43.3% vs 36.7%), prouvant la complémentarité entre l'histogramme HSV et la texture spatiale (Haralick + LBP).
3. **Vitesse d'Exécution** : Vectorisée sous forme de produit matriciel `np.dot(sqrt_M, sqrt_q)`, la distance de Bhattacharyya s'évalue en seulement **12 à 13 ms**.

---

## 📂 Structure du Répertoire

```
visionparordinateur/
├── data/
│   └── caltech-101/              # 102 répertoires de classes (9 144 images)
├── index/
│   ├── features.npz              # Matrice de caractéristiques de référence (12 Mo)
│   └── metadata.json             # Registre des métadonnées des images (1.7 Mo)
├── src/
│   ├── config.py                 # Configuration globale et hyperparamètres
│   ├── preprocessor.py           # Phase 1 : Redimensionnement et conversion HSV/Gris
│   ├── feature_extractor.py      # Phase 2 : Histogramme HSV, GLCM Haralick & LBP
│   ├── indexer.py                # Phase 3 : Indexation parallèle et stockage
│   ├── searcher.py               # Phase 4 : Moteur de recherche et distances vectorisées
│   ├── evaluator.py              # Calculs de Précision@K, Rappel et mAP
│   └── visualizer.py             # Génération de planches graphiques comparatives
├── templates/
│   └── index.html                # Interface Web moderne et responsive
├── app.py                        # Application Web interactive Flask
├── search_cli.py                 # Script de recherche d'image en ligne de commande
├── evaluate_cli.py               # Benchmark d'évaluation des distances
├── index_dataset.py              # Script de re-construction de l'index
├── requirements.txt              # Dépendances Python
└── README.md                     # Documentation du projet
```

---

## 🚀 Guide d'Utilisation

### 1. Installation des dépendances
```bash
pip install -r requirements.txt
```

### 2. (Optionnel) Re-construire l'index de référence
L'index est déjà entièrement calculé et sauvegardé dans `index/`. Pour le recalculer :
```bash
python index_dataset.py
```

### 3. Recherche en Ligne de Commande (CLI)
- **Rechercher avec une image spécifique (ex: un avion)** :
  ```bash
  python search_cli.py --image data/caltech-101/airplanes/image_0001.jpg --top_k 5 --metric bhattacharyya --plot
  ```
- **Rechercher avec une image aléatoire et la distance euclidienne** :
  ```bash
  python search_cli.py --random --top_k 10 --metric euclidean --plot
  ```
- **Ajuster les poids couleur/texture** :
  ```bash
  python search_cli.py --random --color_weight 0.7 --texture_weight 0.3
  ```

### 4. Lancer l'Évaluation Quantitative (Benchmark)
Pour comparer les métriques sur 50 requêtes de test :
```bash
python evaluate_cli.py --samples 50 --k 10
```

### 5. Démarrer l'Application Web Interactive
```bash
python app.py
```
Ouvrez votre navigateur sur : **[http://127.0.0.1:5000](http://127.0.0.1:5000)**

#### Fonctionnalités de l'Interface Web :
- **Navigation par classe** : Choisissez parmi les 102 catégories avec aperçu immédiat des vignettes.
- **Upload d'image personnalisée** : Glissez-déposez n'importe quelle photo depuis votre ordinateur pour retrouver les objets similaires.
- **Image Aléatoire en 1 clic** : Bouton rapide pour tester des exemples de façon fluide.
- **Contrôles en temps réel** : Choix de la métrique (Bhattacharyya, Euclidienne, $\chi^2$, Cosinus), du mode (Hybride, Couleur, Texture, Concaténé) et des curseurs de pondération.
- **Analyse visuelle de la requête** : Affiche les valeurs moyennes HSV et les 5 indices de Haralick extraits.
- **Galerie de résultats** : Affiche les Top-$N$ images retournées avec leur score de similarité, distance et badge de validation de classe.
