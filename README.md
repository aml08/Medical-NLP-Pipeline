# 🏥 Medical NLP Pipeline : Classification de Transcriptions Cliniques

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg)
![NLP](https://img.shields.io/badge/NLP-Word2Vec-brightgreen.svg)
![Privacy](https://img.shields.io/badge/Privacy-RGPD%20Compliant-red.svg)

## Contexte du Projet
Ce projet a été réalisé pour répondre à une problématique métier d'un Centre Hospitalier Universitaire (CHU) traitant plus de 120 000 séjours par an. L'objectif est d'automatiser le tri des comptes rendus médicaux pour les attribuer directement aux bons services (spécialités médicales). 
**L'enjeu business : un gain de 30% de productivité sur le temps de traitement administratif.**

## Contraintes Techniques & RGPD
En raison du **secret médical** et des normes **RGPD**, l'architecture a été pensée avec les contraintes suivantes :
- **100% Local :** Aucune donnée n'est envoyée vers des API externes (ex: OpenAI, Google Cloud).
- **Explicabilité :** Le modèle doit être interprétable par les médecins, justifiant le choix d'algorithmes classiques plutôt que des boîtes noires profondes (Deep Learning complexe).

## Données
Le jeu de données utilisé est *Medical Transcriptions* (MTSamples), contenant des transcriptions médicales réelles anonymisées.
- **Entrée (X) :** Texte complet de la transcription médicale (`transcription`).
- **Cible (y) :** Spécialité médicale (`medical_specialty`).

## Pipeline de Machine Learning
1. **Prétraitement du texte (Text Mining) :** Nettoyage, tokenization, suppression des stop-words et lemmatisation.
2. **Plongement lexical (Word Embeddings) :** Utilisation de **Word2Vec** pour capturer le contexte sémantique des termes médicaux.
3. **Modélisation :** Entraînement d'un modèle **SVM (Support Vector Machine)**.
4. **Gestion du déséquilibre :** Utilisation de l'hyperparamètre `class_weight='balanced'` pour pallier la forte disparité entre les différentes spécialités médicales.

## Résultats
- **F1-Score (Macro) :** ~0.61 sur une classification multi-classes complexe (5 classes principales).
- Le modèle démontre une forte capacité à généraliser sur un vocabulaire hautement technique, tout en conservant un temps d'inférence extrêmement faible (idéal pour un déploiement sur l'infrastructure interne de l'hôpital).

## Comment lancer le projet en local

### 1. Cloner le repository :
```Bash
git clone [https://github.com/aml08/medical-nlp-classification.git](https://github.com/aml08/medical-nlp-classification.git)
cd medical-nlp-classification
```

### 2. Installer les dépendances :

```Bash
pip install -r requirements.txt
```

### 3. Lancer le Jupyter Notebook :
```Bash
jupyter notebook Projet_classification_supervisé.ipynb
```
