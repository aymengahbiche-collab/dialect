# Chatbot Dialecte Tunisien (Derja) – 5 Pipelines

Système complet de chatbot en Derja tunisien, organisé en cinq pipelines indépendants.

---

## Structure du projet

```
derja_chatbot/
├── pipeline_1_data.py        # Acquisition et prétraitement des données
├── pipeline_2_nmt.py         # NMT Seq2Seq Transformer (PyTorch)
├── pipeline_3_nlu.py         # NLU : tokenisation + intentions + entités
├── pipeline_4_dialogue.py    # Gestion du dialogue et génération de réponses
├── pipeline_5_evaluation.py  # BLEU, précision NLU, taux de succès, éval. humaine
├── main.py                   # Point d'entrée – exécute les 5 pipelines
├── app.py                    # Interface Streamlit interactive
├── demo_langchain.py         # Démonstration du mode LangChain
└── requirements.txt
```

---

## Corpus utilisés

| Corpus | Source HuggingFace | Contenu |
|---|---|---|
| **Derja Ninja** | `Zaid/derja_ninja` | Paires parallèles Anglais ↔ Derja |
| **TArC** | `ARBML/TArC` | Texte Arabizi tunisien + translittération |
| **HAMZAOUI** | `hamzabouajila/tunisian-derja-unified-raw-corpus` | Texte brut monolingue Derja |

---

## 🚀 Mode Intelligent avec LangChain + LLM

Le chatbot supporte maintenant deux modes de génération de réponses :

### Mode Traditionnel (par défaut)
- Réponses basées sur des gabarits prédéfinis
- Logique de dialogue structurée
- Rapide et déterministe

### Mode Intelligent (LangChain)
- Réponses générées par IA (GPT-3.5-turbo)
- Mémoire contextuelle des conversations
- Réponses naturelles et fluides
- Compréhension avancée du langage

### Configuration du Mode Intelligent

1. **Obtenir une clé API OpenAI :**
   ```bash
   # Créez un compte sur https://platform.openai.com/
   # Générez une clé API dans les paramètres
   ```

2. **Définir la variable d'environnement :**
   ```bash
   export OPENAI_API_KEY="votre-clé-api-ici"
   ```

3. **Utiliser le mode intelligent :**

   **Via Streamlit :**
   ```bash
   streamlit run app.py
   # Sélectionnez "Intelligent (LangChain + LLM)" dans la sidebar
   # Entrez votre clé API OpenAI
   ```

   **Via ligne de commande :**
   ```bash
   python main.py --langchain
   ```

### Démonstrations

**Test du mode LangChain :**
```bash
python demo_langchain.py
```

**Comparaison des modes :**
```bash
python demo_langchain.py --compare
```

### Avantages du Mode LangChain

✅ **Conversations fluides** : Le bot se souvient du contexte  
✅ **Réponses naturelles** : Génération de texte intelligente  
✅ **Multilingue** : Support amélioré français/anglais/arabe  
✅ **Adaptabilité** : S'adapte aux sujets de conversation  
✅ **Mémoire** : Contexte maintenu tout au long du dialogue  

⚠️ **Prérequis :** Clé API OpenAI (coûts associés à l'utilisation)

---

### Étape 1 – Installer les dépendances

```bash
pip install -r requirements.txt
```

### Étape 2 – Télécharger les données CAMeL Tools (Option 1)

```bash
python -m camel_tools.data download
```

> **Note :** Cette commande télécharge la base de données morphologique arabe (~1,5 Go).
> À n'exécuter qu'une seule fois.
> Si vous préférez une installation plus légère (sans CAMeL Tools),
> `pyarabic` sera utilisé automatiquement comme fallback.

---

## Exécution

```bash
# Exécution complète (télécharge les corpus HuggingFace)
python main.py

# Test rapide sans téléchargement (données factices intégrées)
python main.py --quick

# Sans boucle de chat interactive
python main.py --no-chat

# Choisir le nombre d'époques NMT
python main.py --epochs 10
```

---

## Description des pipelines

### Pipeline 1 – Acquisition & Prétraitement
- Téléchargement des trois corpus via HuggingFace `datasets`.
- **Normalisation Arabizi** : substitution des chiffres arabes (7→ح, 3→ع, 9→ق…).
- **Nettoyage** : suppression des URLs, emojis, et caractères parasites.

### Pipeline 2 – Traduction Automatique Neuronale (NMT)
- Architecture : **Transformer Seq2Seq** (`nn.Transformer` de PyTorch).
- Décodage glouton à l'inférence.
- Utilisé en sens inverse (anglais → Derja) pour la génération de réponses fallback.

### Pipeline 3 – Compréhension du Langage Naturel (NLU)

| Fonction | Option 1 – CAMeL Tools | Option 2 – pyarabic | Fallback |
|---|---|---|---|
| Tokenisation | `MorphologicalTokenizer` | `araby.tokenize()` | `text.split()` |
| POS tagging | `Analyzer` (morphologie) | ✗ (UNK) | ✗ (UNK) |
| NER | `NERecognizer.pretrained()` | ✗ (O) | ✗ (O) |
| Normalisation | ✓ | `strip_tashkeel`, `normalize_hamza` | ✗ |

- **Classificateur d'intentions** : TF-IDF char n-grammes + Régression Logistique (sklearn).  
  Intentions : `greeting`, `farewell`, `booking`, `info_request`, `complaint`, `help`.
- **Extraction d'entités** : regex (villes, dates, prix, téléphone) + NER CAMeL.

### Pipeline 4 – Gestion du Dialogue
- **Suivi d'état** : slots (ville, date…) et historique des tours.
- **Sélection d'actions** : règles basées sur l'intention × slots manquants.
- **Génération de réponses** : gabarits Derja avec remplissage de slots ;
  traduction inverse NMT pour le cas fallback.

### Pipeline 5 – Évaluation

| Métrique | Méthode |
|---|---|
| **BLEU** | BLEU phrase corpus (Python pur) sur paires hors-entraînement |
| **Précision intentions** | Exemples labellisés → accuracy du classificateur |
| **Taux de succès dialogue** | Dialogues scriptés multi-tours → atteinte de l'objectif |
| **Évaluation humaine** | Feuille JSON `human_eval_sheet.json` : fluidité (1-5) et adéquation (1-5) |

---

## Table de normalisation Arabizi

| Chiffre | Lettre arabe | Description |
|---|---|---|
| 2 | ء | Hamza (coup de glotte) |
| 3 | ع | Aïn |
| 5 | خ | Kha |
| 7 | ح | Ha |
| 8 | ق | Qaf (variante) |
| 9 | ق | Qaf |
| 4 | ذ | Dhal (variante) |

---

## Note sur le TTK (Tunisian ToolKit)

Le **TTK** décrit dans le papier académique de 2024 (REGIM Lab, Université de Sfax)
n'est **pas disponible publiquement sur PyPI ou GitHub**.
Pour l'obtenir, contacter les auteurs via :
> https://doi.org/10.1016/j.csl.2023.101617

**CAMeL Tools** constitue le meilleur substitut disponible et libre.
