# Système intelligent de détection de fraude sur pièces d’identité et passeports

## Description courte (GitHub / dépôt)

**Français :** Projet de vision par ordinateur pour détecter les manipulations numériques sur cartes d’identité et passeports (visages et champs texte), entraîné sur le jeu de données FantasyID, avec interface web Gradio et vérification sémantique des dates (OCR).

**English:** Computer vision project for detecting digital tampering on ID cards and passports (face and text fields), trained on the FantasyID dataset, with a Gradio web UI and semantic date checks via OCR.

---

## Objectifs

- Détecter les zones **modifiées** (manipulation de visage et de texte) via un modèle **YOLOv8n**.
- Explorer, convertir et valider les données au format YOLO.
- Entraîner et évaluer le modèle (métriques, matrices de confusion, GradCAM).
- Proposer une **démo interactive** et un script de rapport final.
- Enrichir la chaîne avec **OCR** et **règles de cohérence temporelle** (dates de naissance / validité).

---

## Structure du projet (principaux éléments)

| Élément | Rôle |
|--------|------|
| `data/FantasyID_mini/` | Sous-ensemble du dataset (train / test) |
| `FantasyID/` | Dataset complet (si présent à la racine du projet) |
| `yolo_dataset/` | Images et labels au format YOLO (`images/`, `labels/`, `dataset.yaml`) |
| `runs/` | Poids et journaux d’entraînement Ultralytics |
| `notebooks/` | Figures générées (courbes, vérifications, GradCAM, etc.) |
| `scripts/` | Scripts Python (voir ci-dessous) |

### Scripts

| Script | Description |
|--------|-------------|
| `scripts/check_environment.py` | Vérification Python, PyTorch, CUDA, dépendances |
| `scripts/create_mini_dataset.py` | Création d’un mini dataset équilibré depuis FantasyID |
| `scripts/explore_data.py` | Exploration CSV / dossiers, stats, graphiques |
| `scripts/convert_to_yolo.py` | Conversion JSON → labels YOLO (classes 0/1) |
| `scripts/verify_yolo_dataset.py` | Contrôle visuel des annotations YOLO |
| `scripts/train_yolo.py` | Premier entraînement YOLOv8n (confirm. utilisateur) |
| `scripts/train_yolo_finetune.py` | Fine-tuning par version (ex. `v2`) |
| `scripts/train_v2_upgrade.py` | Entraînement « upgrade » (ex. résolution 768) |
| `scripts/tune_threshold_and_eval.py` | Réglage du seuil de confiance et ré-évaluation |
| `scripts/evaluate_model.py` | Métriques détaillées, confusion, batch visuel |
| `scripts/gradcam_visualization.py` | Cartes d’attention GradCAM |
| `scripts/demo.py` | Démo batch + rapport texte `final_report.txt` |
| `scripts/date_ocr_check.py` | OCR + extraction / validation des dates |
| `scripts/interface.py` | Interface Gradio (upload, batch, rapport + dates) |

---

## Prérequis

- **Python 3.10+** (recommandé ; le projet a aussi été utilisé avec Python 3.13)
- **GPU NVIDIA** (optionnel mais recommandé ; ex. GTX 1650 4 Go)
- Jeu de données **FantasyID** (mini et/ou complet selon vos scripts)

### Dépendances principales

```bash
pip install ultralytics torch torchvision opencv-python pandas matplotlib tqdm pyyaml gradio rapidocr-onnxruntime
```

Pour GradCAM (optionnel) :

```bash
pip install grad-cam
```

> **Note :** EasyOCR peut échouer sous Windows sans outils de compilation (MSVC) sur certaines versions de Python ; le projet utilise **RapidOCR (ONNX Runtime)** pour l’OCR.

---

## Démarrage rapide

1. Cloner le dépôt et placer / générer les données sous `data/FantasyID_mini/` (ou utiliser `create_mini_dataset.py` si le dataset complet est disponible).
2. Générer le jeu YOLO :

   ```bash
   python scripts/convert_to_yolo.py
   ```

3. Vérifier les labels :

   ```bash
   python scripts/verify_yolo_dataset.py
   ```

4. Entraînement (exemple) :

   ```bash
   python scripts/train_yolo.py
   ```

5. Interface web :

   ```bash
   python scripts/interface.py
   ```

   Puis ouvrir **http://localhost:7860** dans le navigateur.

---

## Classes YOLO

| ID | Nom |
|----|-----|
| 0 | `face_manipulation` |
| 1 | `text_manipulation` |

Les images **bonafide** ont un fichier label vide (aucun objet).

---

## Sensibilité de détection (Gradio)

Le curseur **Detection Sensitivity** correspond au seuil de confiance YOLO. En mode **dépistage** (maximiser la détection des faux documents), un seuil **bas** (~0,10–0,20) est souvent préférable ; pour une démo plus « propre », ~0,30–0,50 réduit les fausses alarmes.

---

## Limites et usage

- Projet **pédagogique / recherche** — pas destiné à un déploiement production sans audit et données supplémentaires.
- La **cohérence des dates** dépend de la qualité OCR et des libellés sur le document ; des règles heuristiques complètent la détection quand les champs ne sont pas bien reliés au texte OCR.

---

## Références

- **FantasyID** — dataset lié au projet (Idiap / documentation du corpus utilisé dans votre filière).
- **Ultralytics YOLOv8** — https://github.com/ultralytics/ultralytics

---

## Auteur

Projet académique — système anti-fraude amélioré pour documents d’identité et passeports.
