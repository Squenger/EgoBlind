# Règles permanentes du projet EgoBlind

Ces règles s'appliquent impérativement à **toutes** les parties présentes et futures du projet EgoBlind.

## 1. Standards de code (Skill Ponytail)

- Appliquer systématiquement le skill Ponytail : code ultra-concis, très lisible, en-têtes de fichiers et commentaires techniques propres.
- Écrire des tests unitaires `pytest` locaux (0 GPU) pour chaque nouveau script et vérifier que tout passe avant de conclure.

## 2. Règles scientifiques strictes

- Paradigme 100 % sans entraînement (training-free / zero-shot).
- Causalité stricte : aucune image à `t > t_Q` ne doit jamais être décodée ou lue.
- Ordre chronologique : toujours trier les frames retenues par timestamp croissant avant tout VLM.
- Iso-conditions : budgets `N=8` et `N=16` toujours évalués dans des tableaux séparés, même résolution Qwen (`min_pixels=3136`, `max_pixels=151200`), même juge (`gemini-3.8-flash` sur Vertex AI `egoblind-mva`).
- Alignement strict des questions par `(question_id, video_id, question)` pour conserver les doublons à `t_q` distincts.

## 3. Figures prêtes pour le rapport et dossier `images/`

- **Emplacement obligatoire** : `<racine_du_projet>/images/<Nom explicite de la partie>/` (ex. `images/Partie 2 - Routeur/`, `images/Partie 2.2 - VideoRouter/`). Ne jamais mélanger les figures de différentes parties. Sur Colab, copier automatiquement chaque PNG vers le sous-dossier équivalent sur Google Drive.
- **Noms de fichiers propres** : espaces et tirets, zéro underscore ni nom de code (ex. `Figure 1a - Choix du sampling sur les cas discriminants (Budget N=8).png`), manipulés via `pathlib.Path`.
- **Zéro underscore ni identifiant interne sur les visuels** : toujours afficher les noms complets explicites des modèles et méthodes en français :
  - `Routeur Texte — Qwen2.5-0.5B-Instruct`
  - `Routeur Texte — Qwen2.5-VL-3B-Instruct (sans image)`
  - `Routeur Vision + Texte — Qwen2.5-VL-3B-Instruct (image à tQ)`
  - `Vérificateur visuel — Qwen2.5-VL-7B-Instruct`
  - `Image unique à tQ (Q-Frame, N=1)`
  - `Échantillonnage Uniforme (N=8)` / `Échantillonnage Uniforme (N=16)`
  - `Hybride 6+2 (N=8)` / `Hybride 12+4 (N=16)`
  - `Top-K Espacé (N=8)` / `Top-K Espacé (N=16)`
  - `Oracle (choix parfait)`
- **Lisibilité académique** : `300 dpi`, fond blanc, sans bordures haute ni droite, figures larges et aérées, barres horizontales pour les libellés longs, aucune superposition de texte, palette sobre daltonien-compatible, `bbox_inches="tight"`.

## 4. Hygiène Git & workflow multi-machines (Mac, PC Windows, Colab)

- Travailler uniquement sur le fork personnel `Squenger/EgoBlind`, branche `adaptive-sampling`. Ne jamais ouvrir de Pull Request vers `doc-doc/EgoBlind`.
- Ne jamais committer ni télécharger en local les fichiers lourds (`.mp4`, `.pt`, `.npy`, `cache/`, `results/`, `videos/`). Vérifier que `.gitignore` autorise bien les `.png` dans `images/`.
- Sur Colab, toujours sérialiser les sorties `.jsonl` en direct sur Google Drive avec reprise `--resume`.
