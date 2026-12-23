# Règles permanentes du projet EgoBlind

## Convention permanente — Figures et dossier images/

Ces règles s'appliquent obligatoirement à **toutes** les parties présentes et futures du projet EgoBlind :

1. **Emplacement** : toute figure générée doit être sauvegardée dans `<racine_du_projet>/images/<Nom explicite de la partie>/` (ex. `images/Partie 2 - Routeur/`). Ne jamais mélanger les figures de différentes parties dans un même dossier.
2. **Noms de fichiers propres** : utiliser des noms lisibles en français avec espaces et tirets, sans noms de code ni underscores (ex. `Figure 1a - Choix du sampling sur les cas discriminants (Budget N=8).png`), toujours manipulés via `pathlib.Path`.
3. **Zéro underscore ni nom de code sur les visuels** : dans tous les titres, sous-titres, axes, légendes et annotations, bannir les identifiants internes (`text_05b`, `vision_3b`, `hybrid_n8`, `qf_only`, etc.) et utiliser exclusivement les noms complets explicites en français :
   - `Routeur Texte — Qwen2.5-0.5B-Instruct`
   - `Routeur Texte — Qwen2.5-VL-3B-Instruct (sans image)`
   - `Routeur Vision + Texte — Qwen2.5-VL-3B-Instruct (image à tQ)`
   - `Image unique à tQ (Q-Frame, N=1)`
   - `Échantillonnage Uniforme (N=8)` / `Échantillonnage Uniforme (N=16)`
   - `Top-K Espacé (N=8)` / `Top-K Espacé (N=16)`
   - `Hybride 6+2 (N=8)` / `Hybride 12+4 (N=16)`
   - `Oracle (choix parfait)`
4. **Lisibilité rapport** : haute résolution (`300 dpi`), figures larges et aérées, barres horizontales quand les libellés sont longs, aucune superposition de texte, palette sobre daltonien-compatible, marges `bbox_inches="tight"`, fond blanc, sans bordures haute ni droite.
5. **Suivi Git** : les fichiers `.png` dans `images/` ne sont **pas** ignorés par `.gitignore` afin de synchroniser facilement les figures du rapport entre Colab, Mac et PC Windows (tout en continuant d'ignorer `.mp4`, `.pt`, `.npy`, `cache/`, `results/`, `videos/`).
