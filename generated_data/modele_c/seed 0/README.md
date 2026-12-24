# Modèle C — Pix2Pix + soft-clDice

Run : `urbanmap_modele_c_lc10_s0`
Graine : 0 | partitions : 987 train / 109 val / 1098 test
Époques : 100 + 100 | batch 1 | lr 0.0002
Pertes : GAN + 100·L1 + 0·Sobel + 10·clDice (squelette, 5 itérations)
Seuils HSV gelés : {'s_max_blanc': 25, 'v_min_blanc': 250, 'h_min': 10, 'h_max': 30, 's_min_coul': 90, 'v_min_coul': 180, 'kernel_fermeture': 5, 'kernel_ouverture': 3}
Meilleure époque : 165 (F1 validation = 0.6405)

## Fichiers

- `best_net_G.pth` : poids bruts (`state_dict`) du `UnetGenerator` officiel 256.
- `latest_net_G.pth` : dernière époque, même format.
- `config_experience.json` : tous les hyperparamètres.
- `resume_test.json` / `metriques_test.csv` : métriques finales par image.
- `resume_validation.json` / `metriques_validation.csv` : validation.
- `seuils_hsv_geles.json` : seuils retenus (validation uniquement).
- `predictions_validation.png`, `predictions_test.png` : exemples.

## Réutilisation

```bash
git clone https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix.git
cd pytorch-CycleGAN-and-pix2pix
git checkout 2a7afba2895d52556dd5dfe07e8555ef657ced6f
```

Placer `best_net_G.pth` dans `checkpoints/modele_c/latest_net_G.pth`, puis :

```bash
python test.py --dataroot DATA --name modele_c --model pix2pix \
  --netG unet_256 --norm batch --input_nc 3 --output_nc 3 --dataset_mode aligned \
  --preprocess resize --load_size 256 --crop_size 256 --eval
```

`--eval` donne une inférence déterministe. Sans `--eval`, `test.py` reste en mode
entraînement (dropout et BatchNorm actifs), protocole utilisé pour les cartes de B.