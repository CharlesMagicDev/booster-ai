# Booster AI — un garage de puces LoRA, en vrai

Un petit modèle local, trois ports, des adaptateurs qu'on branche et qu'on débranche à chaud.
Tout ce que l'interface affiche est **calculé** : les poids, les temps, les erreurs, les empreintes.
Aucune animation ne simule un résultat.

![Le garage](docs/garage.png)

## Ce que c'est

Un serveur local (Python + numpy, aucune autre dépendance) qui :

1. **entraîne un vrai petit réseau** (MLP mot-à-mot, 87 333 paramètres) sur un corpus de prose ;
2. **entraîne de vrais LoRA** par-dessus : seules les matrices `A (r × 128)` et `B (V × r)` bougent,
   le modèle de base reste gelé. C'est la définition du LoRA, pas une métaphore ;
3. **applique le delta à chaud** : `W_eff = W + (α/r)·AᵀBᵀ`, avec un curseur de 0 à 1,5 par port ;
4. **mesure** ce qui se passe : débit, latence, surcoût du delta, taille réelle de la puce ;
5. **lit les fichiers octet par octet** : GGUF, safetensors, `.npz`, et pickles PyTorch
   (lus avec `pickletools`, donc jamais exécutés).

## Ce que ce n'est pas

- Pas un LLM de production. Le moteur fait 87 k paramètres et apprend ses corpus **par cœur**.
  C'est justement pour ça que l'effet d'une puce se voit en trois tirages.
- Pas un antivirus. Le scan de pickle liste les modules qu'un fichier **demanderait** à Python
  d'importer et les appels exécutés au chargement ; c'est un signal, pas une garantie.
- Pas un banc d'essai de raisonnement. Sur un 2B réel, la même puce apprend surtout
  un format, un vocabulaire, des réflexes — pas une compétence.

## Démarrage

```bash
python3 -m venv .venv
.venv/bin/pip install numpy
.venv/bin/python make_demo.py     # fichiers de démo + deux puces de départ (~20 s)
.venv/bin/python booster.py       # http://localhost:8787
```

Le premier lancement entraîne le moteur de base s'il manque (`weights/base.npz`).
Port modifiable : `BOOSTER_PORT=9000 python booster.py`.

## Les cinq onglets

- **Mon Garage** — les puces réelles présentes dans `chips/`, les trois ports, le curseur de scale,
  un champ pour faire parler le moteur, et les mesures du dernier appel.
- **Test avant / après** — même prompt, mêmes graines, trois tirages avec et sans puce.
  Les deux colonnes affichent le texte réellement produit et le temps réellement passé.
- **Créer une puce** — corpus au choix, rang, pas d'apprentissage, learning rate.
  La courbe est l'erreur réelle, pas une animation. La puce est écrite sur le disque à la fin.
- **Fichiers & sécurité** — chaque fichier de `inbox/` est inspecté : format déduit des octets
  (pas de l'extension), rang LoRA, nombre de tenseurs, empreinte SHA-256, et pour un pickle
  la liste des imports et des appels exécutés au chargement.
- **Tableau de bord** — inventaire, empreintes, et la commande `llama-server` générée pour un
  vrai GGUF.

## API

| Méthode | Route | Effet |
|---|---|---|
| GET | `/api/state` | moteur, puces, ports, scales, lanceur |
| POST | `/api/mount` | `{"id": "devis-express"}` |
| POST | `/api/unmount` | `{"port": 0}` |
| POST | `/api/scale` | `{"port": 0, "scale": 0.6}` |
| POST | `/api/generate` | `{"prompt": "...", "max_new": 24}` |
| POST | `/api/bench` | `{"prompt": "..."}` → avant / après |
| POST | `/api/train` | `{"name","corpus","rank","steps","lr"}` |
| GET | `/api/train/status` | progression et erreurs réelles |
| GET | `/api/inspect?name=inbox/x.pt` | rapport d'inspection |

## La partie llama.cpp

Le garage ne prétend pas charger un GGUF dans son propre moteur. En revanche il génère la
commande réelle, avec la vérité du format :

```bash
llama-server -m /models/base.gguf \
  --lora-scaled puce_blender.gguf:1.00 \
  --lora-init-without-apply --port 8081
```

Dans llama.cpp, les adaptateurs sont chargés **au démarrage** ; ce qui se change à chaud, c'est
leur `scale`, via `POST /lora-adapters`. Les trois ports de l'interface sont exactement ça :
trois puces préchargées à zéro, et un curseur qu'on monte. Installer une puce **neuve** demande
un redémarrage du serveur (llama-swap le fait en quelques secondes).

## Structure

```
booster.py      serveur HTTP, état, forensique, entraînement, lanceur
engine.py       vocabulaire, MLP, forward/backward, Adam, LoRA, génération
make_demo.py    fichiers de démonstration + puces de départ
ui/index.html   interface (une page, sans CDN)
corpus/         textes d'entraînement
chips/          adaptateurs produits (.npz + métadonnées JSON)
inbox/          fichiers à inspecter
```

## Licence

MIT — voir `LICENSE`.
