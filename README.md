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

## Moteur intégré (aucune dépendance)

Le garage peut télécharger et piloter lui-même un `llama.cpp` et un modèle GGUF. Plus besoin
d'Ollama, de LM Studio ni d'une app tierce : un binaire, un fichier de poids, un processus enfant
sur `127.0.0.1:88xx`, et l'API OpenAI qui va avec.

- Le bouton **Installer** récupère la dernière release `llama.cpp` pour la plateforme courante
  (Linux/macOS/Windows, x64/arm64) puis le modèle choisi, dans `runtime/`. La progression est
  affichée en octets réels.
- Le bouton **Démarrer** charge le modèle et bascule le garage dessus. **Arrêter** libère la RAM.
- Rien n'est lancé automatiquement : un modèle occupe de la mémoire, c'est un choix.
- Au redémarrage, un serveur resté orphelin est arrêté (seuls les processus dont la ligne de
  commande pointe vers `runtime/llama` sont concernés).

Catalogue fourni, tailles réelles :

| Modèle | Taille | Usage |
|---|---|---|
| SmolLM2 135M Q4_K_M | 101 Mo | tester le branchement |
| Qwen2.5 0.5B Q4_K_M | 398 Mo | petit mais utilisable |
| Gemma 3 1B Q4_K_M | 806 Mo | même famille que Gemma E2B |
| Llama 3.2 1B Q4_K_M | 808 Mo | bon compromis sur un PC |

Mesuré sur le Raspberry Pi 4 qui héberge cette démo : SmolLM2 135M ≈ 3–7 mots/s, Qwen 0.5B
≈ 1,6 mot/s. Sur un PC x64, compte 15 à 40 mots/s selon le processeur. C'est une limite de
la machine, pas du branchement — le même bouton va dix à vingt fois plus vite ailleurs.

## Détection du moteur déjà installé

Au démarrage et à chaque « ↻ », le garage interroge la machine **qui fait tourner l'application** :

- les serveurs locaux compatibles OpenAI, sur leurs ports habituels :
  Ollama `11434`, LM Studio `1234`, llama.cpp `8080` / `8081`, vLLM `8000`, Jan `1337`,
  text-generation-webui `5000` ;
- les adresses déclarées dans `BOOSTER_LLM_URL` ou `BOOSTER_LLM_URLS` (liste séparée par des virgules) ;
- les serveurs ajoutés à la main depuis le tableau de bord — utile quand l'application tourne
  ailleurs (un tunnel, un serveur) et qu'on veut piloter l'Ollama de son propre poste ;
- les fichiers `.gguf` / `.safetensors` posés dans `~/.ollama/models`, `~/.cache/lm-studio/models`,
  `~/.lmstudio/models`, `~/models`, `/models`, `~/.cache/huggingface/hub`.

Le sélecteur en haut à droite liste les modèles réellement annoncés (`/v1/models` ou `/api/tags`) :
on choisit, et la génération passe par ce moteur, avec ses temps réels.

**Ce qui change quand un vrai moteur est choisi.** Le moteur jouet applique un delta de poids ;
un moteur réel, non : sa puce devient une **consigne système** déduite du corpus. L'interface
l'écrit explicitement. C'est volontaire — sur un 2B, l'essentiel du gain vient de la consigne,
pas de l'adaptateur, et le garage ne prétend pas le contraire.

**Le cas du téléphone.** Un modèle installé dans une application Android (AI Edge Gallery,
PocketPal, etc.) n'est pas un serveur : aucun client ne peut l'appeler. Pour que le garage le voie,
il faut une app qui ouvre une API compatible OpenAI, puis coller son adresse dans le champ
« Ajouter » du tableau de bord :

| App | Port | Remarque |
|---|---|---|
| OlliteRT | 8000 | LiteRT-LM, Gemma 4 E2B recommandé |
| LLM AI Server with llama.cpp | 8080 | GGUF, APIs Ollama + OpenAI |
| edge-galery-api | 8080 | fork d'AI Edge Gallery avec serveur |
| Termux + `llama-server` | 8080 | `llama-server -m modele.gguf --host 0.0.0.0` |

Le téléphone et le serveur doivent être sur le même réseau, et l'app doit rester au premier plan
(Android tue les services en arrière-plan).

Pour vérifier la détection sans installer de modèle :

```bash
.venv/bin/python tests/stub_openai.py 1234 mon-modele
```

Ce faux serveur répond sur le port de LM Studio et renvoie la consigne qu'il a reçue : de quoi
contrôler que la détection, le basculement et le passage du texte système fonctionnent.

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
| GET | `/api/engines` | moteurs et modèles détectés sur la machine |
| POST | `/api/probe` | `{"base":"http://192.168.1.20:11434"}` → ajoute un serveur |
| POST | `/api/engine` | `{"kind":"tiny"}` ou `{"kind":"openai","base","model","label"}` |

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
