# HANDOFF — Hybrid Quantum-Classical Autoencoder → pivot a dati TFIM

> Documento per riprendere il lavoro in una nuova chat. Leggimi per primo.
> Data: 2026-06-25. Lingua: italiano (l'utente lavora in italiano).

---

## 0. Stato del filesystem (VERIFICARE PER PRIMO)

Dentro `/home/fabio/Quantum/OurFramework/` ci sono:

- **`har/`** — vecchio progetto HAR (compressione telemetria classica). Repo git originale
  (HEAD `cc297a7`). Contiene `run_experiment.py`, `quantize_eval.py`, `data.py`, ONNX, `datasets/`
  (gitignored), tutti i `results_*`. **È l'ancora "dati classici" / controllo.** Non si butta.
- **`qic/`** — **è la cartella TFIM** (il lavoro nuovo), anche se il nome è rimasto `qic` (la
  directory di progetto configurata nella harness). Repo git nuovo (HEAD `bc90b5f`). Contiene il
  core condiviso + i file `tfim*`. **Qui si lavora.**
- **`.venv/`** — venv condivisa. Da entrambe le cartelle si usa con `../.venv/bin/python`.

L'utente voleva due cartelle `har` e `tfim`. La separazione c'è; il nome `tfim` è rimasto `qic`
per un ripristino d'ambiente. **Prima azione consigliata:** verificare lo stato
(`ls /home/fabio/Quantum/OurFramework`) e decidere se rinominare `qic`→`tfim` (ma la harness ha la
cwd di progetto su `qic`, quindi rinominare può rompere l'avvio — valutare con l'utente).

Tutti i comandi qui sotto si lanciano **dalla cartella TFIM** (attualmente `qic/`).

---

## 1. Di cosa tratta il progetto

Autoencoder **asimmetrico**: encoder classico minuscolo (edge/IoT) comprime a `N` valori latenti;
decoder espressivo in cloud ricostruisce. Due decoder a confronto: **quantistico** (VQC,
AngleEmbedding π-scaled + BasicEntanglerLayers, lettura Pauli-Z, poi `Linear(N→D)`) vs
**classico** ("matched"). Domanda: il decoder quantistico dà un vantaggio (migliore ricostruzione,
o pari ma più compressione)?

**Contesto/obiettivo:** è un **paper da workshop**. Va bene un risultato **buono, non eccellente**.
L'utente vuole che il quantum vada **≥ del classico, o comparabile ma con più compressione**.

**Stile di lavoro dell'utente (rispettarlo):** procede a piccoli passi, **smoke test brevi prima**,
approva prima delle run lunghe, vuole spiegazioni in parole semplici. Disciplina di confronto equo
non negoziabile (vedi sotto).

---

## 2. La storia scientifica e i risultati (IMPORTANTE)

### 2a. Studio HAR (dati classici) — concluso, NEGATIVO ma onesto
- Il decoder quantistico **non** dà vantaggio di ricostruzione: a piena precisione è **pareggio**;
  l'autoencoder lineare sta esattamente sulla floor della PCA → il decoder è quasi irrilevante.
- Sembrava esserci un vantaggio quantistico nella **robustezza a 1-bit** (quantizzazione
  post-training, PTQ). **È un ARTEFATTO**: il classico, non addestrato per la quantizzazione,
  amplifica il rumore di arrotondamento. Sotto **QAT equa** (quantization-aware training **con
  warmup**), il classico **eguaglia o batte** il quantistico.
- **Sanity-check chiave riutilizzabile:** baseline "predici-la-media" su HAR = **MSE 0.0156**.
  Tante run brevi/sotto-addestrate collassano lì → numeri inutilizzabili. Sempre confrontare col
  predict-the-mean per sapere se il modello sta ricostruendo o collassando.
- Dettaglio QAT con warmup (in `run_experiment.py::train_qat`): metà epoche a piena precisione
  (il modello raggiunge la floor vera), poi si accende il quantizzatore **con restart del LR**
  (altrimenti QAT degenera in PTQ). N=8, 2-bit: matched **0.0100** vs hybrid **0.0153** (classico
  meglio); 1-bit: entrambi collassano a 0.0157.

**Verdetto HAR:** nessun vantaggio quantistico difendibile su dati classici. Motivo strutturale:
dati gaussiani/PCA-friendly → il classico è già ottimo.

### 2b. Pivot: dati a struttura quantistica (TFIM 2D) — IN CORSO
Principio: il quantum può vincere solo dove il classico **non** è già ottimo → servono dati con
struttura non classica. Scelto il **modello di Ising 2D a campo trasverso (TFIM)**:
`H = -J Σ_<ij> Z_iZ_j - h Σ_i X_i`, reticolo quadrato, condizioni aperte. `h` = **manopola di
quantumness** (h_c/J ≈ 3.04 per il quadrato 2D; a 4×4 la criticità è "sfumata" dal finite-size,
l'incrocio ⟨ZZ⟩/⟨XX⟩ è a ~2.4). Generato per diagonalizzazione esatta (Lanczos sparso).

**Bug di formulazione trovato e risolto (debug):**
- Primo tentativo: ricostruire **singoli snapshot** a 2 canali (misura in base Z e in base X).
  FALLITO: (i) il canale X è **peso morto** (Z e X sono shot indipendenti → nessuna correlazione
  Z-X dentro un singolo campione; la struttura quantistica vive nell'**ensemble**, non nel
  singolo shot); (ii) ricostruire snapshot singoli ha un **floor di rumore irriducibile enorme**
  (a h alto sono quasi casuali) → l'MSE misura ~88% rumore, annega il segnale. Probe in
  `tfim_probe_x.py`.
- Riformulazione (attuale): **mappe di correlazione**. Ogni campione = immagine 2-canali delle
  correlazioni a due punti rispetto al sito centrale, mediate su una finestra di shot:
  canale 0 = ⟨Z_ref Z_i⟩, canale 1 = ⟨X_ref X_i⟩. Lisce (alto SNR), il canale XX porta la
  quantumness (non derivabile dagli snapshot Z). Spazza **molti valori di h** (24), non 3 classi.
  Generatore: `tfim_corr_data.py` → `tfim_corr_cache.npz` (720 campioni, shape (720,2,4,4)).

**PRIMO RISULTATO INCORAGGIANTE (smoke, 1 seed, 4×4):** sulle mappe di correlazione, a N=4, il gap
hybrid−matched (negativo = quantum meglio) è:
- ordinato (h<2): **+0.0016** (hybrid un filo peggio)
- **critico (2≤h≤3.6): −0.0008** (hybrid 0.0163 vs matched 0.0172 — **quantum meglio**)
- disordinato (h>3.6): **+0.0001** (pari)

Il gap diventa **negativo esattamente alla criticità** (stesso segno anche a N=2: −0.0003), pari
o sfavorevole altrove. È la forma cercata. **MA:** magnitudini minuscole (~0.0008 di MSE), **1 solo
seed**, 4×4 con criticità sfumata → indizio, **non** risultato. (A N=2 l'ordinato fallisce solo per
capacità, ignorarlo.)

---

## 3. PROSSIMO PASSO IMMEDIATO

**Conferma multi-seed del gap critico.** Modificare `tfim_smoke.py` per girare su ~5 seed e
riportare il gap della banda critica come **media ± std**. Esito:
- gap critico **consistentemente negativo** su tutti i seed → **storia da workshop**: "il decoder
  quantistico ha un vantaggio modesto ma sistematico nel regime critico di dati da sensore
  quantistico". Poi: scalare a 5×5 (Lanczos esatto fino a ~24 spin), baseline classico forte
  (MLP profonda, parametri ≥ del quantum), e le figure (gap-vs-h continuo).
- gap che **oscilla attorno a zero** → era rumore di seed → ripiego onesto: paper comparativo
  ("il vantaggio apparente è artefatto; framework + studio rigoroso"), sempre pubblicabile a
  workshop.

È ancora roba da smoke (N piccoli, 720 campioni), pochi minuti. **Chiedere conferma all'utente
prima di lanciare**, come da suo stile.

---

## 4. File nella cartella TFIM (attuale `qic/`)

| File | Ruolo |
|------|------|
| `run_experiment.py` | **Core condiviso** (copia da HAR). Da qui il codice TFIM importa i **decoder** (`quantum_decoder`, `matched_classical_decoder`, anche `bounded_classical_decoder`/`pure`), `train`, `train_qat` (con warmup), `_QuantizeSTE`. NB: gli **encoder** qui dentro sono HAR-specifici (conv 1D su telemetria) — il codice TFIM usa un proprio MLPEncoder. |
| `data.py` | Loader HAR. Serve **solo** perché `run_experiment` fa `from data import load_dataset` all'import. Non usato dal TFIM (non carica nulla all'import). |
| `tfim2d_data.py` | Generatore base: `ground_state`, snapshot in base Z/X, dataset di snapshot singoli. → `tfim2d_cache.npz` (vecchia formulazione, superata). |
| `tfim_corr_data.py` | **Generatore attuale**: mappe di correlazione ⟨ZZ⟩/⟨XX⟩ su sweep di h. → `tfim_corr_cache.npz`. |
| `tfim_smoke.py` | Smoke end-to-end: carica una cache (default `tfim_corr_cache.npz`), MLPEncoder, hybrid vs matched, MSE **per fase** (ordinato/critico/disordinato) vs baseline predici-la-media. `D` impostato a runtime = dim immagine appiattita (32 per 4×4×2). |
| `tfim_probe_x.py` | Probe di debug: dimostra che il canale X è peso morto. **NB: il codice gira a livello modulo (manca `if __name__=="__main__"`)** → si esegue all'import. Da sistemare. |
| `tfim2d_snapshots.png`, `tfim_corr_maps.png` | Montaggi di sanity (fisica corretta: complementarità Z/X, ordine→disordine con h). |

---

## 5. Come si lancia (dalla cartella TFIM)

```bash
cd /home/fabio/Quantum/OurFramework/qic        # (la cartella TFIM)
../.venv/bin/python tfim_corr_data.py          # (ri)genera mappe di correlazione + montaggio
../.venv/bin/python tfim_smoke.py              # smoke per-fase su tfim_corr_cache.npz
../.venv/bin/python tfim_smoke.py tfim2d_cache.npz   # (per la vecchia formulazione a snapshot)
```

Stack: `torch` (CPU), `pennylane` 0.45 + `lightning.qubit`, `numpy`, `scipy` (sparse Lanczos),
`matplotlib`. Tutto nella `.venv` condivisa.

---

## 6. Vincoli/disciplina da NON perdere

- **Confronto equo sempre:** baseline predici-la-media come sanity; baseline classico **forte**
  (non lineare debole) prima di qualsiasi claim quantistico; per HAR esistono i controlli QAT +
  warmup + bounded-gain (`--control`). Non barare né a favore del quantum né del classico.
- **Smoke prima, run lunghe dopo, con approvazione.** L'utente lancia spesso i comandi di persona.
- La **memoria** del progetto (`~/.claude/.../memory/`) è **vecchia**: dice ancora "il win è
  rate-distortion/robustezza" — **falso/superato**. Da aggiornare: HAR negativo confermato (PTQ
  artefatto), pivot a TFIM, primo indizio del gap critico sulle mappe di correlazione.

---

## 7. TL;DR per ripartire in una riga

HAR: nessun vantaggio quantistico (artefatto PTQ smascherato da QAT+warmup). Pivot a TFIM 2D:
ricostruire **mappe di correlazione** (non snapshot). Primo smoke: **piccolo gap a favore del
quantum alla criticità** — da **confermare su 5 seed** (prossimo passo). Workshop, risultato
buono-non-eccellente accettabile.
