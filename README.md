# RL Ping Pong - Reinforcement Learning per il Gioco del Ping Pong

## 📋 Scopo del Progetto

Questo progetto implementa un sistema di **Reinforcement Learning** che addestra un braccio robotico virtuale a giocare a ping pong utilizzando l'algoritmo **Deep Deterministic Policy Gradient (DDPG)**. L'obiettivo è sviluppare un agente intelligente capace di apprendere strategie ottimali per colpire la pallina e vincere partite contro avversari in un ambiente simulato.

Il progetto dimostra l'applicazione pratica del Deep Reinforcement Learning in un task complesso di controllo robotico che richiede:
- **Percezione dello stato** dell'ambiente (posizione pallina, velocità, posizione racchetta)
- **Pianificazione delle azioni** (movimenti dei giunti del robot)
- **Apprendimento continuo** attraverso interazioni con l'ambiente simulato

> 📖 **Per maggiori dettagli teorici, analisi sperimentali e risultati, consultare il documento [`./Report/report.pdf`](./Report/report.pdf)**

---

## 🎯 Ambito del Progetto

### Ambiente di Simulazione
Il progetto utilizza **PyBullet**, un motore di simulazione fisica 3D, per creare un ambiente realistico di ping pong che include:
- Un tavolo da ping pong regolamentare
- Due bracci robotici con 11 gradi di libertà ciascuno
- Fisica realistica della pallina (gravità, rimbalzi, attriti)
- Sistema client-server per gestire le partite

### Componenti Principali

#### 1. **Server di Simulazione** (`server.py`)
Gestisce l'ambiente di gioco PyBullet e implementa:
- Logica di gioco (punteggi, servizi, regole)
- Fisica della simulazione
- Comunicazione con i client (agenti)
- Rendering grafico (opzionale)

#### 2. **Agente DDPG** (`ddpg.py`)
Implementa l'algoritmo Deep Deterministic Policy Gradient con:
- **Actor Network**: policy neurale che mappa stati → azioni continue
- **Critic Network**: funzione valore Q(s,a) per valutare le azioni
- **Target Networks**: reti target per stabilizzare l'apprendimento
- **Soft Updates**: aggiornamento graduale delle reti target (parametro τ)

#### 3. **Training Pipeline** (`train.py`)
Script di addestramento che implementa:
- Loop di interazione con l'ambiente
- **Replay Buffer**: memoria per memorizzare transizioni (s, a, r, s')
- Sistema di reward engineering per incentivare comportamenti desiderati
- Logging con TensorBoard per monitoraggio del training

#### 4. **Testing e Valutazione** (`test.py`)
Client per testare l'agente addestrato:
- Caricamento del modello salvato
- Esecuzione in modalità greedy (senza esplorazione)
- Predizione della traiettoria della pallina
- Controllo ottimizzato dei giunti del robot

#### 5. **Utilities** (`utils/`)
Moduli di supporto:
- `nets.py`: architetture delle reti neurali (Actor, Critic, Inverse Kinematics)
- `noise.py`: implementazione Ornstein-Uhlenbeck noise per esplorazione
- `replay_memory.py`: buffer di esperienza per il training
- `Trajectory.py`: calcolo predittivo della traiettoria della pallina

---

## 🔧 Soluzioni Tecniche Adottate

### 1. **Architettura Ibrida: RL + Cinematica Inversa**
Il sistema combina due approcci complementari:

- **Inverse Kinematics Model** (`models/6j_256.pth`): rete neurale pre-addestrata che converte coordinate cartesiane target (x, y, z) in configurazioni dei giunti del robot. Utilizzata per il posizionamento rapido della racchetta.

- **DDPG Agent**: apprende la policy ottimale per il colpo della pallina, decidendo l'angolo e il timing del movimento basandosi su:
  - Angolo tra normale della racchetta e velocità della pallina
  - Velocità della pallina
  - Profondità della pallina (coordinata y)
  - Altezza della pallina (coordinata z)
  - Distanza pallina-racchetta

### 2. **Reward Shaping Sofisticato**
Il sistema di reward è progettato per guidare l'apprendimento attraverso segnali informativi:

```python
# Reward basata sulla traiettoria (dove cade la pallina nel campo avversario)
def get_trajectory_reward(y):
    if y < 1:                    # Troppo corta
        return -(1 - y**2)
    elif 1 <= y <= 1.4:          # Zona ottimale vicina
        return 3
    elif 1.4 < y <= 1.8:         # Zona ottimale media
        return 5
    elif 1.8 < y <= 2.18:        # Zona ottimale lontana
        return 4
    else:                        # Fuori tavolo
        return -abs(y - 1)

# Reward basata sul punteggio
def get_score_reward(score):
    if my_score_increased:
        return 10
    if opponent_score_increased:
        return -10
    return 0
```

### 3. **Predizione Balistica della Traiettoria**
Algoritmo fisico per predire dove cadrà la pallina:

```python
# Equazioni del moto con gravità
x(t) = vel_x * t + x0
y(t) = vel_y * t + y0
z(t) = -0.5 * g * t^2 + vel_z * t + z0
```

Questa predizione permette al robot di posizionarsi anticipatamente nel punto di impatto ottimale.

### 4. **Strategia di Esplorazione Adattiva**
- **Ornstein-Uhlenbeck Noise**: rumore correlato temporalmente per azioni smooth
- **Sigma = 0.01**: bassa varianza per esplorazione fine-tuned
- Noise reset ad ogni episodio per garantire riproducibilità

### 5. **Ottimizzazione del Training**
- **Replay Buffer** (10,000 transizioni): decorrelazione dei campioni
- **Batch Size = 64**: bilanciamento tra stabilità e velocità
- **Gamma = 0.15**: discount factor basso per task episodico breve
- **Tau = 0.0001**: soft update molto graduale per stabilità
- **Hidden Layers**: (128, 256, 256) per capacità rappresentativa adeguata

### 6. **Architettura Client-Server**
Sistema modulare che separa:
- **Server** (`server.py`): gestisce la fisica e le regole del gioco
- **Client** (`client.py`, `train.py`, `test.py`): implementano le strategie degli agenti
- **Comunicazione via Socket** (`channel.py`): protocollo custom per scambio stati/azioni

---

## 📁 Struttura del Progetto

```
RL-Ping-Pong/
├── server.py                    # Ambiente PyBullet (fornito dall'assignment)
├── client.py                    # Classe Client per comunicazione con server
├── channel.py                   # Protocollo di comunicazione socket
├── train.py                     # Script di training DDPG
├── test.py                      # Script di testing/valutazione
├── ddpg.py                      # Implementazione algoritmo DDPG
├── dummy_player.py              # Agente baseline semplice
├── models/
│   ├── 6j_256.pth              # Modello cinematica inversa pre-addestrato
│   └── agent.pth.tar           # Checkpoint agente DDPG addestrato
├── utils/
│   ├── nets.py                 # Architetture reti neurali
│   ├── noise.py                # Ornstein-Uhlenbeck noise
│   ├── replay_memory.py        # Replay buffer
│   └── Trajectory.py           # Predizione traiettoria pallina
├── inverse_kinematic/          # Dati per training cinematica inversa
├── *.urdf                      # File descrizione robot/oggetti (PyBullet)
├── report.pdf                  # Report dettagliato del progetto
└── slide.pdf                   # Presentazione del progetto
```

---

## 🚀 Installazione e Utilizzo

### Prerequisiti
```bash
pip install torch numpy pybullet tensorboard
```

### Training dell'Agente
1. **Avviare il server di simulazione:**
   ```bash
   python server.py
   ```

2. **In un terminale separato, avviare il training:**
   ```bash
   python train.py [nome_agente] [host]
   ```
   - I checkpoint vengono salvati in `checkpoint_service_last/`
   - I log TensorBoard in `runs/service_last2/`

3. **Monitorare il training:**
   ```bash
   tensorboard --logdir=runs/service_last2
   ```

### Testing dell'Agente Addestrato
1. **Avviare il server:**
   ```bash
   python server.py
   ```

2. **Eseguire l'agente addestrato:**
   ```bash
   python test.py
   ```

---

## 📊 Risultati e Performance

Il modello addestrato dimostra capacità di:
- ✅ Predire accuratamente la traiettoria della pallina
- ✅ Posizionare la racchetta nel punto di impatto ottimale
- ✅ Eseguire colpi con angolazioni strategiche
- ✅ Adattarsi a diverse velocità e traiettorie della pallina

> 📈 **Per grafici di training, analisi quantitative e confronti con baseline, vedere [`./Report/report.pdf`](./Report/report.pdf)**

---

## 👥 Autori

**Gruppo 19 - Università degli Studi di Salerno**
*   [**Angelo Molinario**](https://github.com/amolinario3)
*   [**Antonio Sessa**](https://github.com/Antuke)
*   [**Massimiliano Ranauro**](https://github.com/MassimilianoRanauro)
*   [**Pietro Martano**](https://github.com/pietroemme)
---

## 📚 Riferimenti

- **Report Completo**: [`./Report/report.pdf`](./Report/report.pdf) - Analisi dettagliata dell'approccio, esperimenti e risultati
- **Presentazione**: [`./Report/slide.pdf`](./Report/slide.pdf) - Sintesi visuale del progetto
---