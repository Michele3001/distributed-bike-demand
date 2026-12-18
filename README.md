# Previsione della domanda di Bike Sharing

**Distributed Bike Demand Prediction** — Elaborato individuale di Intelligenza Artificiale Scalabile  
Studente: Michele Gibilisco

## Obiettivo

Stimare il numero totale di biciclette noleggiate in un'ora. Il modello è una regressione lineare multipla con cinque caratteristiche in ingresso, addestrata mediante Gradient Descent minimizzando il Mean Squared Error (MSE).

Il progetto studia il parallelismo a livello di task: più modelli indipendenti sono addestrati con Learning Rate diversi e confrontati sulla validazione.

## Dati

Bike Sharing Dataset, Hadi Fanaee-T (2013), UCI Machine Learning Repository.
[Dataset](https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset) · [DOI](https://doi.org/10.24432/C5W894) · [Licenza CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Per la citazione scientifica originale si veda anche Fanaee-T e Gama, *Event labeling combining ensemble detectors and background knowledge*, DOI [10.1007/s13748-013-0040-3](https://doi.org/10.1007/s13748-013-0040-3).

Il file originale `data/hour.csv` è incluso con la documentazione `data/Readme.txt`. Contiene 17.379 osservazioni orarie del 2011–2012. Il codice seleziona:

| Feature | Significato |
|---|---|
| temp | Temperatura normalizzata |
| hum | Umidità normalizzata |
| windspeed | Velocità del vento normalizzata |
| hr / 23 | Ora normalizzata |
| workingday | Indicatore di giorno lavorativo (0/1) |

Il target è `cnt`, il numero totale di noleggi. `casual` e `registered` sono escluse perché la loro somma è `cnt` (data leakage). Non si modificano i file originali del dataset.

I dati sono ordinati per data e ora e divisi cronologicamente in training (12.165, circa 70%), validation (2.607, circa 15%) e test (2.607, circa 15%). I primi servono a imparare i parametri, i secondi a scegliere la configurazione, gli ultimi alla valutazione finale.

## Come funziona

1. **Data Ingestion:** lettura del CSV, scelta delle feature e conversione in array NumPy.
2. **Esperimenti indipendenti:** ciascun modello parte con pesi e bias pari a zero; si confrontano quattro Learning Rate (0,001; 0,01; 0,05; 0,1).
3. **Fan-out:** `ProcessPoolExecutor.submit()` distribuisce gli esperimenti a processi locali indipendenti, fino al numero di worker configurato. Tutti usano lo stesso Training set, senza condivisione dei pesi.
4. **Fan-in:** `future.result()` raccoglie i risultati. La configurazione è scelta usando la MSE di validazione minima, senza combinare i pesi di modelli diversi.
5. **Valutazione:** si confrontano le configurazioni a 1.000 e 5.000 epoche e si valuta il modello selezionato sul Test set. La baseline è la media dei noleggi del Training set.

Il parallelismo riguarda gli esperimenti, non la suddivisione di un singolo modello o del Training set. Non è necessario un Parameter Server.

## File principali

| File | Responsabilità |
|---|---|
| `data_loader.py` | Carica e suddivide i dati |
| `model.py` | Previsione, MSE, gradiente, addestramento |
| `experiments.py` | Singolo esperimento, esecuzione sequenziale/parallela e selezione |
| `main.py` | Dimostrazione: confronto sequenziale e quattro worker |
| `benchmark.py` | Mediana dei tempi, Speedup ed efficienza |
| `evaluate.py` | Selezione su validation e valutazione su test |

`demo_univariate.py` conserva l'esempio introduttivo senza NumPy.
`test_model.py` contiene i test automatici. `requirements.txt` fissa NumPy e `Dockerfile` definisce l'ambiente containerizzato.

## Installazione ed esecuzione

Requisiti: Python 3.14, NumPy 2.5.5. Eseguire i comandi dalla cartella principale del progetto (macOS/Linux).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python main.py       # confronto sequenziale e parallelo (1.000 epoche)
python benchmark.py  # misurazioni ripetute con carichi e worker diversi
python evaluate.py   # selezione del modello e valutazione finale
python -m unittest -v
```

Per l'esempio didattico: `python demo_univariate.py`.

### Docker

```bash
docker build -t distributed-bike-demand:2.0 .
docker run --rm distributed-bike-demand:2.0
docker run --rm distributed-bike-demand:2.0 python main.py
docker run --rm distributed-bike-demand:2.0 python benchmark.py
docker run --rm distributed-bike-demand:2.0 python -m unittest -v
```

Il comando predefinito esegue `evaluate.py`. Un solo container ospita più processi. Non è necessario avviare servizi di rete.

## Risultati

Migliore configurazione tra gli otto esperimenti, scelta sulla sola validazione: Learning Rate 0,05, 5.000 epoche.

| Metrica | MSE |
|---|---:|
| Training | 15.745,26 |
| Validation | 37.861,35 |
| Test | 41.233,03 |
| Baseline sul test | 52.005,63 |

La MSE sul Test set diminuisce del 20,71% rispetto alla baseline. Le verifiche su macOS e Docker hanno confermato questi risultati. Il modello resta una soluzione semplice: l'errore residuo è significativo e non tutte le relazioni temporali e meteorologiche sono lineari.

### Benchmark

Risultati sperimentali del 18 dicembre 2026,
ottenuti con la versione revisionata del progetto.

| Ambiente | Epoche | Seq. (s) | 1 worker (s) | 2 worker (s) | 4 worker (s) | Speedup 4 worker | Efficienza 4 worker |
|---|---:|---:|---:|---:|---:|---:|---:|
| macOS | 1.000 | 0,3631 | 0,4698 | 0,2867 | 0,2157 | 1,68x | 42,08% |
| macOS | 5.000 | 1,8185 | 1,9065 | 1,0253 | 0,5933 | 3,07x | 76,63% |
| Docker | 1.000 | 0,4600 | 0,4753 | 0,2455 | 0,1354 | 3,40x | 84,96% |
| Docker | 5.000 | 2,3337 | 2,3133 | 1,1971 | 0,6330 | 3,69x | 92,17% |

#### Metodologia sperimentale

- Cinque ripetizioni per ogni configurazione.
- Utilizzo della mediana dei tempi.
- Stesso dataset e stessi learning rate.
- Verifica dell'equivalenza dei risultati.
- Inclusione dei costi di gestione dei processi.
- Esclusione del caricamento dei dati e della stampa dai tempi.
- Limiti impostati ai thread delle librerie numeriche.

#### Ambiente di esecuzione

- Processore Apple M2, 8 CPU logiche.
- RAM del Mac: 8 GiB.
- Docker: 8 CPU e circa 3,83 GiB di RAM.
- NumPy 2.5.5.
- Python 3.14.

#### Formule

- Speedup = Tempo sequenziale / Tempo parallelo.
- Efficienza = (Speedup / Numero worker) * 100.
- Riduzione del tempo = ((Tempo sequenziale - Tempo parallelo)
  / Tempo sequenziale) * 100.

#### Interpretazione dei risultati

Con 5.000 epoche e 4 worker, lo speedup raggiunge
3,07x su macOS e 3,69x in Docker.

Aumentando il carico computazionale, il costo di gestione
dei processi incide proporzionalmente meno.

In Docker, con 5.000 epoche, la riduzione del tempo
rispetto alla rispettiva esecuzione sequenziale è del 72,88%.

Uno speedup maggiore non implica necessariamente
un tempo di esecuzione assoluto inferiore tra ambienti diversi.

Piccole oscillazioni delle misure possono produrre
un'efficienza leggermente superiore al 100%.

Tutti e sette i test automatici sono stati superati
sia su macOS sia in Docker.

## Riproducibilità e limiti

Nessuna inizializzazione casuale e nessuna suddivisione casuale: non è necessario fissare seed. Il modello non vincola le previsioni a valori interi o non negativi e non rappresenta tutte le relazioni non lineari. L'esecuzione avviene mediante processi locali in un'unica macchina, non su un cluster fisicamente distribuito. Il tag dell'immagine base Python può aggiornarsi; la versione del container usato nelle misurazioni è indicata sopra.

## Utilizzo di strumenti LLM

Durante la realizzazione dell'elaborato ho utilizzato ChatGPT
come supporto didattico e tecnico per la comprensione degli
argomenti, la progettazione, la generazione e revisione del
codice e la redazione della documentazione.

Ho integrato ed eseguito progressivamente il codice,
verificando i risultati attraverso esempi didattici,
test automatici e benchmark sperimentali, sia in ambiente
macOS sia all'interno di un container Docker.
