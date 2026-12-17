# SPEC — intuB-ML

Versione 0.1 · 31/10/2026 · stato: **bozza da confermare**.
Le voci marcate **[DA DECIDERE]** sono scelte aperte; accanto c'è la proposta.

---

## 1. Problema clinico

Prevedere prima dell'induzione se la **laringoscopia diretta sarà difficile**, per preparare
in anticipo videolaringoscopio, bougie, secondo operatore o strategia da sveglio.

- **Esito (outcome)**: `difficile = 1` se Cormack-Lehane **3 o 4** alla laringoscopia; `0` se 1–2.
  - Nota: l'indice originale di El-Ganzouri (1996) è stato costruito sul **solo grado IV**
    (107 casi su 10.507, circa 1%). Con 3–4 la prevalenza attesa è più alta (ordine del 5–10%,
    variabile per popolazione); i pesi originali non sono quindi tarati sul nostro esito.
  - **[DA DECIDERE]** registrare a parte anche: numero di tentativi, uso di presidi
    (bougie, VL), fallimento. Proposta: sì, come esiti secondari; l'esito principale resta Cormack 3–4.
  - Va sempre registrato **con quale strumento** è stato dato il Cormack (lama Macintosh vs VL):
    il grado con videolaringoscopio non è confrontabile.
- **Soglia di rischio**: caso segnalato se `P(difficile) ≥ 0,15`.
  - È una **soglia decisionale**, non una soglia "di calibrazione": vuol dire "preparo il piano B
    se il rischio è almeno 1 su 7". Ha senso solo se il modello è **calibrato** (vedi §6).
  - La soglia va giustificata con la **decision curve analysis** (§6) e resa configurabile.

## 2. Variabili di ingresso

### 2.1 Indice di El-Ganzouri (EGRI) — 7 item, punteggio 0–12, positivo se ≥ 4

| Item | 0 | 1 | 2 | Nel DB oggi? |
|---|---|---|---|---|
| Apertura bocca (distanza interincisiva) | ≥ 4 cm | < 4 cm | — | sì (`dii`, continuo) |
| Distanza tiromentoniera | > 6,5 cm | 6,0–6,5 cm | < 6,0 cm | sì (`dtm`, continuo) |
| Mallampati | I | II | III | sì (`mallampati`, 1–4) |
| Mobilità del collo | > 90° | 80–90° | < 80° | **no** |
| Prognatismo possibile | sì | no | — | **no** |
| Peso | < 90 kg | 90–110 kg | > 110 kg | sì (`weight`) |
| Storia di intubazione difficile | no | dubbia | certa | **no** |

(Verificare la tabella sul lavoro originale prima di usarla nel codice.)

### 2.2 Altre variabili già presenti
età, sesso, altezza (→ BMI), STOP-BANG (rischio OSAS), farmaco, tecnica.

### 2.3 Requisiti sulle variabili
- Salvare **gli item grezzi** (misure in cm, gradi, classi), non solo il totale EGRI.
  Il totale si calcola dal codice. Oggi `alganzouri` è un numero inserito a mano **e**
  i suoi componenti sono anch'essi input: doppio conteggio e incoerenze possibili.
- Aggiungere al modello dati: `neck_movement`, `prognathism`, `history_difficult`,
  `cormack_device`, `attempts`, `adjunct_used`. Facoltativi: circonferenza collo, test del morso del labbro superiore.
- Valori mancanti = `NULL`, **mai 0**. Oggi `/predict` trasforma un campo vuoto in `0`
  (`height=0`, `dtm=0`), che il modello legge come valore reale: è un bug.

## 3. Dati

### 3.1 Dati sintetici — ABBANDONATI (31/10/2026)
Decisione: i dati sintetici non si usano più, e i generatori sono stati rimossi dal codice.
Generare casi dalla formula di El-Ganzouri e poi validarci sopra un modello restituisce la formula
stessa: è un risultato circolare, e le metriche sono fuorvianti. Resta qui la diagnosi, come memoria.

- `app/ml.py::_synthetic_seed` (rimosso) generava una variabile latente da età, BMI, DTM e DII; da quella
  derivano Mallampati, STOP-BANG, "alganzouri" e Cormack, con poco rumore.
- Risultato misurato (31/10/2026, 2.000 casi, CV a 5 fold): prevalenza **56%**, AUC della
  logistica **0,999**, AUC del solo "alganzouri" **0,996**. Il generatore è quasi deterministico
  e non riproduce l'indice El-Ganzouri vero (mancano 3 item su 7).
- Esistono **tre generatori diversi** (`seed_synthetic.py`, `app/seed_realistic.py`,
  `seed_proper.py`). `seed_realistic.py`, usato dagli script di deploy Heroku, estrae il Cormack
  **a caso, indipendente dalle variabili**: con quei dati nessun modello può imparare nulla.

### 3.2 Modello di partenza senza dati sintetici
Il "modello precaricato" è l'EGRI stesso scritto come logistica (M0/M1, §4): pesi presi dal
lavoro del 1996, dichiarati come tali. Si aggiorna solo con dati reali (prima ricalibrazione,
poi stima di pesi nuovi).

### 3.3 Dati reali — dove cercarli (ricerca del 31/10/2026)
Non risultano dataset aperti con Cormack **e** esame completo delle vie aeree (Mallampati, DTM...).

| Fonte | Accesso | Cosa c'è | Uso possibile |
|---|---|---|---|
| **VitalDB** (Seoul National Univ. Hospital), su PhysioNet | **aperto**, CC-BY 4.0 | 6.388 interventi; `cormack` per 5.553: I 5.178, II 235, IIIa 91, IIIb 35, IV 14 → **140 casi 3–4 (2,5%)**; età, sesso, altezza, peso, BMI, ASA, tipo di intervento, esami pre-op. **Nessun Mallampati** né altro esame vie aeree | modello "solo dati demografici" come confronto; studio della prevalenza; test della pipeline su dati veri |
| **MIMIC-IV** (PhysioNet) | credenziali + corso CITI | terapia intensiva; intubazioni presenti; Cormack/Mallampati probabilmente solo nelle note libere | da verificare (MIMIC-IV-Note) |
| R `medicaldata::laryngoscope` | aperto, MIT | RCT 99 obesi, Pentax AWS vs Macintosh; **Mallampati** + Cormack 1–2 vs 3–4 | **dataset principale dal 02/11/2026** (§10) |
| Studi pubblicati (es. Frontiers Public Health 2022, dati su BioStudies) | da verificare | variabili demografiche, ML a confronto | da verificare |
| Database nazionali (danese DAD, MPOG USA) | su richiesta/consorzio | grandi coorti con valutazione vie aeree | richiesta formale di collaborazione |

Strade, in ordine di fattibilità:
1. **VitalDB subito** (aperto): pipeline e modello demografico su 5.553 casi reali.
2. **Raccolta prospettica propria** con l'app: serve comitato etico, informativa privacy e dati
   **pseudonimizzati** (GDPR art. 9).
3. **Dati individuali da autori** di studi di validazione EGRI; contatti con DAD/MPOG.
4. **MIMIC-IV**: richiedere le credenziali e verificare se le note contengono il Cormack.

Il file VitalDB si scarica in `data/external/vitaldb/` (ignorato da git; licenza CC-BY: citare la fonte).

### 3.4 Dimensione campionaria
Con un esito raro servono molti casi. Riferimento: criteri di Riley et al. (BMJ 2020) per modelli
di predizione. Ordine di grandezza: con ~10 variabili e prevalenza 7% servono **migliaia** di casi
(centinaia di eventi). Una rete neurale ne richiede ancora di più.

## 4. Modelli

Tutti i modelli producono `P(difficile)` e passano dalla **stessa** pipeline e dagli stessi fold.

| ID | Modello | Ruolo |
|---|---|---|
| M0 | EGRI ≥ 4 (pesi fissi 1996) | **riferimento clinico**: ogni modello va confrontato con questo |
| M1 | Logistica su punteggio EGRI (ricalibrazione: intercetta + pendenza) | aggiornamento minimo |
| M2 | Logistica penalizzata (L2 o elastic net) sugli item grezzi, con spline per le continue | **candidato principale** |
| M3 | Gradient boosting (es. `HistGradientBoostingClassifier`) | controllo non lineare |
| M4 | Rete neurale piccola (MLP, 1–2 strati nascosti) | solo se i dati reali sono abbastanza |

Note sui modelli esistenti:
- **La logistica non va cambiata, va migliorata**: penalizzazione, spline, calibrazione,
  niente riallenamento a ogni richiesta `/predict` (oggi succede).
- La **"distilled NN"** attuale non usa i pesi della logistica: impara a imitare le probabilità
  della logistica (insegnante) con una rete più grande (studente 10→16→1). Di solito si distilla
  da un modello grande a uno piccolo; qui è il contrario, quindi la rete al massimo ricopia la
  logistica. Proposta: tenerla come esempio didattico, non come modello in produzione.
- La rete non è "pesante" in uso: 10×16 pesi si calcolano in numpy in microsecondi. È pesante
  **l'allenamento con PyTorch**, che va fatto solo offline (vedi ARCHITECTURE.md).
- Su dati tabellari piccoli, la logistica penalizzata è in genere competitiva con modelli più
  complessi ed è più facile da spiegare: è il candidato da battere.

## 5. Pipeline (tutto dentro un `sklearn.Pipeline`, adattato **solo** sul training di ogni fold)

1. Pulizia: tipi, range plausibili, unità, duplicati.
2. Mancanti: imputazione (mediana o multipla) **dentro** la pipeline + indicatori di mancanza.
3. Trasformazioni: spline per le continue; codifica one-hot o ordinale per le classi.
4. Standardizzazione (per logistica e rete; inutile per il boosting).
5. Regolarizzazione: forza scelta con CV **annidata** (nested CV), non sul set di test.
6. Calibrazione: verificare; se serve, Platt/isotonica con CV.
7. Soglia 0,15 fissata **prima** di guardare i risultati.

## 6. Validazione e metriche

Confrontare più algoritmi è **metodologicamente corretto** se:
- stessi dati, stessi fold (CV stratificata ripetuta, es. 5×10), stessa pipeline;
- metriche e confronto stabiliti **prima** (pre-registrazione nel README dei risultati);
- nessuna informazione del test entra nel training (scaler, imputazione, selezione variabili);
- si riportano intervalli di confidenza (bootstrap) e non solo il "vincitore";
- si segue una checklist: **TRIPOD+AI** (2024) per i modelli di predizione clinica.
Molte review/repo con "10 algoritmi a confronto" non rispettano questi punti (leakage, sola
accuracy, nessuna calibrazione): vanno lette con questo filtro.

Metriche da riportare per ogni modello:
- **Discriminazione**: AUC ROC con IC 95%; AUC precision-recall (utile con esito raro).
- **Calibrazione**: grafico di calibrazione, intercetta e pendenza, Brier score.
- **Alla soglia 0,15**: sensibilità, specificità, VPP, VPN, % pazienti segnalati.
- **Utilità clinica**: decision curve analysis (beneficio netto vs "prepara sempre" / "mai").
- **Non usare l'accuracy** come metrica principale: con esito raro è ingannevole.

Validazione esterna (altro centro o altro periodo) prima di qualsiasi uso clinico.

## 7. Requisiti dell'app

Funzionali:
- R1 Inserimento valutazione pre-intubazione (tutti gli item §2) → probabilità + spiegazione.
- R2 Salvataggio come caso "in attesa" e completamento con l'esito dopo l'intubazione.
- R3 Pagina "Modello": metriche §6, versione del modello, data, dati usati (sintetici/reali).
- R4 Esportazione dati pseudonimizzati per l'allenamento offline (solo utenti autorizzati).
- R5 Caricamento di una nuova versione del modello senza modificare il codice.
- R6 ✅ 03/11/2026 — **Variabili aggiuntive** definite dall'amministratore (pagina "Variabili"): solo
  numero con unità e intervallo ammesso, o scelta da lista; niente testo libero (rischio di dati
  identificativi). Si disattivano, non si cancellano. Valore mancante = nessuna riga, mai 0.
  Non entrano nella predizione finché un modello non è allenato su di esse.
- R4 ✅ 03/11/2026 — Export CSV pseudonimizzato (solo admin): senza nomi né campi di testo libero.
- R7 ✅ 03/11/2026 — Condivisione in rete locale (`start_local_network.ps1`, server waitress) con
  registrazione solo tramite **codice invito** (`INVITE_CODE`) e ruolo admin (`flask make-admin`).

Non funzionali:
- N1 Nessun dato identificativo del paziente (nome, data di nascita, n. cartella) nel DB.
- N2 Nessun database, export o segreto nel repo git.
- N3 Nessuna route che modifica dati senza login e senza CSRF; niente endpoint "segreti".
- N4 Predizione < 200 ms senza PyTorch sul server.
- N5 Avviso visibile "non è un dispositivo medico" in ogni pagina di predizione.

## 8. Problemi aperti nel codice (da risolvere in quest'ordine)

| # | Problema | Dove | Gravità |
|---|---|---|---|
| 1 | ✅ 31/10/2026 — `app.db`, `db_export/`, `intub-export.zip` tolti dal repo e da `.gitignore` | radice | — |
| 2 | ✅ 31/10/2026 — rimosso l'endpoint `/seed-db-secret-key-12345` (cancellava tutti i casi senza login) | `app/routes.py` | — |
| 3 | ✅ 31/10/2026 — `SECRET_KEY` solo da variabile d'ambiente (altrimenti casuale) | `config.py` | — |
| 4 | ✅ Campi vuoti non più convertiti in 0; il caso si salva anche senza modello | `app/routes.py::predict` | — |
| 5 | ✅ La predizione usa il modello esportato (`app/inference.py`); nessun training nelle route di predizione | `app/routes.py` | — |
| 6 | ✅ Stessa soglia 0,15 per logistica e rete | `app/ml_nn.py` | — |
| 7 | ✅ Rimosso il "loss landscape" con traiettoria (proiettava pesi della rete su componenti PCA dei dati: senza significato) | `analytics` | — |
| 8 | ✅ Rimossi generatori sintetici e fallback; senza dati l'app lo dice | `app/ml.py` | — |
| 9 | ✅ Rimossi script di debug/test e deploy Heroku; vecchi .md in `docs/legacy/` | radice | — |
| 10 | ✅ Rimosso `wsl_import.sh` con **password del DB Heroku in chiaro**; storia git ripulita | radice | — |
| 11 | `app/nn_viz.py` e `app/ml_nn.py` non più usati dalle pagine (da spostare in `training/` o in "Impara") | `app/` | bassa |
| 13 | ✅ 03/11/2026 — I form HTML di Valuta, nuovo caso, modifica ed esito **non avevano protezione CSRF** (solo i form WTForms la avevano): ora `CSRFProtect` è attivo su tutte le POST | `app/__init__.py` | — |
| 12 | Punti Mallampati EGRI: le fonti secondarie non concordano (I=0, II=1, III–IV=2 usato qui) → verificare sul lavoro originale | `app/egri.py` | media |

## 9. Risultati — VitalDB (31/10/2026)

5.173 pazienti adulti (primo intervento), 131 Cormack 3–4 (2,5%). Variabili: età, sesso, BMI, ASA, urgenza.
CV stratificata 5 fold × 10 ripetizioni, stessa pipeline per tutti.

| Modello | AUC | Pendenza calibrazione | Segnalati @15% |
|---|---|---|---|
| Nessun modello (prevalenza) | 0,50 | — | 0% |
| **Logistica penalizzata (attivo)** | **0,60** (0,58–0,61) | 0,91 | 0% |
| Gradient boosting | 0,59 (0,57–0,61) | 0,43 | 0,3% |
| Rete neurale MLP 8 | 0,61 (0,60–0,62) | 1,05 | 0% |

Conclusioni:
- Con i soli dati demografici la discriminazione è scarsa con **qualunque** algoritmo: il limite
  sono le variabili, non il modello. La rete neurale non aggiunge nulla di rilevante.
- Con prevalenza 2,5% nessun paziente supera il 15%: la soglia ha senso solo con predittori forti
  (esame delle vie aeree). Rivalutare la soglia con la decision curve quando ci saranno quei dati.
- Odds ratio per 1 DS: età 1,25 · sesso maschile 1,24 · BMI 1,15 · ASA 0,94 · urgenza 0,94.
- Prima prova con altezza + peso + BMI: coefficienti opposti e instabili (collinearità) → tenuto solo il BMI.
- **02/11/2026: VitalDB non è più il dataset principale.** Ha solo variabili antropometriche e il
  Cormack, nessun esame delle vie aeree: non risponde alla domanda del §1. Il codice resta come
  esempio di pipeline; il modello `vitaldb-demo-lr-v1` resta in `models/` e viene usato solo come
  test di trasferibilità sugli obesi (§10). Un confronto "a rete" tra dataset non è possibile:
  campioni diversi, nessun braccio in comune.

## 10. Studio sugli obesi (`medicaldata::laryngoscope`) — protocollo

Pre-specificato il 02/11/2026, **prima** di guardare le prestazioni dei modelli
(già visti solo: numero di casi, prevalenza, tabelle Cormack × strumento e × Mallampati).

**Dati.** Abdallah et al., *Anesth Analg* 2011;113:1082-7: RCT, 99 adulti con BMI 30–50,
chirurgia elettiva, randomizzati a Macintosh n.4 vs Pentax AWS. Pacchetto R `medicaldata`
(licenza MIT), file `data/laryngoscope.rda` al commit `be27ec8`; citare anche Nowacki AS,
TSHS Resources Portal 2017.

**Esito.** Cormack 3–4 = `view == 0`. La documentazione del pacchetto si contraddice
("1 = good = Cormack 3 or 4"): letta alla lettera darebbe l'82% di Cormack 3–4. Verifica sui
dati: con `view = 0` facilità media 78/100 vs 38, tempo 56 s vs 33, successo al primo tentativo
67% vs 94%. Quindi 0 = visione cattiva = Cormack 3–4 → **18 eventi su 99 (18%)**.

**Predittori (5, fissati ora).** Mallampati (1–4, lineare), BMI, età, sesso maschile,
videolaringoscopio (randomizzato, noto prima della laringoscopia). Nell'app la predizione si fa
per la **lama Macintosh** (videolaringoscopio = 0), perché l'esito del §1 è la laringoscopia diretta.
ASA escluso: non è un predittore delle vie aeree e con 18 eventi ogni grado di libertà conta.
Il punteggio El-Ganzouri **non è calcolabile** (mancano 5 item su 7, peso compreso).

**Modelli** (stessa pipeline e stessi fold):
- Nessun modello (prevalenza).
- Solo Mallampati (logistica a 1 variabile): riferimento clinico al posto di M0.
- **Logistica penalizzata L2 sui 5 predittori: modello principale**, scelto ora.
- Gradient boosting e rete neurale piccola: solo per mostrare l'overfitting con pochi eventi.

**Validazione.** CV stratificata 5 fold × 20 ripetizioni (imputazione e standardizzazione
dentro i fold, penalizzazione con CV annidata); IC 95% dell'AUC con bootstrap; per il modello
principale anche **bootstrap con correzione dell'ottimismo** (Harrell, 500 campioni), che
stima quanto il modello è ottimista e quanto andrebbe "ristretto" (shrinkage).
Soglia 0,15, decision curve, calibrazione come §6.

**Analisi secondarie.** (a) Sola lama Macintosh (n = 49). (b) Trasferibilità: il modello
VitalDB applicato a questi pazienti (tutti elettivi). (c) Numerosità minima con i criteri di
Riley (BMJ 2020). (d) Rischio di bias e applicabilità con **PROBAST** (Wolff et al., Ann Intern
Med 2019), dominio per dominio.

### 10.1 Risultati (02/11/2026) — `models/laryngoscope-lr-v1/`

| Modello | AUC per fold (variabilità tra ripetizioni) | Segnalati @15% |
|---|---|---|
| Nessun modello | 0,50 | 100% |
| Solo Mallampati | 0,47 (0,34–0,56) | 83% |
| **Logistica penalizzata (attivo)** | **0,54** (0,45–0,60) | 85% |
| Gradient boosting | 0,56 (0,47–0,64) | 44% |
| Rete neurale MLP 8 | 0,49 (0,37–0,56) | 67% |

- **Nessun segnale.** La penalizzazione scelta con CV annidata porta i coefficienti quasi a zero
  (C = 0,006): il modello dà a quasi tutti ~18%, sopra soglia. AUC corretta con bootstrap 0,54.
- Logistica senza penalizzazione: AUC apparente 0,64 → corretta 0,53, pendenza di calibrazione
  corretta 0,52 (overfitting tipico).
- Mallampati non discrimina qui: Cormack 3–4 ~18% nelle classi 1, 2 e 3.
- Solo Macintosh (49 pazienti, 11 eventi): AUC 0,58, troppo pochi eventi per concludere.
- Modello VitalDB su questi pazienti: AUC 0,56 (IC 0,40–0,73), rischio medio previsto 3,7% contro
  18,2% osservato → sottostima di ~5 volte, nessuno segnalato.
- Riley: servono 465 pazienti (85 eventi); disponibili 99 (18).
- PROBAST: rischio di bias **alto** (esito con due strumenti e non in cieco; 3,6 eventi per
  predittore), applicabilità **preoccupazione alta** (solo obesi, solo Mallampati).
- **Nota di metodo**: con pochi eventi l'AUC sulle predizioni out-of-fold riunite è falsata verso il
  basso per i modelli deboli (il modello nullo dava 0,31); si usa l'AUC dentro ogni fold
  (`evaluate.fold_auc`) e il bootstrap con correzione dell'ottimismo.
- Il modello attivo dell'app è ora `laryngoscope-lr-v1` (predizione per lama Macintosh); in pratica
  equivale a "in un obeso prepara sempre il piano B" e non distingue tra pazienti.

## 11. Studio sulla chirurgia tiroidea — protocollo

Pre-specificato il 02/11/2026. **Già visti prima di scriverlo**: numero di eventi e tabelle
univariate di Mallampati ≥ III, El-Ganzouri ≥ 4, DTM ≤ 6,5, apertura bocca, collo, storia,
circonferenza del collo e BMI contro il Cormack (tutti associati tranne il collo, debole).
Non visti: nessun modello multivariabile, nessuna metrica.

**Dati.** Coorte pubblicata [1], file "S1 Database" (CC-BY 4.0). Studio prospettico osservazionale: 500 adulti per tiroidectomia;
**esclusi i pazienti con intubazione difficile prevista** (protocollo v1.4, §4).

**Esito.** Cormack 3–4 con lama curva convenzionale: colonna `CORMACK (<3=0)`, **48 eventi (9,6%)**.
La colonna `CASE` (intubazione difficile composita: Cormack 3–4, ≥ 4 tentativi o > 5 minuti)
coincide con essa in tutti i 500 pazienti.

**Predittori del modello principale (7, gli item di El-Ganzouri presenti + BMI).**
Mallampati ≥ III, apertura bocca < 4 cm, DTM (cm, continua), mobilità del collo ≤ 90°,
prognatismo non possibile, storia di intubazione difficile, BMI. Età, sesso e variabili della
tiroide (circonferenza del collo, gozzo mediastinico, deviazione tracheale, istologia) esclusi dal
modello principale: non sono item delle vie aeree e non sono disponibili nell'app.
Mallampati, collo e storia esistono solo come sì/no (il dataset non ha le classi).

**Modelli** (stessa pipeline e stessi fold, come §10):
- Nessun modello; **El-Ganzouri ≥ 4** (riferimento clinico M0: regola fissa, e M1: logistica sulla
  regola); solo Mallampati ≥ III.
- **Logistica penalizzata L2 sui 7 predittori: modello principale.**
- Gradient boosting e rete neurale (MLP 8): confronto.

**Validazione.** Come §10: CV stratificata 5 × 20, AUC dentro i fold, bootstrap di Harrell
(500), soglia 0,15, calibrazione, decision curve, IC bootstrap degli odds ratio.

**Analisi secondarie.** (a) Modello principale + circonferenza del collo (modello "tiroide").
(b) Trasferibilità del modello VitalDB (ASA non presente: imputato con la mediana). (c) Riley.
(d) PROBAST.

**Uso nell'app.** Se il modello principale discrimina, diventa il modello attivo: le sue variabili
si ricavano tutte dal form "Valuta" (Mallampati ≥ 3, apertura bocca < 4 cm, DTM, collo ≤ 90°,
prognatismo, storia di intubazione difficile dubbia o certa, BMI).

### 11.1 Risultati (02/11/2026) — `models/thyroid-lr-v1/` (sostituito dal v2, §12)

| Modello | AUC (dentro i fold, 5 × 20) | Sensibilità @15% | Segnalati @15% |
|---|---|---|---|
| El-Ganzouri ≥ 4, regola fissa 1996 (M0) | 0,60 | 27% | 10% |
| El-Ganzouri ≥ 4 ricalibrato (M1) | 0,60 | 27% | 10% |
| Solo Mallampati ≥ III | 0,64 | 38% | 13% |
| **Logistica penalizzata, 7 predittori (attivo)** | **0,74** (0,72–0,75) | 35% | 13% |
| Gradient boosting | 0,68 | 39% | 19% |
| Rete neurale MLP 8 | 0,69 | 41% | 17% |

- **Il modello sugli item batte la regola El-Ganzouri ≥ 4** (0,74 contro 0,60) a parità di pazienti
  segnalati. Bootstrap: AUC apparente 0,77 → corretta 0,745; pendenza di calibrazione corretta
  1,19 (la penalizzazione è un po' prudente, nessun overfitting). Senza penalizzazione: pendenza
  corretta 0,81.
- Gradient boosting e rete neurale non aggiungono nulla, e il boosting è mal calibrato (pendenza 0,46).
- Odds ratio per 1 DS: BMI 1,39 · Mallampati III–IV 1,34 · storia di intubazione difficile 1,26
  (solo 6 pazienti, 4 con Cormack 3–4) · apertura bocca < 4 cm 1,20 · DTM 0,77 (più lunga = meno
  rischio) · collo 1,05 · prognatismo non possibile 0,86. Quest'ultimo è rumore: nessuna associazione
  nei dati (9,1% contro 9,6%, 3 eventi); gli IC bootstrap di un modello penalizzato non sono test.
- + circonferenza del collo (solo tiroide): AUC 0,76, corretta 0,77: piccolo guadagno.
- Modello VitalDB su questi pazienti: AUC 0,64 (IC 0,56–0,71), rischio medio previsto 2,3% contro
  9,6% osservato → sottostima di ~4 volte.
- Riley: per 7 predittori servono 861 pazienti (83 eventi); disponibili 500 (48).
- PROBAST: rischio di bias **alto** (esclusi i pazienti con intubazione difficile prevista; 7 eventi
  per predittore e item già dicotomizzati), applicabilità **preoccupazione alta** (solo tiroide).
- Nell'app: paziente senza fattori di rischio 5%, paziente con molti fattori 87% (prova del 02/11/2026).
  Fuori dalla chirurgia tiroidea il rischio assoluto può essere diverso: serve una validazione esterna.

## 12. Emendamento: modello `thyroid-lr-v2` (17/12/2026)

**Perché.** Provato online, il v1 "saltava" su una sola risposta: storia di intubazione difficile
**dubbia** contata come "sì" → un paziente senza altri segni passava dal 7% al 39%. Nei dati la storia
è solo sì/no e i "sì" sono **6 pazienti (4 con Cormack 3–4)**. Causa tecnica: il v1 standardizzava
ogni colonna (DS = 1) prima della penalità L2; per un segno raro 1 DS è un passo piccolo, la penalità
lo restringe poco in unità reali e "no → sì" valeva OR 8,5.

**Cosa cambia** (deciso *dopo* aver visto il v1: è un emendamento, non parte del protocollo iniziale):
1. Segni sì/no lasciati su scala 0/1, continue (DTM, BMI) divise per 2 DS (Gelman 2008) [4]:
   `training/preprocess.py::ItemScaler`. Stessi 7 predittori, stessa CV annidata per la penalità.
2. Nell'app "Questionable" vale **metà di "Definite"**, come in El-Ganzouri (1 punto contro 2): metà del
   contributo in log-odds. È un'assunzione (i dati hanno solo sì/no), dichiarata nella pagina. "Definite" = sì.
   (Prima versione del 17/12/2026: "Questionable" lasciato fuori come campo vuoto, cioè uguale a "No";
   cambiato lo stesso giorno perché così una storia dubbia non pesava nulla.)
3. Confronto allargato: lasso (L1), albero decisionale, random forest, SVM con kernel RBF, oltre a
   ridge v1/v2, boosting e rete; El-Ganzouri anche come **punteggio 0–12 ricostruito dagli item**
   (Mallampati II = 0, collo limitato = 1, storia = 2: approssimazioni; concorda con il ≥ 4 del dataset
   nel 97% dei pazienti). Curve ROC e precision-recall mediate sulle 20 ripetizioni.
4. **Stabilità delle predizioni** (Riley & Collins 2023) [3]: tutta la procedura ripetuta su 200
   bootstrap per metodo (`training/stability.py`).
5. La fonte dei dati è citata solo come riferimento numerato [1] (in attesa dell'accordo con gli autori).
6. **Alert clinico fuori dal modello** (deciso il 17/12/2026): storia di intubazione difficile **certa** →
   "prepara il piano B" qualunque sia il rischio stimato (`app/inference.py::clinical_alerts`). Il numero del
   modello resta quello calcolato, anche nel caso salvato; la pagina dice che la regola è esterna al modello.

### 12.1 Risultati (CV 5 × 20, AUC dentro i fold)

| Modello | Tipo | AUC | AUPRC | Pendenza calibr. | Sens. @15% | Segnalati @15% |
|---|---|---|---|---|---|---|
| El-Ganzouri ≥ 4 (regola fissa) | regola | 0,60 | — | — | 27% | 10% |
| El-Ganzouri punteggio 0–12 (ricalibrato) | lineare | 0,69 | 0,25 | 0,96 | 40% | 15% |
| Solo Mallampati ≥ III | lineare | 0,64 | 0,16 | 1,06 | 38% | 13% |
| **Ridge v2 (attivo)** | lineare | **0,735** | 0,29 | 0,98 | 38% | 15% |
| Ridge v1 | lineare | 0,738 | 0,31 | 1,12 | 35% | 13% |
| Lasso | lineare | 0,73 | 0,28 | 0,87 | 37% | 15% |
| Random forest | non lineare | 0,72 | 0,23 | 0,99 | 43% | 20% |
| Rete neurale MLP 8 | non lineare | 0,69 | 0,27 | 0,78 | 41% | 17% |
| Albero decisionale (prof. 3) | non lineare | 0,68 | 0,18 | 0,32 | 39% | 21% |
| Gradient boosting | non lineare | 0,68 | 0,21 | 0,46 | 39% | 19% |
| SVM kernel RBF | non lineare | 0,53 | 0,17 | 0,80 | 8% | 3% |

- **Lineare vs non lineare**: nessun modello non lineare batte la logistica penalizzata; albero e
  boosting sono mal calibrati, la SVM non discrimina. Con 48 eventi si stimano pochi pesi, non
  interazioni o curve.
- **Overfitting**: no. Bootstrap di Harrell: v2 AUC apparente 0,77 → corretta 0,746, pendenza corretta
  1,18 (penalità un po' prudente). Senza penalità pendenza corretta 0,83 (overfitting lieve).
- **Un segno alla volta** (paziente di riferimento 7%): storia di intubazione difficile v1 39% → **v2 13%**;
  Mallampati + storia 60% → 27%; molti segni insieme 48% → 53%. Gli altri segni quasi invariati.
- **Stabilità** (variazione media del rischio di un paziente tra modelli bootstrap, MAPE): ridge v2
  2,7 punti %, v1 2,4, lasso 2,5, random forest 2,5, boosting 5,0, albero 5,6. Il v2 **non è più stabile
  in media** del v1: corregge il peso del segno raro, non l'instabilità generale (che è quella attesa con
  48 eventi). ~13% dei pazienti cambia lato della soglia in > 20% dei modelli bootstrap.
- **OR del v2** (IC bootstrap): Mallampati III–IV 2,4 (1,3–6,1); apertura < 4 cm 1,8 (0,8–4,4);
  DTM 0,85 per cm (0,69–0,96); BMI 1,6 per 5 kg/m² (1,3–2,5); collo 1,1 (0,5–2,2);
  storia **2,0 (1,2–1876)**; mandibola non protrudibile 0,69 (0,004–1,02).
  L'IC della storia mostra che **i dati non sanno stimare** il peso di quel segno: né 8,5 (v1) né 2,0 (v2)
  sono affidabili. Il v2 sceglie la stima prudente. Una storia *certa* da sola porta il paziente di
  riferimento al 13%, sotto soglia: per questo c'è l'alert clinico del punto 6.
- Prossimo passo proposto: logistica bayesiana con prior dagli odds ratio della letteratura per i segni
  rari, e validazione esterna sui casi raccolti con l'app (`training/run_local_cases`).

## Bibliografia

1. De Cassai A et al. PLoS ONE 2019;14(2):e0212976. doi:10.1371/journal.pone.0212976 (S1 Database, CC-BY 4.0).
2. El-Ganzouri AR et al. Anesth Analg 1996;82:1197-204.
3. Riley RD, Collins GS. Stability of clinical prediction models developed using statistical or machine
   learning methods. Biom J 2023;65:e2200302.
4. Gelman A. Scaling regression inputs by dividing by two standard deviations. Stat Med 2008;27:2865-73.
