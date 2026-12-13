MOUSE — ottimizzazione delle contrazioni SCC, 13 dicembre 2026

Ambiente di esecuzione: Apple M3 Ultra, 32 core (24 performance + 8 efficiency),
512 GiB; macOS 27.0.1, build 26A434. Nessun calcolo elettronico è stato eseguito
sul portatile.

Modifiche adottate
- DenseMomentWorkspace conserva gli operatori CAMM locali alla geometria nel
  contesto nativo. Ogni aggiornamento della geometria ricostruisce la cache.
  Si omettono esclusivamente coppie con overlap e tutti gli integrali di
  multipolo esattamente nulli. Non si introduce una soglia di troncamento.
- DenseCommutatorWorkspace calcola FPS e sottrae il suo trasposto: per F, P, S
  reali simmetriche questo equivale a FPS-SPF, con due prodotti anziché quattro.
  I due buffer sono riutilizzati; la storia Pulay conserva copie indipendenti.
- Non cambiano Hamiltoniano, parametri, temperatura, criteri SCC, politica
  Pulay, spettro completo o formule delle derivate.

Verifiche concluse
- Cache contro contrazioni originali: dodici geometrie, tre densità e tre
  insiemi indipendenti di potenziali per geometria; differenze nulle in tutti
  i momenti e nelle matrici Fock.
- Residuo SCC: nove confronti con la formula originale su matrici non
  commutanti di dimensione 7, 37 e 128; errore relativo entro 3e-14.
- Confronto stretto con tblite sui dodici sistemi e due controlli del gradiente
  mediante differenze finite: tutti superati. Risultati completi nelle
  rispettive directory, non sostituiti dai tempi raccolti sotto carico.
- Regressione TDA e spin-flip in vuoto e acqua (cinque casi, compresa pirazina):
  energia, gradiente e azione dell'Hessiano riproducono il precedente codice
  qualificato entro 1.5e-14, 2.7e-15 e 6.3e-15 nelle unità atomiche appropriate.

Tracciabilità
source_provenance.json verifica la medesima trasformazione sui due baseline
preesistenti e documentati: sorgente di produzione e overlay eseguito hanno
file completi differenti, ma la classe e tutte le funzioni native modificate
sono identiche. executed_source conserva i due ingressi e le due uscite della
trasformazione. Il codice Python del commutatore è quello della produzione.
workspace_validation.json registra SHA-256 del nuovo binario compilato e di
tutti i sorgenti dell'overlay. Non viene attribuito il vecchio binario al
nuovo sorgente.

Misure temporali
finish_campaign.py dà priorità alla glicina di 451 atomi: tre processi nuovi
per backend e per limite 1/2/4/8 thread, con inizializzazione, primo calcolo e
cinque aggiornamenti. I nuovi confronti della glicina sono accoppiati a nuove
misure tblite, con solo energia e gradiente. Il controllo delle risorse rileva
calcoli elettronici attivi; i processi già sospesi non vengono modificati e
una loro ripresa invalida la misura concorrente. Ogni record contaminato
resta separato e viene ripetuto. I checkpoint validi vengono conservati.
La campagna è indipendente dalla connessione del portatile. Lo stato e le
mediane sono in campaign_state.json e glycine_timing_summary.json.
Non attribuire un vantaggio prestazionale a questa revisione finché le
nuove mediane non sono complete. I dati precedenti del manoscritto restano
validi per il loro specifico codice; non sono attribuiti a questo nuovo codice.

Prove non adottate
Gli altri file di questa directory possono contenere prove isolate di
mixing atomico/Anderson/Broyden, densità SAD, dimensione del sottospazio,
passi SCC completi, cambio BLAS e solutore esatto a banda con riordinamento.
Nessuna di queste varianti entra nei tre file di produzione modificati.
Le loro misure sotto carico non vengono usate per confronti prestazionali.
La directory delle prove è esclusa dall'archivio scientifico del manoscritto;
solo i risultati qualificati potranno essere esportati in una nuova coorte.

Confronto intermedio completato: i 24 record della glicina sono conservati.
A otto thread, inizializzazione + primo calcolo: MOUSE 2.69009 s, tblite
2.32857 s. La versione successiva qualificata è documentata in stage8.
